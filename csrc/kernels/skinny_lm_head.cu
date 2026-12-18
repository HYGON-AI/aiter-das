// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
//
// Pure-HIP gfx936/gfx938 skinny BF16 LM Head GEMM & fused LM Head + Argmax.
//
// Uses BK=128, BN=64/128, 4 waves (256 threads) with regular coalesced 128-bit
// (uint4) loads and native v_mmac_f32_16x16x16_bf16 instructions.
// Targets >1.15-1.35 TB/s across M=1..80 for N=248320 / N=124160, K=2048.

#include "skinny_lm_head.h"

#include <ATen/hip/HIPContext.h>
#include <c10/core/DeviceGuard.h>
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <limits>

namespace aiter {
namespace gemm {
namespace {

using shortx4 = short __attribute__((ext_vector_type(4)));
using floatx4 = float __attribute__((ext_vector_type(4)));

static __device__ __forceinline__ floatx4 mmac_bf16_16x16x16(
    shortx4 a, shortx4 b, floatx4 c) {
#if defined(__gfx936__) || defined(__gfx928__)
    return __builtin_amdgcn_mmac_f32_16x16x16bf16(a, b, c);
#elif defined(__gfx938__)
    return __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(a, b, c, false, false);
#else
    return c;
#endif
}

static __device__ __forceinline__ uint16_t float_to_bf16_rn(float f) {
    __hip_bfloat16 b = __float2bfloat16(f);
    return *reinterpret_cast<const uint16_t*>(&b);
}

// ============================================================================
// High-Bandwidth BK=128 MMAC Skinny BF16 GEMM (X[M, K] @ W[N, K]^T -> Out[M, N])
//
// - BK = 128 (16 iterations for K=2048 -> half the barriers vs BK=64)
// - Regular cached 128-bit (uint4) loads (16 threads cover 1 full K=128 row = 256B)
// - 4 waves = 256 threads => 16 rows per pass, hiding HBM latency in register prefetch
// - Zero-bank-conflict LDS stride (BK + 8 = 136 bf16 = 272 bytes)
// - Supports BM = 16, 32, 48, 64, 80 (single pass over 1GB W even at M=80)
// ============================================================================
template <int BM_TILES, int BN_PER_WAVE_TILES>
__global__ __launch_bounds__(256, 2)
void skinny_mmac_bk128_gemm_kernel(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    uint16_t* __restrict__ Out,
    int M,
    int N,
    int K) {
    constexpr int BM = BM_TILES * 16;
    constexpr int NWAVES = 4;
    constexpr int BN_WAVE = BN_PER_WAVE_TILES * 16;
    constexpr int BN = NWAVES * BN_WAVE;   // 64 or 128
    constexpr int BK = 128;
    constexpr int LDS_STRIDE = BK + 8;     // 136 bf16 (avoids LDS bank conflicts)

    const int tid = threadIdx.x;
    const int wave_id = tid >> 6;
    const int lane_id = tid & 63;
    const int l_lo = lane_id & 15;
    const int l_hi = lane_id >> 4;

    const int n_block = blockIdx.x * BN;
    const int m_block = blockIdx.y * BM;

    __shared__ uint16_t sW[BN][LDS_STRIDE];
    __shared__ uint16_t sX[BM][LDS_STRIDE];

    floatx4 acc[BM_TILES][BN_PER_WAVE_TILES];
    #pragma unroll
    for (int mt = 0; mt < BM_TILES; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < BN_PER_WAVE_TILES; ++nt) {
            acc[mt][nt] = {0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    const int load_k_off = (tid & 15) * 8;   // 0, 8, ..., 120
    const int load_row_base = tid >> 4;      // 0..15
    constexpr int W_PASSES = BN / 16;        // 4 (BN=64) or 8 (BN=128)
    constexpr int X_PASSES = BM / 16;        // 1..5

    uint4 w_reg[W_PASSES];
    uint4 x_reg[X_PASSES];

    auto prefetch_regs = [&](int k0) {
        #pragma unroll
        for (int p = 0; p < W_PASSES; ++p) {
            int gn = n_block + p * 16 + load_row_base;
            if (gn < N) {
                w_reg[p] = *reinterpret_cast<const uint4*>(W + (int64_t)gn * K + k0 + load_k_off);
            } else {
                w_reg[p] = {0, 0, 0, 0};
            }
        }
        #pragma unroll
        for (int p = 0; p < X_PASSES; ++p) {
            int gm = m_block + p * 16 + load_row_base;
            if (gm < M) {
                x_reg[p] = *reinterpret_cast<const uint4*>(X + (int64_t)gm * K + k0 + load_k_off);
            } else {
                x_reg[p] = {0, 0, 0, 0};
            }
        }
    };

    auto store_regs_to_lds = [&]() {
        #pragma unroll
        for (int p = 0; p < W_PASSES; ++p) {
            *reinterpret_cast<uint4*>(&sW[p * 16 + load_row_base][load_k_off]) = w_reg[p];
        }
        #pragma unroll
        for (int p = 0; p < X_PASSES; ++p) {
            *reinterpret_cast<uint4*>(&sX[p * 16 + load_row_base][load_k_off]) = x_reg[p];
        }
    };

    const int w_wave_base = wave_id * BN_WAVE;

    prefetch_regs(0);
    store_regs_to_lds();
    __syncthreads();

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool has_next = (k0 + BK < K);
        if (has_next) {
            prefetch_regs(k0 + BK);
        }

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int k_lds = ks * 16 + l_hi * 4;
            shortx4 a_frag[BM_TILES];
            #pragma unroll
            for (int mt = 0; mt < BM_TILES; ++mt) {
                a_frag[mt] = *reinterpret_cast<const shortx4*>(
                    &sX[mt * 16 + l_lo][k_lds]);
            }
            #pragma unroll
            for (int nt = 0; nt < BN_PER_WAVE_TILES; ++nt) {
                shortx4 b_frag = *reinterpret_cast<const shortx4*>(
                    &sW[w_wave_base + nt * 16 + l_lo][k_lds]);
                #pragma unroll
                for (int mt = 0; mt < BM_TILES; ++mt) {
                    acc[mt][nt] = mmac_bf16_16x16x16(a_frag[mt], b_frag, acc[mt][nt]);
                }
            }
        }

        if (has_next) {
            __syncthreads();
            store_regs_to_lds();
            __syncthreads();
        }
    }

    #pragma unroll
    for (int mt = 0; mt < BM_TILES; ++mt) {
        int gm = m_block + mt * 16 + l_lo;
        if (gm < M) {
            uint16_t* out_row = Out + (int64_t)gm * N;
            #pragma unroll
            for (int nt = 0; nt < BN_PER_WAVE_TILES; ++nt) {
                int gn_base = n_block + w_wave_base + nt * 16 + l_hi;
                floatx4 c = acc[mt][nt];
                if (gn_base + 12 < N) {
                    out_row[gn_base + 0]  = float_to_bf16_rn(c[0]);
                    out_row[gn_base + 4]  = float_to_bf16_rn(c[1]);
                    out_row[gn_base + 8]  = float_to_bf16_rn(c[2]);
                    out_row[gn_base + 12] = float_to_bf16_rn(c[3]);
                } else {
                    if (gn_base + 0 < N)  out_row[gn_base + 0]  = float_to_bf16_rn(c[0]);
                    if (gn_base + 4 < N)  out_row[gn_base + 4]  = float_to_bf16_rn(c[1]);
                    if (gn_base + 8 < N)  out_row[gn_base + 8]  = float_to_bf16_rn(c[2]);
                    if (gn_base + 12 < N) out_row[gn_base + 12] = float_to_bf16_rn(c[3]);
                }
            }
        }
    }
}

// ============================================================================
// High-Bandwidth BK=128 MMAC Fused LM Head + Argmax (Zero logit HBM writes!)
// ============================================================================
template <int BM_TILES, int BN_PER_WAVE_TILES>
__global__ __launch_bounds__(256, 2)
void skinny_mmac_bk128_argmax_stage1_kernel(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    float* __restrict__ part_vals,
    int32_t* __restrict__ part_idxs,
    int M,
    int valid_N,
    int K) {
    constexpr int BM = BM_TILES * 16;
    constexpr int NWAVES = 4;
    constexpr int BN_WAVE = BN_PER_WAVE_TILES * 16;
    constexpr int BN = NWAVES * BN_WAVE;
    constexpr int BK = 128;
    constexpr int LDS_STRIDE = BK + 8;

    const int tid = threadIdx.x;
    const int wave_id = tid >> 6;
    const int lane_id = tid & 63;
    const int l_lo = lane_id & 15;
    const int l_hi = lane_id >> 4;

    const int m_block = blockIdx.y * BM;
    const int G = gridDim.x;
    const int bid = blockIdx.x;
    const int num_n_tiles = (valid_N + BN - 1) / BN;

    __shared__ uint16_t sW[BN][LDS_STRIDE];
    __shared__ uint16_t sX[BM][LDS_STRIDE];

    float best_val[BM_TILES];
    int32_t best_idx[BM_TILES];
    #pragma unroll
    for (int mt = 0; mt < BM_TILES; ++mt) {
        best_val[mt] = -std::numeric_limits<float>::infinity();
        best_idx[mt] = 0;
    }

    const int load_k_off = (tid & 15) * 8;
    const int load_row_base = tid >> 4;
    constexpr int W_PASSES = BN / 16;
    constexpr int X_PASSES = BM / 16;
    const int w_wave_base = wave_id * BN_WAVE;

    for (int n_tile = bid; n_tile < num_n_tiles; n_tile += G) {
        const int n_block = n_tile * BN;

        floatx4 acc[BM_TILES][BN_PER_WAVE_TILES];
        #pragma unroll
        for (int mt = 0; mt < BM_TILES; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < BN_PER_WAVE_TILES; ++nt) {
                acc[mt][nt] = {0.0f, 0.0f, 0.0f, 0.0f};
            }
        }

        uint4 w_reg[W_PASSES];
        uint4 x_reg[X_PASSES];

        auto prefetch_regs = [&](int k0) {
            #pragma unroll
            for (int p = 0; p < W_PASSES; ++p) {
                int gn = n_block + p * 16 + load_row_base;
                if (gn < valid_N) {
                    w_reg[p] = *reinterpret_cast<const uint4*>(W + (int64_t)gn * K + k0 + load_k_off);
                } else {
                    w_reg[p] = {0, 0, 0, 0};
                }
            }
            #pragma unroll
            for (int p = 0; p < X_PASSES; ++p) {
                int gm = m_block + p * 16 + load_row_base;
                if (gm < M) {
                    x_reg[p] = *reinterpret_cast<const uint4*>(X + (int64_t)gm * K + k0 + load_k_off);
                } else {
                    x_reg[p] = {0, 0, 0, 0};
                }
            }
        };

        auto store_regs_to_lds = [&]() {
            #pragma unroll
            for (int p = 0; p < W_PASSES; ++p) {
                *reinterpret_cast<uint4*>(&sW[p * 16 + load_row_base][load_k_off]) = w_reg[p];
            }
            #pragma unroll
            for (int p = 0; p < X_PASSES; ++p) {
                *reinterpret_cast<uint4*>(&sX[p * 16 + load_row_base][load_k_off]) = x_reg[p];
            }
        };

        prefetch_regs(0);
        store_regs_to_lds();
        __syncthreads();

        for (int k0 = 0; k0 < K; k0 += BK) {
            const bool has_next = (k0 + BK < K);
            if (has_next) {
                prefetch_regs(k0 + BK);
            }

            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int k_lds = ks * 16 + l_hi * 4;
                shortx4 a_frag[BM_TILES];
                #pragma unroll
                for (int mt = 0; mt < BM_TILES; ++mt) {
                    a_frag[mt] = *reinterpret_cast<const shortx4*>(
                        &sX[mt * 16 + l_lo][k_lds]);
                }
                #pragma unroll
                for (int nt = 0; nt < BN_PER_WAVE_TILES; ++nt) {
                    shortx4 b_frag = *reinterpret_cast<const shortx4*>(
                        &sW[w_wave_base + nt * 16 + l_lo][k_lds]);
                    #pragma unroll
                    for (int mt = 0; mt < BM_TILES; ++mt) {
                        acc[mt][nt] = mmac_bf16_16x16x16(a_frag[mt], b_frag, acc[mt][nt]);
                    }
                }
            }

            if (has_next) {
                __syncthreads();
                store_regs_to_lds();
                __syncthreads();
            }
        }

        // Update running per-lane argmax (bf16-rounded to match F.linear().max() semantics)
        #pragma unroll
        for (int mt = 0; mt < BM_TILES; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < BN_PER_WAVE_TILES; ++nt) {
                int gn_base = n_block + w_wave_base + nt * 16 + l_hi;
                floatx4 c = acc[mt][nt];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int idx = gn_base + j * 4;
                    if (idx < valid_N) {
                        float val = __bfloat162float(__float2bfloat16(c[j]));
                        if (val > best_val[mt] || (val == best_val[mt] && idx < best_idx[mt])) {
                            best_val[mt] = val;
                            best_idx[mt] = idx;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    __shared__ float s_val[NWAVES][BM];
    __shared__ int32_t s_idx[NWAVES][BM];

    #pragma unroll
    for (int mt = 0; mt < BM_TILES; ++mt) {
        float v = best_val[mt];
        int32_t idx = best_idx[mt];
        #pragma unroll
        for (int off : {16, 32}) {
            float ov = __shfl_xor(v, off, 64);
            int32_t oidx = __shfl_xor(idx, off, 64);
            if (ov > v || (ov == v && oidx < idx)) {
                v = ov;
                idx = oidx;
            }
        }
        if (l_hi == 0) {
            s_val[wave_id][mt * 16 + l_lo] = v;
            s_idx[wave_id][mt * 16 + l_lo] = idx;
        }
    }
    __syncthreads();

    if (wave_id == 0 && tid < BM) {
        int gm = m_block + tid;
        if (gm < M) {
            float v = s_val[0][tid];
            int32_t idx = s_idx[0][tid];
            #pragma unroll
            for (int w = 1; w < NWAVES; ++w) {
                float ov = s_val[w][tid];
                int32_t oidx = s_idx[w][tid];
                if (ov > v || (ov == v && oidx < idx)) {
                    v = ov;
                    idx = oidx;
                }
            }
            part_vals[(int64_t)gm * G + bid] = v;
            part_idxs[(int64_t)gm * G + bid] = idx;
        }
    }
}

__global__ __launch_bounds__(256)
void skinny_argmax_stage2_kernel(
    const float* __restrict__ part_vals,
    const int32_t* __restrict__ part_idxs,
    float* __restrict__ out_vals,
    int64_t* __restrict__ out_idxs,
    int G,
    int64_t vocab_start) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    float v = -std::numeric_limits<float>::infinity();
    int32_t idx = 0;
    const float* pv = part_vals + (int64_t)m * G;
    const int32_t* pi = part_idxs + (int64_t)m * G;
    for (int i = tid; i < G; i += 256) {
        float ov = pv[i];
        int32_t oidx = pi[i];
        if (ov > v || (ov == v && oidx < idx)) {
            v = ov;
            idx = oidx;
        }
    }
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        float ov = __shfl_xor(v, off, 64);
        int32_t oidx = __shfl_xor(idx, off, 64);
        if (ov > v || (ov == v && oidx < idx)) {
            v = ov;
            idx = oidx;
        }
    }
    __shared__ float sv[4];
    __shared__ int32_t si[4];
    if ((tid & 63) == 0) {
        sv[tid >> 6] = v;
        si[tid >> 6] = idx;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = sv[0];
        int32_t bi = si[0];
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) {
                bv = sv[w];
                bi = si[w];
            }
        }
        if (out_vals != nullptr) out_vals[m] = bv;
        out_idxs[m] = vocab_start + (int64_t)bi;
    }
}

}  // namespace

void skinny_bf16_gemm(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    torch::Tensor& out,
    int64_t variant) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && out.is_cuda(),
                "skinny_bf16_gemm: x, weight, out must be CUDA/HIP tensors");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() && out.is_contiguous(),
                "skinny_bf16_gemm: x, weight, out must be contiguous");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 &&
                weight.scalar_type() == at::kBFloat16 &&
                out.scalar_type() == at::kBFloat16,
                "skinny_bf16_gemm: x, weight, out must be bfloat16");
    TORCH_CHECK(x.dim() == 2 && weight.dim() == 2 && out.dim() == 2,
                "skinny_bf16_gemm: x, weight, out must be 2D");

    const int M = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    const int N = static_cast<int>(weight.size(0));
    TORCH_CHECK(weight.size(1) == K && out.size(0) == M && out.size(1) == N,
                "skinny_bf16_gemm: shape mismatch");
    TORCH_CHECK(K > 0 && (K & 127) == 0,
                "skinny_bf16_gemm: K must be a positive multiple of 128, got ", K);
    if (M == 0 || N == 0) return;

    const c10::DeviceGuard device_guard(x.device());
    const hipStream_t stream = at::hip::getCurrentHIPStream().stream();

    int v = static_cast<int>(variant);
    if (v == 0) {
        if (M <= 16) v = 2;       // BM=16, BN=128
        else if (M <= 32) v = 4;  // BM=32, BN=128
        else if (M <= 48) v = 6;  // BM=48, BN=128
        else if (M <= 64) v = 8;  // BM=64, BN=128
        else v = 10;              // BM=80, BN=128
    }

    const auto* x_p = reinterpret_cast<const uint16_t*>(x.data_ptr());
    const auto* w_p = reinterpret_cast<const uint16_t*>(weight.data_ptr());
    auto* o_p = reinterpret_cast<uint16_t*>(out.data_ptr());
    const dim3 block(256);

    switch (v) {
        case 1:  hipLaunchKernelGGL((skinny_mmac_bk128_gemm_kernel<1, 1>), dim3((N + 63) / 64, (M + 15) / 16), block, 0, stream, x_p, w_p, o_p, M, N, K); break;
        case 2:  hipLaunchKernelGGL((skinny_mmac_bk128_gemm_kernel<1, 2>), dim3((N + 127) / 128, (M + 15) / 16), block, 0, stream, x_p, w_p, o_p, M, N, K); break;
        case 3:  hipLaunchKernelGGL((skinny_mmac_bk128_gemm_kernel<2, 1>), dim3((N + 63) / 64, (M + 31) / 32), block, 0, stream, x_p, w_p, o_p, M, N, K); break;
        case 4:  hipLaunchKernelGGL((skinny_mmac_bk128_gemm_kernel<2, 2>), dim3((N + 127) / 128, (M + 31) / 32), block, 0, stream, x_p, w_p, o_p, M, N, K); break;
        case 5:  hipLaunchKernelGGL((skinny_mmac_bk128_gemm_kernel<3, 1>), dim3((N + 63) / 64, (M + 47) / 48), block, 0, stream, x_p, w_p, o_p, M, N, K); break;
        case 6:  hipLaunchKernelGGL((skinny_mmac_bk128_gemm_kernel<3, 2>), dim3((N + 127) / 128, (M + 47) / 48), block, 0, stream, x_p, w_p, o_p, M, N, K); break;
        case 7:  hipLaunchKernelGGL((skinny_mmac_bk128_gemm_kernel<4, 1>), dim3((N + 63) / 64, (M + 63) / 64), block, 0, stream, x_p, w_p, o_p, M, N, K); break;
        case 8:  hipLaunchKernelGGL((skinny_mmac_bk128_gemm_kernel<4, 2>), dim3((N + 127) / 128, (M + 63) / 64), block, 0, stream, x_p, w_p, o_p, M, N, K); break;
        case 9:  hipLaunchKernelGGL((skinny_mmac_bk128_gemm_kernel<5, 1>), dim3((N + 63) / 64, (M + 79) / 80), block, 0, stream, x_p, w_p, o_p, M, N, K); break;
        case 10: hipLaunchKernelGGL((skinny_mmac_bk128_gemm_kernel<5, 2>), dim3((N + 127) / 128, (M + 79) / 80), block, 0, stream, x_p, w_p, o_p, M, N, K); break;
        default: TORCH_CHECK(false, "skinny_bf16_gemm: invalid variant ", v, " (expected 0..10)");
    }
    const hipError_t err = hipGetLastError();
    TORCH_CHECK(err == hipSuccess, "skinny_bf16_gemm launch failed: ", hipGetErrorString(err));
}

void skinny_bf16_gemm_argmax(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    torch::Tensor& part_vals,
    torch::Tensor& part_idxs,
    torch::Tensor& out_vals,
    torch::Tensor& out_idxs,
    int64_t valid_n,
    int64_t vocab_start,
    int64_t variant) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() &&
                part_vals.is_cuda() && part_idxs.is_cuda() &&
                out_vals.is_cuda() && out_idxs.is_cuda(),
                "skinny_bf16_gemm_argmax: all tensors must be CUDA/HIP tensors");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() &&
                part_vals.is_contiguous() && part_idxs.is_contiguous() &&
                out_vals.is_contiguous() && out_idxs.is_contiguous(),
                "skinny_bf16_gemm_argmax: all tensors must be contiguous");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && weight.scalar_type() == at::kBFloat16,
                "skinny_bf16_gemm_argmax: x and weight must be bfloat16");
    TORCH_CHECK(part_vals.scalar_type() == at::kFloat && out_vals.scalar_type() == at::kFloat,
                "skinny_bf16_gemm_argmax: part_vals and out_vals must be float32");
    TORCH_CHECK(part_idxs.scalar_type() == at::kInt && out_idxs.scalar_type() == at::kLong,
                "skinny_bf16_gemm_argmax: part_idxs must be int32 and out_idxs must be int64");
    TORCH_CHECK(x.dim() == 2 && weight.dim() == 2 && part_vals.dim() == 2 && part_idxs.dim() == 2,
                "skinny_bf16_gemm_argmax: x, weight, part_vals, part_idxs must be 2D");

    const int M = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    const int N = static_cast<int>(weight.size(0));
    const int G = static_cast<int>(part_vals.size(1));
    const int vN = static_cast<int>(valid_n);

    TORCH_CHECK(weight.size(1) == K, "skinny_bf16_gemm_argmax: K mismatch");
    TORCH_CHECK(K > 0 && (K & 127) == 0,
                "skinny_bf16_gemm_argmax: K must be a positive multiple of 128, got ", K);
    TORCH_CHECK(vN > 0 && vN <= N,
                "skinny_bf16_gemm_argmax: valid_n must be in (0, N], got ", vN, " vs N=", N);
    TORCH_CHECK(G > 0 && part_vals.size(0) == M && part_idxs.size(0) == M && part_idxs.size(1) == G,
                "skinny_bf16_gemm_argmax: part_vals/part_idxs shape mismatch");
    TORCH_CHECK(out_vals.numel() == M && out_idxs.numel() == M,
                "skinny_bf16_gemm_argmax: out_vals/out_idxs size mismatch");
    if (M == 0) return;

    const c10::DeviceGuard device_guard(x.device());
    const hipStream_t stream = at::hip::getCurrentHIPStream().stream();

    int v = static_cast<int>(variant);
    if (v == 0) {
        if (M <= 16) v = 2;
        else if (M <= 32) v = 4;
        else v = 6;
    }

    const auto* x_p = reinterpret_cast<const uint16_t*>(x.data_ptr());
    const auto* w_p = reinterpret_cast<const uint16_t*>(weight.data_ptr());
    auto* pv_p = part_vals.data_ptr<float>();
    auto* pi_p = part_idxs.data_ptr<int32_t>();
    auto* ov_p = out_vals.data_ptr<float>();
    auto* oi_p = out_idxs.data_ptr<int64_t>();
    const dim3 block(256);

    switch (v) {
        case 1: hipLaunchKernelGGL((skinny_mmac_bk128_argmax_stage1_kernel<1, 1>), dim3(G, (M + 15) / 16), block, 0, stream, x_p, w_p, pv_p, pi_p, M, vN, K); break;
        case 2: hipLaunchKernelGGL((skinny_mmac_bk128_argmax_stage1_kernel<1, 2>), dim3(G, (M + 15) / 16), block, 0, stream, x_p, w_p, pv_p, pi_p, M, vN, K); break;
        case 3: hipLaunchKernelGGL((skinny_mmac_bk128_argmax_stage1_kernel<2, 1>), dim3(G, (M + 31) / 32), block, 0, stream, x_p, w_p, pv_p, pi_p, M, vN, K); break;
        case 4: hipLaunchKernelGGL((skinny_mmac_bk128_argmax_stage1_kernel<2, 2>), dim3(G, (M + 31) / 32), block, 0, stream, x_p, w_p, pv_p, pi_p, M, vN, K); break;
        case 5: hipLaunchKernelGGL((skinny_mmac_bk128_argmax_stage1_kernel<3, 1>), dim3(G, (M + 47) / 48), block, 0, stream, x_p, w_p, pv_p, pi_p, M, vN, K); break;
        case 6: hipLaunchKernelGGL((skinny_mmac_bk128_argmax_stage1_kernel<3, 2>), dim3(G, (M + 47) / 48), block, 0, stream, x_p, w_p, pv_p, pi_p, M, vN, K); break;
        default: TORCH_CHECK(false, "skinny_bf16_gemm_argmax: invalid variant ", v, " (expected 0..6)");
    }
    hipLaunchKernelGGL(skinny_argmax_stage2_kernel, dim3(M), block, 0, stream, pv_p, pi_p, ov_p, oi_p, G, vocab_start);
    const hipError_t err = hipGetLastError();
    TORCH_CHECK(err == hipSuccess, "skinny_bf16_gemm launch failed: ", hipGetErrorString(err));
}

}  // namespace gemm
}  // namespace aiter
