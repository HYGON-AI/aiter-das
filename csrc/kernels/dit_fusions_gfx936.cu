// SPDX-License-Identifier: MIT
// Modifications Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPException.h>
#include <cstring>

#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPStream.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

// The wave64 layouts and matrix instructions in this backend target gfx936.
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)
namespace aiter {

static void check_device(const torch::Tensor& first, std::initializer_list<torch::Tensor> rest) {
    TORCH_CHECK(first.is_cuda(), "expected a GPU tensor");
    for (const auto& tensor : rest)
        TORCH_CHECK(tensor.device() == first.device(), "all tensors must be on the same GPU");
    const char* arch = at::cuda::getDeviceProperties(first.get_device())->gcnArchName;
    TORCH_CHECK(std::strncmp(arch, "gfx936", 6) == 0 && (arch[6] == ':' || arch[6] == 0),
                "this kernel is specialized for gfx936");
}


typedef uint32_t v2u32 __attribute__((ext_vector_type(2)));
typedef float v4f32 __attribute__((ext_vector_type(4)));
typedef uint32_t v4u32 __attribute__((ext_vector_type(4)));
typedef float f32x2 __attribute__((ext_vector_type(2)));

static __device__ __forceinline__ float bf16_low_to_f32(uint32_t w) {
    return __uint_as_float(w << 16);
}

static __device__ __forceinline__ float bf16_high_to_f32(uint32_t w) {
    return __uint_as_float(w & 0xffff0000u);
}

static __device__ __forceinline__ float bf16_u16_to_f32(uint16_t b) {
    return __uint_as_float(((uint32_t)b) << 16);
}

static __device__ __forceinline__ uint16_t f32_to_bf16_u16(float v) {
    if (v != v) return 0x7fc0u;
    uint32_t u = __float_as_uint(v);
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7fffu + lsb) >> 16);
}

static __device__ __forceinline__ uint32_t pack_bf16_pair_u32(float a, float b) {
    uint32_t ba = __float_as_uint(a), bb = __float_as_uint(b);
    uint32_t ra = (a == a) ? (ba + 0x7fffu + ((ba >> 16) & 1u)) : 0x7fc00000u;
    uint32_t rb = (b == b) ? (bb + 0x7fffu + ((bb >> 16) & 1u)) : 0x7fc00000u;
    return __builtin_amdgcn_perm(rb, ra, 0x07060302u);
}

static __device__ __forceinline__ uint32_t pack4_i8_nan(float v0, float v1, float v2, float v3, float factor) {
    float r0 = nearbyintf(v0 * factor);
    float r1 = nearbyintf(v1 * factor);
    float r2 = nearbyintf(v2 * factor);
    float r3 = nearbyintf(v3 * factor);
    int8_t q0 = (r0 == r0) ? (int8_t)fminf(fmaxf(r0, -127.0f), 127.0f) : (int8_t)(-128);
    int8_t q1 = (r1 == r1) ? (int8_t)fminf(fmaxf(r1, -127.0f), 127.0f) : (int8_t)(-128);
    int8_t q2 = (r2 == r2) ? (int8_t)fminf(fmaxf(r2, -127.0f), 127.0f) : (int8_t)(-128);
    int8_t q3 = (r3 == r3) ? (int8_t)fminf(fmaxf(r3, -127.0f), 127.0f) : (int8_t)(-128);
    return (uint32_t)(uint8_t)q0
        | ((uint32_t)(uint8_t)q1 << 8)
        | ((uint32_t)(uint8_t)q2 << 16)
        | ((uint32_t)(uint8_t)q3 << 24);
}

static __device__ __forceinline__ float warp_max_dpp64(float v) {
#if defined(__gfx936__)
    uint32_t u = __float_as_uint(v);
    u = __float_as_uint(fmaxf(__uint_as_float(u), __uint_as_float(__builtin_amdgcn_mov_dpp(u, 0xB1, 0xf, 0xf, true))));
    u = __float_as_uint(fmaxf(__uint_as_float(u), __uint_as_float(__builtin_amdgcn_mov_dpp(u, 0x4E, 0xf, 0xf, true))));
    u = __float_as_uint(fmaxf(__uint_as_float(u), __uint_as_float(__builtin_amdgcn_mov_dpp(u, 0x141, 0xf, 0xf, true))));
    u = __float_as_uint(fmaxf(__uint_as_float(u), __uint_as_float(__builtin_amdgcn_mov_dpp(u, 0x140, 0xf, 0xf, true))));
    v = __uint_as_float(u);
    v = fmaxf(v, __shfl_xor(v, 16));
    v = fmaxf(v, __shfl_xor(v, 32));
    return v;
#else
    #pragma unroll
    for (int offset = 32; offset >= 1; offset >>= 1) {
        v = fmaxf(v, __shfl_xor(v, offset));
    }
    return v;
#endif
}

// Fused ResidualAdd + RMSNorm + DynamicQuant
template <bool RES_IS_BF16, bool HAS_DELTA, bool WRITE_RES, bool WRITE_NORM_BF16, bool WRITE_QUANT>
__global__ void __launch_bounds__(256)
residual_rmsnorm_smoothquant_4096_kernel(
    const void* __restrict__ ResIn,
    const uint16_t* __restrict__ Delta,
    void* __restrict__ ResOut,
    const float* __restrict__ Weight,
    const float* __restrict__ Inverse,
    int8_t* __restrict__ QOut,
    float* __restrict__ ScaleOut,
    uint16_t* __restrict__ NormOut,
    int64_t M,
    float eps
) {
    const int tid = threadIdx.x;
    const int wave_id = tid >> 6;
    const int lane = tid & 63;
    const int64_t row = (int64_t)blockIdx.x * 4 + wave_id;
    if (row >= M) return;

    const int64_t row_off = row * 4096;
    float4 r[16];
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        int col = j * 256 + lane * 4;
        float4 x;
        if constexpr (RES_IS_BF16) {
            const uint16_t* __restrict__ rp = reinterpret_cast<const uint16_t*>(ResIn) + row_off + col;
            v2u32 v = __builtin_nontemporal_load(reinterpret_cast<const v2u32*>(rp));
            x.x = bf16_low_to_f32(v[0]);
            x.y = bf16_high_to_f32(v[0]);
            x.z = bf16_low_to_f32(v[1]);
            x.w = bf16_high_to_f32(v[1]);
        } else {
            const float* __restrict__ rp = reinterpret_cast<const float*>(ResIn) + row_off + col;
            v4f32 xv = __builtin_nontemporal_load(reinterpret_cast<const v4f32*>(rp));
            x = make_float4(xv[0], xv[1], xv[2], xv[3]);
        }
        if constexpr (HAS_DELTA) {
            v2u32 dv = __builtin_nontemporal_load(reinterpret_cast<const v2u32*>(Delta + row_off + col));
            x.x += bf16_low_to_f32(dv[0]);
            x.y += bf16_high_to_f32(dv[0]);
            x.z += bf16_low_to_f32(dv[1]);
            x.w += bf16_high_to_f32(dv[1]);
        }
        r[j] = x;
        if constexpr (WRITE_RES) {
            if constexpr (RES_IS_BF16) {
                uint16_t* __restrict__ op = reinterpret_cast<uint16_t*>(ResOut) + row_off + col;
                v2u32 ov;
                ov[0] = pack_bf16_pair_u32(x.x, x.y);
                ov[1] = pack_bf16_pair_u32(x.z, x.w);
                __builtin_nontemporal_store(ov, reinterpret_cast<v2u32*>(op));
            } else {
                float* __restrict__ op = reinterpret_cast<float*>(ResOut) + row_off + col;
                v4f32 xv = {x.x, x.y, x.z, x.w};
                __builtin_nontemporal_store(xv, reinterpret_cast<v4f32*>(op));
            }
        }
        a0 += x.x * x.x;
        a1 += x.y * x.y;
        a2 += x.z * x.z;
        a3 += x.w * x.w;
    }

    float total = ((a0 + a1) + a2) + a3;
    #pragma unroll
    for (int offset = 1; offset <= 32; offset <<= 1) {
        total += __shfl_xor(total, offset);
    }
    float mean = total * (1.0f / 4096.0f);
    float rstd = (float)rsqrt((double)(mean + eps));

    if constexpr (!RES_IS_BF16 && WRITE_NORM_BF16 && WRITE_QUANT) {
        // Preserve the compiled attention reduction while keeping one wave per row.
        float chunks[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float4 lo = r[j], hi = r[j + 8];
            float p0 = fmaf(lo.x, lo.x, hi.x * hi.x);
            float p1 = fmaf(lo.y, lo.y, hi.y * hi.y);
            float p2 = fmaf(lo.z, lo.z, hi.z * hi.z);
            float p3 = fmaf(lo.w, lo.w, hi.w * hi.w);
            // Each odd lane finishes the eight consecutive terms of one reference lane.
            float first = ((p0 + p1) + p2) + p3;
            float v = (((__shfl_xor(first, 1) + p0) + p1) + p2) + p3;
            #pragma unroll
            for (int off = 16; off >= 2; off /= 2) v += __shfl_xor(v, off);
            chunks[j] = v + __shfl_xor(v, 32);
        }
        float g0 = chunks[0] + chunks[1], g1 = chunks[2] + chunks[3];
        float g2 = chunks[4] + chunks[5], g3 = chunks[6] + chunks[7];
        total = __shfl((g0 + g2) + (g1 + g3), 1);
        rstd = __builtin_amdgcn_rsqf(fmaf(total, 1.f / 4096, eps));
    }

    uint32_t b_lo[16], b_hi[16];
    float local_max = 0.0f;

    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        int col = j * 256 + lane * 4;
        float4 wv = *reinterpret_cast<const float4*>(Weight + col);
        float4 xv = r[j];
        float v0 = (xv.x * rstd) * (wv.x + 1.0f);
        float v1 = (xv.y * rstd) * (wv.y + 1.0f);
        float v2 = (xv.z * rstd) * (wv.z + 1.0f);
        float v3 = (xv.w * rstd) * (wv.w + 1.0f);
        uint32_t p0 = pack_bf16_pair_u32(v0, v1);
        uint32_t p1 = pack_bf16_pair_u32(v2, v3);
        if constexpr (WRITE_NORM_BF16) {
            v2u32 nv;
            nv[0] = p0;
            nv[1] = p1;
            __builtin_nontemporal_store(nv, reinterpret_cast<v2u32*>(NormOut + row_off + col));
        }
        if constexpr (WRITE_QUANT) {
            b_lo[j] = p0;
            b_hi[j] = p1;
            float4 iv = *reinterpret_cast<const float4*>(Inverse + col);
            float z0 = bf16_low_to_f32(p0) * iv.x;
            float z1 = bf16_high_to_f32(p0) * iv.y;
            float z2 = bf16_low_to_f32(p1) * iv.z;
            float z3 = bf16_high_to_f32(p1) * iv.w;
            float m0 = fmaxf((z0 == z0) ? fabsf(z0) : 0.0f, (z1 == z1) ? fabsf(z1) : 0.0f);
            float m1 = fmaxf((z2 == z2) ? fabsf(z2) : 0.0f, (z3 == z3) ? fabsf(z3) : 0.0f);
            local_max = fmaxf(local_max, fmaxf(m0, m1));
        }
    }

    if constexpr (WRITE_QUANT) {
        #pragma unroll
        for (int offset = 32; offset >= 1; offset >>= 1) {
            local_max = fmaxf(local_max, __shfl_xor(local_max, offset));
        }
        double denom = (local_max > 0.0f) ? (double)local_max : 1.0;
        float factor = (local_max > 0.0f) ? (float)(127.0 / denom) : 0.0f;
        if (lane == 0) {
            ScaleOut[row] = (float)((double)local_max / 127.0);
        }
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int col = j * 256 + lane * 4;
            float4 iv = *reinterpret_cast<const float4*>(Inverse + col);
            uint32_t p0 = b_lo[j];
            uint32_t p1 = b_hi[j];
            float z0 = bf16_low_to_f32(p0) * iv.x;
            float z1 = bf16_high_to_f32(p0) * iv.y;
            float z2 = bf16_low_to_f32(p1) * iv.z;
            float z3 = bf16_high_to_f32(p1) * iv.w;
            uint32_t q4 = pack4_i8_nan(z0, z1, z2, z3, factor);
            __builtin_nontemporal_store(q4, reinterpret_cast<uint32_t*>(QOut + row_off + col));
        }
    }
}

template <bool RES_IS_BF16, bool HAS_DELTA, bool WRITE_RES, bool WRITE_NORM_BF16, bool WRITE_QUANT>
static void launch_residual_rmsnorm_smoothquant(
    dim3 grid, hipStream_t stream,
    const void* res_in, const uint16_t* delta, void* res_out,
    const float* weight, const float* inv,
    int8_t* q_out, float* scale_out, uint16_t* norm_out,
    int64_t m, float eps
) {
    residual_rmsnorm_smoothquant_4096_kernel<RES_IS_BF16, HAS_DELTA, WRITE_RES, WRITE_NORM_BF16, WRITE_QUANT>
        <<<grid, dim3(256), 0, stream>>>(res_in, delta, res_out, weight, inv, q_out, scale_out, norm_out, m, eps);
}

void residual_rmsnorm_smoothquant(
    torch::Tensor residual_in,
    torch::Tensor delta,
    torch::Tensor residual_out,
    torch::Tensor norm_weight,
    torch::Tensor inverse,
    torch::Tensor q_out,
    torch::Tensor scale_out,
    torch::Tensor norm_bf16_out,
    double eps,
    bool has_delta,
    bool write_residual,
    bool write_norm_bf16,
    bool write_quant
) {
    check_device(residual_in, {delta, residual_out, norm_weight, inverse, q_out, scale_out, norm_bf16_out});
    TORCH_CHECK(residual_in.is_cuda() && residual_in.dim() == 2 && residual_in.size(1) == 4096 && residual_in.is_contiguous(),
                "residual_in must be contiguous GPU [M, 4096]");
    bool res_bf16 = residual_in.scalar_type() == at::kBFloat16;
    TORCH_CHECK(res_bf16 || residual_in.scalar_type() == at::kFloat, "residual_in must be BF16 or FP32");
    TORCH_CHECK(norm_weight.is_cuda() && norm_weight.scalar_type() == at::kFloat && norm_weight.numel() == 4096 && norm_weight.is_contiguous(),
                "norm_weight must be contiguous GPU FP32 [4096]");
    int64_t m = residual_in.size(0);
    if (m == 0) return;
    if (has_delta) {
        TORCH_CHECK(delta.is_cuda() && delta.scalar_type() == at::kBFloat16 && delta.sizes() == residual_in.sizes() && delta.is_contiguous(),
                    "delta must be contiguous GPU BF16 matching residual_in");
    }
    if (write_residual) {
        TORCH_CHECK(residual_out.is_cuda() && residual_out.scalar_type() == residual_in.scalar_type() && residual_out.sizes() == residual_in.sizes() && residual_out.is_contiguous(),
                    "residual_out mismatch");
    }
    if (write_norm_bf16) {
        TORCH_CHECK(norm_bf16_out.is_cuda() && norm_bf16_out.scalar_type() == at::kBFloat16 && norm_bf16_out.sizes() == residual_in.sizes() && norm_bf16_out.is_contiguous(),
                    "norm_bf16_out mismatch");
    }
    if (write_quant) {
        TORCH_CHECK(inverse.is_cuda() && inverse.scalar_type() == at::kFloat && inverse.numel() == 4096 && inverse.is_contiguous(), "inverse mismatch");
        TORCH_CHECK(q_out.is_cuda() && q_out.scalar_type() == at::kChar && q_out.sizes() == residual_in.sizes() && q_out.is_contiguous(), "q_out mismatch");
        TORCH_CHECK(scale_out.is_cuda() && scale_out.scalar_type() == at::kFloat && scale_out.numel() == m && scale_out.is_contiguous(), "scale_out mismatch");
    }

    c10::OptionalDeviceGuard guard(residual_in.device());
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    dim3 grid((unsigned)((m + 3) / 4));
    const void* rp = residual_in.data_ptr();
    const uint16_t* dp = has_delta ? reinterpret_cast<const uint16_t*>(delta.data_ptr()) : nullptr;
    void* rop = write_residual ? residual_out.data_ptr() : nullptr;
    const float* wp = norm_weight.data_ptr<float>();
    const float* ip = write_quant ? inverse.data_ptr<float>() : nullptr;
    int8_t* qp = write_quant ? q_out.data_ptr<int8_t>() : nullptr;
    float* sp = write_quant ? scale_out.data_ptr<float>() : nullptr;
    uint16_t* np = write_norm_bf16 ? reinterpret_cast<uint16_t*>(norm_bf16_out.data_ptr()) : nullptr;
    float feps = (float)eps;

    int key = (res_bf16 ? 16 : 0) | (has_delta ? 8 : 0) | (write_residual ? 4 : 0) | (write_norm_bf16 ? 2 : 0) | (write_quant ? 1 : 0);
    switch (key) {
        case 0b01111: launch_residual_rmsnorm_smoothquant<false, true, true, true, true>(grid, stream, rp, dp, rop, wp, ip, qp, sp, np, m, feps); break;
        case 0b01101: launch_residual_rmsnorm_smoothquant<false, true, true, false, true>(grid, stream, rp, dp, rop, wp, ip, qp, sp, np, m, feps); break;
        case 0b01110: launch_residual_rmsnorm_smoothquant<false, true, true, true, false>(grid, stream, rp, dp, rop, wp, ip, qp, sp, np, m, feps); break;
        case 0b01011: launch_residual_rmsnorm_smoothquant<false, true, false, true, true>(grid, stream, rp, dp, rop, wp, ip, qp, sp, np, m, feps); break;
        case 0b01001: launch_residual_rmsnorm_smoothquant<false, true, false, false, true>(grid, stream, rp, dp, rop, wp, ip, qp, sp, np, m, feps); break;
        case 0b00011: launch_residual_rmsnorm_smoothquant<false, false, false, true, true>(grid, stream, rp, dp, rop, wp, ip, qp, sp, np, m, feps); break;
        case 0b00001: launch_residual_rmsnorm_smoothquant<false, false, false, false, true>(grid, stream, rp, dp, rop, wp, ip, qp, sp, np, m, feps); break;
        case 0b00010: launch_residual_rmsnorm_smoothquant<false, false, false, true, false>(grid, stream, rp, dp, rop, wp, ip, qp, sp, np, m, feps); break;
        case 0b11111: launch_residual_rmsnorm_smoothquant<true, true, true, true, true>(grid, stream, rp, dp, rop, wp, ip, qp, sp, np, m, feps); break;
        case 0b11101: launch_residual_rmsnorm_smoothquant<true, true, true, false, true>(grid, stream, rp, dp, rop, wp, ip, qp, sp, np, m, feps); break;
        case 0b11110: launch_residual_rmsnorm_smoothquant<true, true, true, true, false>(grid, stream, rp, dp, rop, wp, ip, qp, sp, np, m, feps); break;
        case 0b10011: launch_residual_rmsnorm_smoothquant<true, false, false, true, true>(grid, stream, rp, dp, rop, wp, ip, qp, sp, np, m, feps); break;
        case 0b10001: launch_residual_rmsnorm_smoothquant<true, false, false, false, true>(grid, stream, rp, dp, rop, wp, ip, qp, sp, np, m, feps); break;
        case 0b10010: launch_residual_rmsnorm_smoothquant<true, false, false, true, false>(grid, stream, rp, dp, rop, wp, ip, qp, sp, np, m, feps); break;
        default: TORCH_CHECK(false, "Unsupported flag combination in residual_rmsnorm_smoothquant");
    }
}

// Fused QKV Permute + RMSNorm + RoPE
template <bool INV_I64, bool V_VEC4, bool CP8_PACK>
__global__ void __launch_bounds__(256)
qkv_permute_norm_rope_kernel(
    const uint16_t* __restrict__ Q,
    const uint16_t* __restrict__ K,
    const uint16_t* __restrict__ V,
    const float* __restrict__ QWeight,
    const float* __restrict__ KWeight,
    const void* __restrict__ InvPerm,
    const float* __restrict__ Rope,
    uint16_t* __restrict__ QOut,
    uint16_t* __restrict__ KOut,
    uint16_t* __restrict__ VOut,
    int64_t M,
    int64_t q_stride0,
    int64_t k_stride0,
    int64_t v_stride0,
    int64_t rope_stride0,
    int64_t mod_c0,
    int64_t mod_c1,
    int half_rot,
    float eps
) {
    const int64_t row = (int64_t)blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int hw_id = tid >> 5;
    const int l32 = tid & 31;

    __shared__ int64_t s_src;
    __shared__ int s_mod;
    __shared__ float s_sin[64];
    __shared__ float s_cos[64];
    __shared__ float s_qw[128];
    __shared__ float s_kw[128];
    __shared__ float smem_h[8 * 128];
    __shared__ uint16_t smem_b[8 * 128];

    if (tid == 0) {
        int64_t src;
        if constexpr (INV_I64) {
            src = reinterpret_cast<const int64_t*>(InvPerm)[row];
        } else {
            src = (int64_t)reinterpret_cast<const int32_t*>(InvPerm)[row];
        }
        s_src = src;
        s_mod = (int)(src >= mod_c0) + (int)(src >= mod_c1);
    }
    if (tid < half_rot) {
        const float* __restrict__ rp = Rope + row * rope_stride0;
        s_sin[tid] = rp[tid];
        s_cos[tid] = rp[tid + half_rot];
    }
    __syncthreads();

    const int64_t src = s_src;
    const int mod = s_mod;
    if (tid < 128) {
        s_qw[tid] = QWeight[(int64_t)mod * 128 + tid] + 1.0f;
    } else {
        s_kw[tid - 128] = KWeight[(int64_t)mod * 128 + (tid - 128)] + 1.0f;
    }

    const uint16_t* __restrict__ v_src = V + src * v_stride0;
    if constexpr (CP8_PACK) {
        v2u32 vv = __builtin_nontemporal_load(reinterpret_cast<const v2u32*>(v_src + hw_id * 128 + l32 * 4));
        uint16_t* __restrict__ v_dst = QOut + ((int64_t)hw_id * M + row) * 768 + 640 + l32 * 4;
        __builtin_nontemporal_store(vv, reinterpret_cast<v2u32*>(v_dst));
    } else if constexpr (V_VEC4) {
        uint16_t* __restrict__ v_dst = VOut + row * 1024;
        if (tid < 128) {
            v4u32 vv = __builtin_nontemporal_load(reinterpret_cast<const v4u32*>(v_src + tid * 8));
            __builtin_nontemporal_store(vv, reinterpret_cast<v4u32*>(v_dst + tid * 8));
        }
    } else {
        uint16_t* __restrict__ v_dst = VOut + row * 1024;
        v2u32 vv = __builtin_nontemporal_load(reinterpret_cast<const v2u32*>(v_src + tid * 4));
        __builtin_nontemporal_store(vv, reinterpret_cast<v2u32*>(v_dst + tid * 4));
    }
    __syncthreads();

    float* __restrict__ hw_f = smem_h + hw_id * 128;
    uint16_t* __restrict__ hw_b = smem_b + hw_id * 128;

    auto process_head = [&](const uint16_t* __restrict__ in_ptr, uint16_t* __restrict__ out_ptr, const float* __restrict__ s_w) {
        v2u32 xv = __builtin_nontemporal_load(reinterpret_cast<const v2u32*>(in_ptr + l32 * 4));
        float x0 = bf16_low_to_f32(xv[0]);
        float x1 = bf16_high_to_f32(xv[0]);
        float x2 = bf16_low_to_f32(xv[1]);
        float x3 = bf16_high_to_f32(xv[1]);
        float a0 = x0 * x0, a1 = x1 * x1, a2 = x2 * x2, a3 = x3 * x3;
        float sq = ((a0 + a1) + a2) + a3;
        #pragma unroll
        for (int off = 1; off <= 16; off <<= 1) {
            sq += __shfl_xor(sq, off);
        }
        float mean = sq * (1.0f / 128.0f);
        float rstd = (float)rsqrt((double)(mean + eps));

        int col4 = l32 * 4;
        hw_f[col4 + 0] = (x0 * rstd) * s_w[col4 + 0];
        hw_f[col4 + 1] = (x1 * rstd) * s_w[col4 + 1];
        hw_f[col4 + 2] = (x2 * rstd) * s_w[col4 + 2];
        hw_f[col4 + 3] = (x3 * rstd) * s_w[col4 + 3];
        __asm__ __volatile__("s_waitcnt lgkmcnt(0)" ::: "memory");

        #pragma unroll
        for (int p_off = 0; p_off < 64; p_off += 32) {
            int p = l32 + p_off;
            bool rot = (p < half_rot);
            int d0 = rot ? p : (2 * p);
            int d1 = rot ? (p + half_rot) : (2 * p + 1);
            float a = hw_f[d0];
            float b = hw_f[d1];
            float o0 = a, o1 = b;
            if (rot) {
                float s = s_sin[p];
                float c = s_cos[p];
                o0 = fmaf(a, c, -(b * s));
                o1 = fmaf(b, c, a * s);
            }
            hw_b[d0] = f32_to_bf16_u16(o0);
            hw_b[d1] = f32_to_bf16_u16(o1);
        }
        __asm__ __volatile__("s_waitcnt lgkmcnt(0)" ::: "memory");

        v2u32 ov = *reinterpret_cast<const v2u32*>(hw_b + col4);
        __builtin_nontemporal_store(ov, reinterpret_cast<v2u32*>(out_ptr + col4));
    };

    {
        const uint16_t* __restrict__ k_in = K + src * k_stride0 + hw_id * 128;
        uint16_t* __restrict__ k_out = CP8_PACK
            ? (QOut + ((int64_t)hw_id * M + row) * 768 + 512)
            : (KOut + row * 1024 + hw_id * 128);
        process_head(k_in, k_out, s_kw);
    }

    const uint16_t* __restrict__ q_src_base = Q + src * q_stride0;
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        int qh = iter * 8 + hw_id;
        uint16_t* __restrict__ q_out = CP8_PACK
            ? (QOut + ((int64_t)(qh >> 2) * M + row) * 768 + (qh & 3) * 128)
            : (QOut + row * 4096 + qh * 128);
        process_head(q_src_base + qh * 128, q_out, s_qw);
    }
}

void qkv_permute_norm_rope(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor q_norm_weight,
    torch::Tensor k_norm_weight,
    torch::Tensor inv_perm,
    torch::Tensor rope,
    torch::Tensor q_out,
    torch::Tensor k_out,
    torch::Tensor v_out,
    int64_t mod_c0,
    int64_t mod_c1,
    double eps
) {
    check_device(q, {k, v, q_norm_weight, k_norm_weight, inv_perm, rope, q_out, k_out, v_out});
    int64_t m = q.size(0);
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kBFloat16 && q.dim() == 3 && q.size(1) == 32 && q.size(2) == 128,
                "q must be CUDA BF16 [M, 32, 128]");
    TORCH_CHECK(k.is_cuda() && k.scalar_type() == at::kBFloat16 && k.dim() == 3 && k.size(0) == m && k.size(1) == 8 && k.size(2) == 128,
                "k must be CUDA BF16 [M, 8, 128]");
    TORCH_CHECK(v.is_cuda() && v.scalar_type() == at::kBFloat16 && v.dim() == 3 && v.size(0) == m && v.size(1) == 8 && v.size(2) == 128,
                "v must be CUDA BF16 [M, 8, 128]");
    TORCH_CHECK(q.stride(1) == 128 && q.stride(2) == 1 && k.stride(1) == 128 && k.stride(2) == 1 && v.stride(1) == 128 && v.stride(2) == 1,
                "q/k/v inner strides must be (128, 1)");
    TORCH_CHECK(q_norm_weight.is_cuda() && q_norm_weight.scalar_type() == at::kFloat && q_norm_weight.is_contiguous() && q_norm_weight.size(-1) == 128,
                "q_norm_weight invalid");
    TORCH_CHECK(k_norm_weight.is_cuda() && k_norm_weight.scalar_type() == at::kFloat && k_norm_weight.is_contiguous() && k_norm_weight.size(-1) == 128,
                "k_norm_weight invalid");
    TORCH_CHECK(inv_perm.is_cuda() && inv_perm.is_contiguous() && inv_perm.dim() == 1 && inv_perm.size(0) == m,
                "inv_perm mismatch");
    TORCH_CHECK(mod_c0 >= 0 && mod_c1 >= mod_c0 &&
                q_norm_weight.numel() >= 128 * (1 + (m > mod_c0) + (m > mod_c1)) &&
                k_norm_weight.numel() >= 128 * (1 + (m > mod_c0) + (m > mod_c1)), "invalid modality weight table");
    bool inv_i64 = inv_perm.scalar_type() == at::kLong;
    TORCH_CHECK(inv_i64 || inv_perm.scalar_type() == at::kInt, "inv_perm must be int32 or int64");
    TORCH_CHECK(rope.is_cuda() && rope.scalar_type() == at::kFloat && rope.dim() == 2 && rope.size(0) == m && rope.stride(1) == 1 && rope.size(1) > 0 && rope.size(1) <= 128 && (rope.size(1) & 1) == 0,
                "rope mismatch");
    TORCH_CHECK(q_out.is_cuda() && q_out.scalar_type() == at::kBFloat16 && q_out.is_contiguous() && q_out.numel() == m * 4096, "q_out mismatch");
    TORCH_CHECK(k_out.is_cuda() && k_out.scalar_type() == at::kBFloat16 && k_out.is_contiguous() && k_out.numel() == m * 1024, "k_out mismatch");
    TORCH_CHECK(v_out.is_cuda() && v_out.scalar_type() == at::kBFloat16 && v_out.is_contiguous() && v_out.numel() == m * 1024, "v_out mismatch");
    if (m == 0) return;

    const uint16_t* qp = reinterpret_cast<const uint16_t*>(q.data_ptr());
    const uint16_t* kp = reinterpret_cast<const uint16_t*>(k.data_ptr());
    const uint16_t* vp = reinterpret_cast<const uint16_t*>(v.data_ptr());
    uint16_t* qop = reinterpret_cast<uint16_t*>(q_out.data_ptr());
    uint16_t* kop = reinterpret_cast<uint16_t*>(k_out.data_ptr());
    uint16_t* vop = reinterpret_cast<uint16_t*>(v_out.data_ptr());
    int64_t qs = q.stride(0), ks = k.stride(0), vs = v.stride(0);
    TORCH_CHECK((((uintptr_t)qp) & 7) == 0 && (qs & 3) == 0 && (((uintptr_t)kp) & 7) == 0 && (ks & 3) == 0 && (((uintptr_t)vp) & 7) == 0 && (vs & 3) == 0,
                "q/k/v must be 8-byte aligned");
    bool v_vec4 = ((((uintptr_t)vp) & 15) == 0) && ((vs & 7) == 0) && ((((uintptr_t)vop) & 15) == 0);

    c10::OptionalDeviceGuard guard(q.device());
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    dim3 grid((unsigned)m);
    const float* qwp = q_norm_weight.data_ptr<float>();
    const float* kwp = k_norm_weight.data_ptr<float>();
    const void* ip = inv_perm.data_ptr();
    const float* rp = rope.data_ptr<float>();
    int64_t rs = rope.stride(0);
    int half_rot = (int)(rope.size(1) >> 1);
    float feps = (float)eps;

    if (inv_i64) {
        if (v_vec4) {
            qkv_permute_norm_rope_kernel<true, true, false><<<grid, dim3(256), 0, stream>>>(
                qp, kp, vp, qwp, kwp, ip, rp, qop, kop, vop, m, qs, ks, vs, rs, mod_c0, mod_c1, half_rot, feps);
        } else {
            qkv_permute_norm_rope_kernel<true, false, false><<<grid, dim3(256), 0, stream>>>(
                qp, kp, vp, qwp, kwp, ip, rp, qop, kop, vop, m, qs, ks, vs, rs, mod_c0, mod_c1, half_rot, feps);
        }
    } else {
        if (v_vec4) {
            qkv_permute_norm_rope_kernel<false, true, false><<<grid, dim3(256), 0, stream>>>(
                qp, kp, vp, qwp, kwp, ip, rp, qop, kop, vop, m, qs, ks, vs, rs, mod_c0, mod_c1, half_rot, feps);
        } else {
            qkv_permute_norm_rope_kernel<false, false, false><<<grid, dim3(256), 0, stream>>>(
                qp, kp, vp, qwp, kwp, ip, rp, qop, kop, vop, m, qs, ks, vs, rs, mod_c0, mod_c1, half_rot, feps);
        }
    }
}

void qkv_permute_norm_rope_cp8_pack(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor q_norm_weight,
    torch::Tensor k_norm_weight,
    torch::Tensor inv_perm,
    torch::Tensor rope,
    torch::Tensor output,
    int64_t mod_c0,
    int64_t mod_c1,
    double eps
) {
    check_device(q, {k, v, q_norm_weight, k_norm_weight, inv_perm, rope, output});
    int64_t m = q.size(0);
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kBFloat16 && q.dim() == 3 && q.size(1) == 32 && q.size(2) == 128,
                "q must be CUDA BF16 [M, 32, 128]");
    TORCH_CHECK(k.is_cuda() && k.scalar_type() == at::kBFloat16 && k.dim() == 3 && k.size(0) == m && k.size(1) == 8 && k.size(2) == 128,
                "k must be CUDA BF16 [M, 8, 128]");
    TORCH_CHECK(v.is_cuda() && v.scalar_type() == at::kBFloat16 && v.dim() == 3 && v.size(0) == m && v.size(1) == 8 && v.size(2) == 128,
                "v must be CUDA BF16 [M, 8, 128]");
    TORCH_CHECK(q.stride(1) == 128 && q.stride(2) == 1 && k.stride(1) == 128 && k.stride(2) == 1 && v.stride(1) == 128 && v.stride(2) == 1,
                "q/k/v inner strides must be (128, 1)");
    TORCH_CHECK(q_norm_weight.is_cuda() && q_norm_weight.scalar_type() == at::kFloat && q_norm_weight.is_contiguous() && q_norm_weight.size(-1) == 128,
                "q_norm_weight invalid");
    TORCH_CHECK(k_norm_weight.is_cuda() && k_norm_weight.scalar_type() == at::kFloat && k_norm_weight.is_contiguous() && k_norm_weight.size(-1) == 128,
                "k_norm_weight invalid");
    TORCH_CHECK(inv_perm.is_cuda() && inv_perm.is_contiguous() && inv_perm.dim() == 1 && inv_perm.size(0) == m,
                "inv_perm mismatch");
    TORCH_CHECK(mod_c0 >= 0 && mod_c1 >= mod_c0 &&
                q_norm_weight.numel() >= 128 * (1 + (m > mod_c0) + (m > mod_c1)) &&
                k_norm_weight.numel() >= 128 * (1 + (m > mod_c0) + (m > mod_c1)), "invalid modality weight table");
    bool inv_i64 = inv_perm.scalar_type() == at::kLong;
    TORCH_CHECK(inv_i64 || inv_perm.scalar_type() == at::kInt, "inv_perm must be int32 or int64");
    TORCH_CHECK(rope.is_cuda() && rope.scalar_type() == at::kFloat && rope.dim() == 2 && rope.size(0) == m && rope.stride(1) == 1 && rope.size(1) > 0 && rope.size(1) <= 128 && (rope.size(1) & 1) == 0,
                "rope mismatch");
    TORCH_CHECK(output.is_cuda() && output.scalar_type() == at::kBFloat16 && output.is_contiguous() && output.numel() == 8 * m * 768,
                "output mismatch");
    if (m == 0) return;

    const uint16_t* qp = reinterpret_cast<const uint16_t*>(q.data_ptr());
    const uint16_t* kp = reinterpret_cast<const uint16_t*>(k.data_ptr());
    const uint16_t* vp = reinterpret_cast<const uint16_t*>(v.data_ptr());
    uint16_t* op = reinterpret_cast<uint16_t*>(output.data_ptr());
    int64_t qs = q.stride(0), ks = k.stride(0), vs = v.stride(0);
    TORCH_CHECK((((uintptr_t)qp) & 7) == 0 && (qs & 3) == 0 && (((uintptr_t)kp) & 7) == 0 && (ks & 3) == 0 && (((uintptr_t)vp) & 7) == 0 && (vs & 3) == 0 && (((uintptr_t)op) & 7) == 0,
                "q/k/v/output must be 8-byte aligned");

    c10::OptionalDeviceGuard guard(q.device());
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    dim3 grid((unsigned)m);
    const float* qwp = q_norm_weight.data_ptr<float>();
    const float* kwp = k_norm_weight.data_ptr<float>();
    const void* ip = inv_perm.data_ptr();
    const float* rp = rope.data_ptr<float>();
    int64_t rs = rope.stride(0);
    int half_rot = (int)(rope.size(1) >> 1);
    float feps = (float)eps;

    if (inv_i64) {
        qkv_permute_norm_rope_kernel<true, false, true><<<grid, dim3(256), 0, stream>>>(
            qp, kp, vp, qwp, kwp, ip, rp, op, nullptr, nullptr, m, qs, ks, vs, rs, mod_c0, mod_c1, half_rot, feps);
    } else {
        qkv_permute_norm_rope_kernel<false, false, true><<<grid, dim3(256), 0, stream>>>(
            qp, kp, vp, qwp, kwp, ip, rp, op, nullptr, nullptr, m, qs, ks, vs, rs, mod_c0, mod_c1, half_rot, feps);
    }
}

template <bool INV_I64>
__global__ void __launch_bounds__(256)
kv_permute_norm_rope_cp8_pack_kernel(
    const uint16_t* __restrict__ K,
    const uint16_t* __restrict__ V,
    const float* __restrict__ KWeight,
    const void* __restrict__ InvPerm,
    const float* __restrict__ Rope,
    uint16_t* __restrict__ Output,
    int64_t M,
    int64_t k_stride0,
    int64_t v_stride0,
    int64_t rope_stride0,
    int64_t mod_c0,
    int64_t mod_c1,
    int half_rot,
    float eps
) {
    const int64_t row = (int64_t)blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int hw_id = tid >> 5;
    const int l32 = tid & 31;

    __shared__ int64_t s_src;
    __shared__ int s_mod;
    __shared__ float s_sin[64];
    __shared__ float s_cos[64];
    __shared__ float s_kw[128];
    __shared__ float smem_h[8 * 128];
    __shared__ uint16_t smem_b[8 * 128];

    if (tid == 0) {
        int64_t src;
        if constexpr (INV_I64) {
            src = reinterpret_cast<const int64_t*>(InvPerm)[row];
        } else {
            src = (int64_t)reinterpret_cast<const int32_t*>(InvPerm)[row];
        }
        s_src = src;
        s_mod = (int)(src >= mod_c0) + (int)(src >= mod_c1);
    }
    if (tid < half_rot) {
        const float* __restrict__ rp = Rope + row * rope_stride0;
        s_sin[tid] = rp[tid];
        s_cos[tid] = rp[tid + half_rot];
    }
    __syncthreads();

    const int64_t src = s_src;
    const int mod = s_mod;
    if (tid < 128) {
        s_kw[tid] = KWeight[(int64_t)mod * 128 + tid] + 1.0f;
    }

    const uint16_t* __restrict__ v_src = V + src * v_stride0;
    v2u32 vv = __builtin_nontemporal_load(reinterpret_cast<const v2u32*>(v_src + hw_id * 128 + l32 * 4));
    uint16_t* __restrict__ v_dst = Output + ((int64_t)hw_id * M + row) * 256 + 128 + l32 * 4;
    __builtin_nontemporal_store(vv, reinterpret_cast<v2u32*>(v_dst));
    __syncthreads();

    float* __restrict__ hw_f = smem_h + hw_id * 128;
    uint16_t* __restrict__ hw_b = smem_b + hw_id * 128;

    const uint16_t* __restrict__ k_in = K + src * k_stride0 + hw_id * 128;
    uint16_t* __restrict__ k_out = Output + ((int64_t)hw_id * M + row) * 256;

    v2u32 xv = __builtin_nontemporal_load(reinterpret_cast<const v2u32*>(k_in + l32 * 4));
    float x0 = bf16_low_to_f32(xv[0]);
    float x1 = bf16_high_to_f32(xv[0]);
    float x2 = bf16_low_to_f32(xv[1]);
    float x3 = bf16_high_to_f32(xv[1]);
    float a0 = x0 * x0, a1 = x1 * x1, a2 = x2 * x2, a3 = x3 * x3;
    float sq = ((a0 + a1) + a2) + a3;
    #pragma unroll
    for (int off = 1; off <= 16; off <<= 1) {
        sq += __shfl_xor(sq, off);
    }
    float mean = sq * (1.0f / 128.0f);
    float rstd = (float)rsqrt((double)(mean + eps));

    int col4 = l32 * 4;
    hw_f[col4 + 0] = (x0 * rstd) * s_kw[col4 + 0];
    hw_f[col4 + 1] = (x1 * rstd) * s_kw[col4 + 1];
    hw_f[col4 + 2] = (x2 * rstd) * s_kw[col4 + 2];
    hw_f[col4 + 3] = (x3 * rstd) * s_kw[col4 + 3];
    __asm__ __volatile__("s_waitcnt lgkmcnt(0)" ::: "memory");

    #pragma unroll
    for (int p_off = 0; p_off < 64; p_off += 32) {
        int p = l32 + p_off;
        bool rot = (p < half_rot);
        int d0 = rot ? p : (2 * p);
        int d1 = rot ? (p + half_rot) : (2 * p + 1);
        float a = hw_f[d0];
        float b = hw_f[d1];
        float o0 = a, o1 = b;
        if (rot) {
            float s = s_sin[p];
            float c = s_cos[p];
            o0 = fmaf(a, c, -(b * s));
            o1 = fmaf(b, c, a * s);
        }
        hw_b[d0] = f32_to_bf16_u16(o0);
        hw_b[d1] = f32_to_bf16_u16(o1);
    }
    __asm__ __volatile__("s_waitcnt lgkmcnt(0)" ::: "memory");

    v2u32 ov = *reinterpret_cast<const v2u32*>(hw_b + col4);
    __builtin_nontemporal_store(ov, reinterpret_cast<v2u32*>(k_out + col4));
}

template <bool INV_I64>
__global__ void __launch_bounds__(256)
q_permute_norm_rope_cp8_pack_kernel(
    const uint16_t* __restrict__ Q,
    const float* __restrict__ QWeight,
    const void* __restrict__ InvPerm,
    const float* __restrict__ Rope,
    uint16_t* __restrict__ Output,
    int64_t M,
    int64_t q_stride0,
    int64_t rope_stride0,
    int64_t mod_c0,
    int64_t mod_c1,
    int half_rot,
    float eps
) {
    const int64_t row = (int64_t)blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int hw_id = tid >> 5;
    const int l32 = tid & 31;

    __shared__ int64_t s_src;
    __shared__ int s_mod;
    __shared__ float s_sin[64];
    __shared__ float s_cos[64];
    __shared__ float s_qw[128];
    __shared__ float smem_h[8 * 128];
    __shared__ uint16_t smem_b[8 * 128];

    if (tid == 0) {
        int64_t src;
        if constexpr (INV_I64) {
            src = reinterpret_cast<const int64_t*>(InvPerm)[row];
        } else {
            src = (int64_t)reinterpret_cast<const int32_t*>(InvPerm)[row];
        }
        s_src = src;
        s_mod = (int)(src >= mod_c0) + (int)(src >= mod_c1);
    }
    if (tid < half_rot) {
        const float* __restrict__ rp = Rope + row * rope_stride0;
        s_sin[tid] = rp[tid];
        s_cos[tid] = rp[tid + half_rot];
    }
    __syncthreads();

    const int64_t src = s_src;
    const int mod = s_mod;
    if (tid < 128) {
        s_qw[tid] = QWeight[(int64_t)mod * 128 + tid] + 1.0f;
    }
    __syncthreads();

    float* __restrict__ hw_f = smem_h + hw_id * 128;
    uint16_t* __restrict__ hw_b = smem_b + hw_id * 128;

    auto process_head = [&](const uint16_t* __restrict__ in_ptr, uint16_t* __restrict__ out_ptr) {
        v2u32 xv = __builtin_nontemporal_load(reinterpret_cast<const v2u32*>(in_ptr + l32 * 4));
        float x0 = bf16_low_to_f32(xv[0]);
        float x1 = bf16_high_to_f32(xv[0]);
        float x2 = bf16_low_to_f32(xv[1]);
        float x3 = bf16_high_to_f32(xv[1]);
        float a0 = x0 * x0, a1 = x1 * x1, a2 = x2 * x2, a3 = x3 * x3;
        float sq = ((a0 + a1) + a2) + a3;
        #pragma unroll
        for (int off = 1; off <= 16; off <<= 1) {
            sq += __shfl_xor(sq, off);
        }
        float mean = sq * (1.0f / 128.0f);
        float rstd = (float)rsqrt((double)(mean + eps));

        int col4 = l32 * 4;
        hw_f[col4 + 0] = (x0 * rstd) * s_qw[col4 + 0];
        hw_f[col4 + 1] = (x1 * rstd) * s_qw[col4 + 1];
        hw_f[col4 + 2] = (x2 * rstd) * s_qw[col4 + 2];
        hw_f[col4 + 3] = (x3 * rstd) * s_qw[col4 + 3];
        __asm__ __volatile__("s_waitcnt lgkmcnt(0)" ::: "memory");

        #pragma unroll
        for (int p_off = 0; p_off < 64; p_off += 32) {
            int p = l32 + p_off;
            bool rot = (p < half_rot);
            int d0 = rot ? p : (2 * p);
            int d1 = rot ? (p + half_rot) : (2 * p + 1);
            float a = hw_f[d0];
            float b = hw_f[d1];
            float o0 = a, o1 = b;
            if (rot) {
                float s = s_sin[p];
                float c = s_cos[p];
                o0 = fmaf(a, c, -(b * s));
                o1 = fmaf(b, c, a * s);
            }
            hw_b[d0] = f32_to_bf16_u16(o0);
            hw_b[d1] = f32_to_bf16_u16(o1);
        }
        __asm__ __volatile__("s_waitcnt lgkmcnt(0)" ::: "memory");

        v2u32 ov = *reinterpret_cast<const v2u32*>(hw_b + col4);
        __builtin_nontemporal_store(ov, reinterpret_cast<v2u32*>(out_ptr + col4));
    };

    const uint16_t* __restrict__ q_src_base = Q + src * q_stride0;
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        int qh = iter * 8 + hw_id;
        uint16_t* __restrict__ q_out = Output + ((int64_t)(qh >> 2) * M + row) * 512 + (qh & 3) * 128;
        process_head(q_src_base + qh * 128, q_out);
    }
}

void kv_permute_norm_rope_cp8_pack(
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor k_norm_weight,
    torch::Tensor inv_perm,
    torch::Tensor rope,
    torch::Tensor output,
    int64_t mod_c0,
    int64_t mod_c1,
    double eps
) {
    check_device(k, {v, k_norm_weight, inv_perm, rope, output});
    int64_t m = k.size(0);
    TORCH_CHECK(k.is_cuda() && k.scalar_type() == at::kBFloat16 && k.dim() == 3 && k.size(1) == 8 && k.size(2) == 128,
                "k must be CUDA BF16 [M, 8, 128]");
    TORCH_CHECK(v.is_cuda() && v.scalar_type() == at::kBFloat16 && v.dim() == 3 && v.size(0) == m && v.size(1) == 8 && v.size(2) == 128,
                "v must be CUDA BF16 [M, 8, 128]");
    TORCH_CHECK(k.stride(1) == 128 && k.stride(2) == 1 && v.stride(1) == 128 && v.stride(2) == 1,
                "k/v inner strides must be (128, 1)");
    TORCH_CHECK(k_norm_weight.is_cuda() && k_norm_weight.scalar_type() == at::kFloat && k_norm_weight.is_contiguous() && k_norm_weight.size(-1) == 128,
                "k_norm_weight invalid");
    TORCH_CHECK(inv_perm.is_cuda() && inv_perm.is_contiguous() && inv_perm.dim() == 1 && inv_perm.size(0) == m,
                "inv_perm mismatch");
    TORCH_CHECK(mod_c0 >= 0 && mod_c1 >= mod_c0 &&
                k_norm_weight.numel() >= 128 * (1 + (m > mod_c0) + (m > mod_c1)), "invalid modality weight table");
    bool inv_i64 = inv_perm.scalar_type() == at::kLong;
    TORCH_CHECK(inv_i64 || inv_perm.scalar_type() == at::kInt, "inv_perm must be int32 or int64");
    TORCH_CHECK(rope.is_cuda() && rope.scalar_type() == at::kFloat && rope.dim() == 2 && rope.size(0) == m && rope.stride(1) == 1 && rope.size(1) > 0 && rope.size(1) <= 128 && (rope.size(1) & 1) == 0,
                "rope mismatch");
    TORCH_CHECK(output.is_cuda() && output.scalar_type() == at::kBFloat16 && output.is_contiguous() && output.numel() == 8 * m * 256,
                "output mismatch");
    if (m == 0) return;

    const uint16_t* kp = reinterpret_cast<const uint16_t*>(k.data_ptr());
    const uint16_t* vp = reinterpret_cast<const uint16_t*>(v.data_ptr());
    uint16_t* op = reinterpret_cast<uint16_t*>(output.data_ptr());
    int64_t ks = k.stride(0), vs = v.stride(0);
    TORCH_CHECK((((uintptr_t)kp) & 7) == 0 && (ks & 3) == 0 && (((uintptr_t)vp) & 7) == 0 && (vs & 3) == 0 && (((uintptr_t)op) & 7) == 0,
                "k/v/output must be 8-byte aligned");

    c10::OptionalDeviceGuard guard(k.device());
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    dim3 grid((unsigned)m);
    const float* kwp = k_norm_weight.data_ptr<float>();
    const void* ip = inv_perm.data_ptr();
    const float* rp = rope.data_ptr<float>();
    int64_t rs = rope.stride(0);
    int half_rot = (int)(rope.size(1) >> 1);
    float feps = (float)eps;

    if (inv_i64) {
        kv_permute_norm_rope_cp8_pack_kernel<true><<<grid, dim3(256), 0, stream>>>(
            kp, vp, kwp, ip, rp, op, m, ks, vs, rs, mod_c0, mod_c1, half_rot, feps);
    } else {
        kv_permute_norm_rope_cp8_pack_kernel<false><<<grid, dim3(256), 0, stream>>>(
            kp, vp, kwp, ip, rp, op, m, ks, vs, rs, mod_c0, mod_c1, half_rot, feps);
    }
}

void q_permute_norm_rope_cp8_pack(
    torch::Tensor q,
    torch::Tensor q_norm_weight,
    torch::Tensor inv_perm,
    torch::Tensor rope,
    torch::Tensor output,
    int64_t mod_c0,
    int64_t mod_c1,
    double eps
) {
    check_device(q, {q_norm_weight, inv_perm, rope, output});
    int64_t m = q.size(0);
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kBFloat16 && q.dim() == 3 && q.size(1) == 32 && q.size(2) == 128,
                "q must be CUDA BF16 [M, 32, 128]");
    TORCH_CHECK(q.stride(1) == 128 && q.stride(2) == 1,
                "q inner strides must be (128, 1)");
    TORCH_CHECK(q_norm_weight.is_cuda() && q_norm_weight.scalar_type() == at::kFloat && q_norm_weight.is_contiguous() && q_norm_weight.size(-1) == 128,
                "q_norm_weight invalid");
    TORCH_CHECK(inv_perm.is_cuda() && inv_perm.is_contiguous() && inv_perm.dim() == 1 && inv_perm.size(0) == m,
                "inv_perm mismatch");
    TORCH_CHECK(mod_c0 >= 0 && mod_c1 >= mod_c0 &&
                q_norm_weight.numel() >= 128 * (1 + (m > mod_c0) + (m > mod_c1)), "invalid modality weight table");
    bool inv_i64 = inv_perm.scalar_type() == at::kLong;
    TORCH_CHECK(inv_i64 || inv_perm.scalar_type() == at::kInt, "inv_perm must be int32 or int64");
    TORCH_CHECK(rope.is_cuda() && rope.scalar_type() == at::kFloat && rope.dim() == 2 && rope.size(0) == m && rope.stride(1) == 1 && rope.size(1) > 0 && rope.size(1) <= 128 && (rope.size(1) & 1) == 0,
                "rope mismatch");
    TORCH_CHECK(output.is_cuda() && output.scalar_type() == at::kBFloat16 && output.is_contiguous() && output.numel() == 8 * m * 512,
                "output mismatch");
    if (m == 0) return;

    const uint16_t* qp = reinterpret_cast<const uint16_t*>(q.data_ptr());
    uint16_t* op = reinterpret_cast<uint16_t*>(output.data_ptr());
    int64_t qs = q.stride(0);
    TORCH_CHECK((((uintptr_t)qp) & 7) == 0 && (qs & 3) == 0 && (((uintptr_t)op) & 7) == 0,
                "q/output must be 8-byte aligned");

    c10::OptionalDeviceGuard guard(q.device());
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    dim3 grid((unsigned)m);
    const float* qwp = q_norm_weight.data_ptr<float>();
    const void* ip = inv_perm.data_ptr();
    const float* rp = rope.data_ptr<float>();
    int64_t rs = rope.stride(0);
    int half_rot = (int)(rope.size(1) >> 1);
    float feps = (float)eps;

    if (inv_i64) {
        q_permute_norm_rope_cp8_pack_kernel<true><<<grid, dim3(256), 0, stream>>>(
            qp, qwp, ip, rp, op, m, qs, rs, mod_c0, mod_c1, half_rot, feps);
    } else {
        q_permute_norm_rope_cp8_pack_kernel<false><<<grid, dim3(256), 0, stream>>>(
            qp, qwp, ip, rp, op, m, qs, rs, mod_c0, mod_c1, half_rot, feps);
    }
}

// Fused Attn Permute + Sigmoid Gate + Dynamic INT8 Quant
template <bool PERM_I64, bool CP8>
__global__ void __launch_bounds__(256)
attn_permute_gate_quant_kernel(
    const uint16_t* __restrict__ VSrc,
    const uint16_t* __restrict__ TSrc,
    const void* __restrict__ Perm,
    const float* __restrict__ G,
    const float* __restrict__ Inverse,
    int8_t* __restrict__ QOut,
    float* __restrict__ ScaleOut,
    int64_t N,
    int64_t total_rows,
    int64_t video_rows
) {
    const int tid = threadIdx.x;
    const int wave_id = tid >> 6;
    const int lane = tid & 63;
    const int64_t row = (int64_t)blockIdx.x * 4 + wave_id;
    if (row >= N) return;

    int64_t src;
    if constexpr (PERM_I64) {
        src = reinterpret_cast<const int64_t*>(Perm)[row];
    } else {
        src = (int64_t)reinterpret_cast<const int32_t*>(Perm)[row];
    }

    float sig_mine = 0.0f;
    if (lane < 32) {
        float g_val = G[row * 32 + lane];
        sig_mine = __fdiv_rn(1.0f, 1.0f + expf(-g_val));
    }

    const uint16_t* __restrict__ x_row = nullptr;
    const uint16_t* __restrict__ cp_base = nullptr;
    int64_t r_buf = 0;
    int64_t buf_rows = 0;
    if constexpr (CP8) {
        bool in_video = (src < video_rows);
        cp_base = in_video ? VSrc : TSrc;
        r_buf = in_video ? src : (src - video_rows);
        buf_rows = in_video ? video_rows : (total_rows - video_rows);
    } else {
        x_row = VSrc + src * 4096;
    }

    uint32_t b_lo[16], b_hi[16];
    float local_max = 0.0f;

    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        int col = j * 256 + lane * 4;
        int head = j * 2 + (lane >> 5);
        float sig = __shfl(sig_mine, head);
        v2u32 xv = v2u32{0u, 0u};
        if constexpr (CP8) {
            if (cp_base != nullptr) {
                int source = j >> 1;
                int sub_h = ((j & 1) << 1) | (lane >> 5);
                int in_head = (lane & 31) * 4;
                const uint16_t* __restrict__ x_ptr = cp_base + ((int64_t)source * buf_rows + r_buf) * 512 + sub_h * 128 + in_head;
                xv = __builtin_nontemporal_load(reinterpret_cast<const v2u32*>(x_ptr));
            }
        } else {
            xv = __builtin_nontemporal_load(reinterpret_cast<const v2u32*>(x_row + col));
        }
        float g0 = bf16_low_to_f32(xv[0]) * sig;
        float g1 = bf16_high_to_f32(xv[0]) * sig;
        float g2 = bf16_low_to_f32(xv[1]) * sig;
        float g3 = bf16_high_to_f32(xv[1]) * sig;
        uint32_t p0 = pack_bf16_pair_u32(g0, g1);
        uint32_t p1 = pack_bf16_pair_u32(g2, g3);
        b_lo[j] = p0;
        b_hi[j] = p1;

        float4 iv = *reinterpret_cast<const float4*>(Inverse + col);
        float z0 = bf16_low_to_f32(p0) * iv.x;
        float z1 = bf16_high_to_f32(p0) * iv.y;
        float z2 = bf16_low_to_f32(p1) * iv.z;
        float z3 = bf16_high_to_f32(p1) * iv.w;
        float m0 = fmaxf((z0 == z0) ? fabsf(z0) : 0.0f, (z1 == z1) ? fabsf(z1) : 0.0f);
        float m1 = fmaxf((z2 == z2) ? fabsf(z2) : 0.0f, (z3 == z3) ? fabsf(z3) : 0.0f);
        local_max = fmaxf(local_max, fmaxf(m0, m1));
    }

    #pragma unroll
    for (int offset = 32; offset >= 1; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor(local_max, offset));
    }
    double denom = (local_max > 0.0f) ? (double)local_max : 1.0;
    float factor = (local_max > 0.0f) ? (float)(127.0 / denom) : 0.0f;
    if (lane == 0) {
        ScaleOut[row] = (float)((double)local_max / 127.0);
    }

    int8_t* __restrict__ q_row = QOut + row * 4096;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        int col = j * 256 + lane * 4;
        float4 iv = *reinterpret_cast<const float4*>(Inverse + col);
        uint32_t p0 = b_lo[j];
        uint32_t p1 = b_hi[j];
        float z0 = bf16_low_to_f32(p0) * iv.x;
        float z1 = bf16_high_to_f32(p0) * iv.y;
        float z2 = bf16_low_to_f32(p1) * iv.z;
        float z3 = bf16_high_to_f32(p1) * iv.w;
        uint32_t q4 = pack4_i8_nan(z0, z1, z2, z3, factor);
        __builtin_nontemporal_store(q4, reinterpret_cast<uint32_t*>(q_row + col));
    }
}

void attn_permute_gate_quant(
    torch::Tensor x,
    torch::Tensor perm,
    torch::Tensor g,
    torch::Tensor inverse,
    torch::Tensor q_out,
    torch::Tensor scale_out
) {
    check_device(x, {perm, g, inverse, q_out, scale_out});
    int64_t n = perm.size(0);
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 3 && x.size(1) == 32 && x.size(2) == 128 && x.is_contiguous(),
                "x must be contiguous GPU BF16 [*, 32, 128]");
    TORCH_CHECK(perm.is_cuda() && perm.dim() == 1 && perm.is_contiguous(), "perm mismatch");
    bool perm_i64 = perm.scalar_type() == at::kLong;
    TORCH_CHECK(perm_i64 || perm.scalar_type() == at::kInt, "perm must be int32 or int64");
    TORCH_CHECK(g.is_cuda() && g.scalar_type() == at::kFloat && g.dim() == 3 && g.size(0) == n && g.size(1) == 32 && g.size(2) == 1 && g.is_contiguous(),
                "g mismatch");
    TORCH_CHECK(inverse.is_cuda() && inverse.scalar_type() == at::kFloat && inverse.numel() == 4096 && inverse.is_contiguous(), "inverse mismatch");
    TORCH_CHECK(q_out.is_cuda() && q_out.scalar_type() == at::kChar && q_out.dim() == 2 && q_out.size(0) == n && q_out.size(1) == 4096 && q_out.is_contiguous(),
                "q_out mismatch");
    TORCH_CHECK(scale_out.is_cuda() && scale_out.scalar_type() == at::kFloat && scale_out.numel() == n && scale_out.is_contiguous(),
                "scale_out mismatch");
    if (n == 0) return;

    c10::OptionalDeviceGuard guard(x.device());
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    dim3 grid((unsigned)((n + 3) / 4));
    const uint16_t* xp = reinterpret_cast<const uint16_t*>(x.data_ptr());
    const void* pp = perm.data_ptr();
    const float* gp = g.data_ptr<float>();
    const float* ip = inverse.data_ptr<float>();
    int8_t* qp = q_out.data_ptr<int8_t>();
    float* sp = scale_out.data_ptr<float>();
    if (perm_i64) {
        attn_permute_gate_quant_kernel<true, false><<<grid, dim3(256), 0, stream>>>(
            xp, nullptr, pp, gp, ip, qp, sp, n, 0, 0);
    } else {
        attn_permute_gate_quant_kernel<false, false><<<grid, dim3(256), 0, stream>>>(
            xp, nullptr, pp, gp, ip, qp, sp, n, 0, 0);
    }
}

void attn_permute_gate_quant_cp8(
    torch::Tensor v_src,
    torch::Tensor t_src,
    torch::Tensor perm,
    torch::Tensor g,
    torch::Tensor inverse,
    torch::Tensor q_out,
    torch::Tensor scale_out,
    int64_t total_rows,
    int64_t video_rows
) {
    check_device(v_src, {t_src, perm, g, inverse, q_out, scale_out});
    int64_t n = perm.size(0);
    int64_t tail_rows = total_rows - video_rows;
    TORCH_CHECK(total_rows >= 0 && video_rows >= 0 && video_rows <= total_rows, "invalid row counts");
    if (video_rows > 0) {
        TORCH_CHECK(v_src.is_cuda() && v_src.scalar_type() == at::kBFloat16 && v_src.is_contiguous()
                    && v_src.numel() >= 8 * video_rows * 512, "v_src mismatch");
    }
    if (tail_rows > 0 && t_src.numel() > 0) {
        TORCH_CHECK(t_src.is_cuda() && t_src.scalar_type() == at::kBFloat16 && t_src.is_contiguous()
                    && t_src.numel() >= 8 * tail_rows * 512, "t_src mismatch");
    }
    TORCH_CHECK(perm.is_cuda() && perm.dim() == 1 && perm.is_contiguous(), "perm mismatch");
    bool perm_i64 = perm.scalar_type() == at::kLong;
    TORCH_CHECK(perm_i64 || perm.scalar_type() == at::kInt, "perm must be int32 or int64");
    TORCH_CHECK(g.is_cuda() && g.scalar_type() == at::kFloat && g.dim() == 3 && g.size(0) == n && g.size(1) == 32 && g.size(2) == 1 && g.is_contiguous(),
                "g mismatch");
    TORCH_CHECK(inverse.is_cuda() && inverse.scalar_type() == at::kFloat && inverse.numel() == 4096 && inverse.is_contiguous(), "inverse mismatch");
    TORCH_CHECK(q_out.is_cuda() && q_out.scalar_type() == at::kChar && q_out.dim() == 2 && q_out.size(0) == n && q_out.size(1) == 4096 && q_out.is_contiguous(),
                "q_out mismatch");
    TORCH_CHECK(scale_out.is_cuda() && scale_out.scalar_type() == at::kFloat && scale_out.numel() == n && scale_out.is_contiguous(),
                "scale_out mismatch");
    if (n == 0) return;

    c10::OptionalDeviceGuard guard(perm.device());
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    dim3 grid((unsigned)((n + 3) / 4));
    const uint16_t* vp = video_rows > 0 ? reinterpret_cast<const uint16_t*>(v_src.data_ptr()) : nullptr;
    const uint16_t* tp = (tail_rows > 0 && t_src.numel() > 0) ? reinterpret_cast<const uint16_t*>(t_src.data_ptr()) : nullptr;
    const void* pp = perm.data_ptr();
    const float* gp = g.data_ptr<float>();
    const float* ip = inverse.data_ptr<float>();
    int8_t* qp = q_out.data_ptr<int8_t>();
    float* sp = scale_out.data_ptr<float>();
    if (perm_i64) {
        attn_permute_gate_quant_kernel<true, true><<<grid, dim3(256), 0, stream>>>(
            vp, tp, pp, gp, ip, qp, sp, n, total_rows, video_rows);
    } else {
        attn_permute_gate_quant_kernel<false, true><<<grid, dim3(256), 0, stream>>>(
            vp, tp, pp, gp, ip, qp, sp, n, total_rows, video_rows);
    }
}

// CP8 QKV Pack
template <bool USE_VEC4>
__global__ void __launch_bounds__(192)
cp_qkv_pack_kernel(
    const uint16_t* __restrict__ Q,
    const uint16_t* __restrict__ K,
    const uint16_t* __restrict__ V,
    uint16_t* __restrict__ Output,
    int64_t N,
    int64_t qs,
    int64_t ks,
    int64_t vs
) {
    const int tid = threadIdx.x;
    const int local_tok = tid / 96;
    const int elem = tid % 96;
    const int64_t row = (int64_t)blockIdx.x * 2 + local_tok;
    if (row >= N) return;
    const int64_t cp = (int64_t)blockIdx.y;

    const uint16_t* __restrict__ src;
    if (elem < 64) {
        src = Q + row * qs + cp * 512 + elem * 8;
    } else if (elem < 80) {
        src = K + row * ks + cp * 128 + (elem - 64) * 8;
    } else {
        src = V + row * vs + cp * 128 + (elem - 80) * 8;
    }
    uint16_t* __restrict__ dst = Output + (cp * N + row) * 768 + elem * 8;

    if constexpr (USE_VEC4) {
        v4u32 val = __builtin_nontemporal_load(reinterpret_cast<const v4u32*>(src));
        __builtin_nontemporal_store(val, reinterpret_cast<v4u32*>(dst));
    } else {
        const v2u32* __restrict__ s2 = reinterpret_cast<const v2u32*>(src);
        v2u32* __restrict__ d2 = reinterpret_cast<v2u32*>(dst);
        d2[0] = s2[0];
        d2[1] = s2[1];
    }
}

void cp8_qkv_pack(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor output
) {
    check_device(q, {k, v, output});
    int64_t n = q.size(0);
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kBFloat16 && q.dim() == 3 && q.size(1) == 32 && q.size(2) == 128, "q mismatch");
    TORCH_CHECK(k.is_cuda() && k.scalar_type() == at::kBFloat16 && k.dim() == 3 && k.size(0) == n && k.size(1) == 8 && k.size(2) == 128, "k mismatch");
    TORCH_CHECK(v.is_cuda() && v.scalar_type() == at::kBFloat16 && v.dim() == 3 && v.size(0) == n && v.size(1) == 8 && v.size(2) == 128, "v mismatch");
    TORCH_CHECK(q.stride(1) == 128 && q.stride(2) == 1 && k.stride(1) == 128 && k.stride(2) == 1 && v.stride(1) == 128 && v.stride(2) == 1, "inner strides mismatch");
    TORCH_CHECK(output.is_cuda() && output.scalar_type() == at::kBFloat16 && output.is_contiguous() && output.numel() == 8 * n * 768, "output mismatch");
    if (n == 0) return;

    const uint16_t* qp = reinterpret_cast<const uint16_t*>(q.data_ptr());
    const uint16_t* kp = reinterpret_cast<const uint16_t*>(k.data_ptr());
    const uint16_t* vp = reinterpret_cast<const uint16_t*>(v.data_ptr());
    uint16_t* op = reinterpret_cast<uint16_t*>(output.data_ptr());
    int64_t qs = q.stride(0), ks = k.stride(0), vs = v.stride(0);
    bool vec4 = ((((uintptr_t)qp) & 15) == 0 && (qs & 7) == 0
                 && (((uintptr_t)kp) & 15) == 0 && (ks & 7) == 0
                 && (((uintptr_t)vp) & 15) == 0 && (vs & 7) == 0
                 && (((uintptr_t)op) & 15) == 0);
    TORCH_CHECK(vec4 || ((((uintptr_t)qp) & 7) == 0 && (qs & 3) == 0 && (((uintptr_t)kp) & 7) == 0 && (ks & 3) == 0 && (((uintptr_t)vp) & 7) == 0 && (vs & 3) == 0),
                "alignment check failed");

    c10::OptionalDeviceGuard guard(q.device());
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    dim3 grid((unsigned)((n + 1) / 2), 8);
    if (vec4) {
        cp_qkv_pack_kernel<true><<<grid, dim3(192), 0, stream>>>(qp, kp, vp, op, n, qs, ks, vs);
    } else {
        cp_qkv_pack_kernel<false><<<grid, dim3(192), 0, stream>>>(qp, kp, vp, op, n, qs, ks, vs);
    }
}

// CP8 Attn Slice & Output Restore
__global__ void __launch_bounds__(512)
cp_attn_slice_restore_kernel(
    const v4u32* __restrict__ Src,
    v4u32* __restrict__ Dst,
    int64_t N
) {
    const int64_t row = (int64_t)blockIdx.x;
    if (row >= N) return;
    const int source = threadIdx.x >> 6;
    const int col8 = threadIdx.x & 63;
    v4u32 val = __builtin_nontemporal_load(Src + (source * N + row) * 64 + col8);
    __builtin_nontemporal_store(val, Dst + row * 512 + threadIdx.x);
}

__global__ void __launch_bounds__(512)
cp_attn_output_restore_kernel(
    const v4u32* __restrict__ VSrc,
    const v4u32* __restrict__ TSrc,
    v4u32* __restrict__ Dst,
    int64_t N,
    int64_t NV
) {
    const int64_t row = (int64_t)blockIdx.x;
    if (row >= N) return;
    const int source = threadIdx.x >> 6;
    const int col8 = threadIdx.x & 63;
    v4u32 val;
    if (row < NV) {
        val = __builtin_nontemporal_load(VSrc + (source * NV + row) * 64 + col8);
    } else {
        int64_t nt = N - NV;
        val = __builtin_nontemporal_load(TSrc + (source * nt + (row - NV)) * 64 + col8);
    }
    __builtin_nontemporal_store(val, Dst + row * 512 + threadIdx.x);
}

void cp8_attn_slice_restore(torch::Tensor src, torch::Tensor dst, int64_t count) {
    check_device(src, {dst});
    TORCH_CHECK(src.is_cuda() && src.scalar_type() == at::kBFloat16 && src.is_contiguous() && src.numel() >= 8 * count * 512, "src mismatch");
    TORCH_CHECK(dst.is_cuda() && dst.scalar_type() == at::kBFloat16 && dst.is_contiguous() && dst.numel() >= count * 4096, "dst mismatch");
    TORCH_CHECK(count >= 0 && count <= std::min(src.numel(), dst.numel()) / 4096, "invalid slice length");
    if (count == 0) return;
    c10::OptionalDeviceGuard guard(src.device());
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    cp_attn_slice_restore_kernel<<<dim3((unsigned)count), dim3(512), 0, stream>>>(
        reinterpret_cast<const v4u32*>(src.data_ptr()),
        reinterpret_cast<v4u32*>(dst.data_ptr()),
        count
    );
}

void cp8_attn_output_restore(torch::Tensor v_src, torch::Tensor t_src, torch::Tensor output, int64_t total_rows, int64_t video_rows) {
    check_device(v_src, {t_src, output});
    TORCH_CHECK(v_src.is_cuda() && v_src.scalar_type() == at::kBFloat16 && v_src.is_contiguous(), "v_src mismatch");
    TORCH_CHECK(t_src.is_cuda() && t_src.scalar_type() == at::kBFloat16 && t_src.is_contiguous(), "t_src mismatch");
    TORCH_CHECK(output.is_cuda() && output.scalar_type() == at::kBFloat16 && output.is_contiguous() && output.numel() >= total_rows * 4096, "output mismatch");
    TORCH_CHECK(video_rows >= 0 && total_rows >= video_rows && total_rows <= output.numel() / 4096 &&
                video_rows <= v_src.numel() / 4096 && total_rows - video_rows <= t_src.numel() / 4096,
                "source lengths must match CP8 row counts");
    if (total_rows == 0) return;
    c10::OptionalDeviceGuard guard(output.device());
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    cp_attn_output_restore_kernel<<<dim3((unsigned)total_rows), dim3(512), 0, stream>>>(
        reinterpret_cast<const v4u32*>(v_src.data_ptr()),
        reinterpret_cast<const v4u32*>(t_src.data_ptr()),
        reinterpret_cast<v4u32*>(output.data_ptr()),
        total_rows,
        video_rows
    );
}

// Residual KV Gather
template <bool IDX_I64, int ALIGN_BYTES>
__global__ void __launch_bounds__(256)
residual_kv_gather_kernel(
    const uint16_t* __restrict__ K,
    const uint16_t* __restrict__ V,
    const void* __restrict__ Idx,
    uint16_t* __restrict__ KO,
    uint16_t* __restrict__ VO,
    int64_t N,
    int64_t ROWS,
    int64_t ks,
    int64_t vs
) {
    const int tid = threadIdx.x;
    if constexpr (ALIGN_BYTES == 16) {
        const int sub = tid >> 4;
        const int col = (tid & 15) * 8;
        const int64_t row_idx = (int64_t)blockIdx.x * 16 + sub;
        if (row_idx >= N) return;
        int64_t r = IDX_I64 ? reinterpret_cast<const int64_t*>(Idx)[row_idx]
                            : (int64_t)reinterpret_cast<const int32_t*>(Idx)[row_idx];
        if (r < 0) r += ROWS;
        v4u32 kv = __builtin_nontemporal_load(reinterpret_cast<const v4u32*>(K + r * ks + col));
        v4u32 vv = __builtin_nontemporal_load(reinterpret_cast<const v4u32*>(V + r * vs + col));
        __builtin_nontemporal_store(kv, reinterpret_cast<v4u32*>(KO + row_idx * 128 + col));
        __builtin_nontemporal_store(vv, reinterpret_cast<v4u32*>(VO + row_idx * 128 + col));
    } else if constexpr (ALIGN_BYTES == 8) {
        const int sub = tid >> 5;
        const int col = (tid & 31) * 4;
        const int64_t row_idx = (int64_t)blockIdx.x * 8 + sub;
        if (row_idx >= N) return;
        int64_t r = IDX_I64 ? reinterpret_cast<const int64_t*>(Idx)[row_idx]
                            : (int64_t)reinterpret_cast<const int32_t*>(Idx)[row_idx];
        if (r < 0) r += ROWS;
        v2u32 kv = *reinterpret_cast<const v2u32*>(K + r * ks + col);
        v2u32 vv = *reinterpret_cast<const v2u32*>(V + r * vs + col);
        *reinterpret_cast<v2u32*>(KO + row_idx * 128 + col) = kv;
        *reinterpret_cast<v2u32*>(VO + row_idx * 128 + col) = vv;
    } else {
        const int sub = tid >> 7;
        const int col = tid & 127;
        const int64_t row_idx = (int64_t)blockIdx.x * 2 + sub;
        if (row_idx >= N) return;
        int64_t r = IDX_I64 ? reinterpret_cast<const int64_t*>(Idx)[row_idx]
                            : (int64_t)reinterpret_cast<const int32_t*>(Idx)[row_idx];
        if (r < 0) r += ROWS;
        KO[row_idx * 128 + col] = K[r * ks + col];
        VO[row_idx * 128 + col] = V[r * vs + col];
    }
}

void gather_kv_rows(
    torch::Tensor key,
    torch::Tensor value,
    torch::Tensor indices,
    torch::Tensor k_out,
    torch::Tensor v_out
) {
    check_device(key, {value, indices, k_out, v_out});
    int64_t n = indices.numel();
    TORCH_CHECK(key.is_cuda() && key.scalar_type() == at::kBFloat16 && key.dim() == 3 && key.size(1) == 1 && key.size(2) == 128, "key mismatch");
    TORCH_CHECK(value.is_cuda() && value.scalar_type() == at::kBFloat16 && value.sizes() == key.sizes(), "value mismatch");
    TORCH_CHECK(key.stride(2) == 1 && value.stride(2) == 1 && key.stride(0) >= 128 && value.stride(0) >= 128, "stride mismatch");
    TORCH_CHECK(indices.is_cuda() && indices.dim() == 1 && indices.is_contiguous(), "indices mismatch");
    bool idx_i64 = indices.scalar_type() == at::kLong;
    TORCH_CHECK(idx_i64 || indices.scalar_type() == at::kInt, "indices dtype mismatch");
    TORCH_CHECK(k_out.scalar_type() == at::kBFloat16 && k_out.is_cuda() && k_out.is_contiguous() && k_out.numel() == n * 128, "k_out mismatch");
    TORCH_CHECK(v_out.scalar_type() == at::kBFloat16 && v_out.is_cuda() && v_out.is_contiguous() && v_out.numel() == n * 128, "v_out mismatch");
    if (n == 0) return;

    const uint16_t* kp = reinterpret_cast<const uint16_t*>(key.data_ptr());
    const uint16_t* vp = reinterpret_cast<const uint16_t*>(value.data_ptr());
    uint16_t* kop = reinterpret_cast<uint16_t*>(k_out.data_ptr());
    uint16_t* vop = reinterpret_cast<uint16_t*>(v_out.data_ptr());
    int64_t ks = key.stride(0), vs = value.stride(0), rows = key.size(0);
    const void* ip = indices.data_ptr();

    bool a16 = (((uintptr_t)kp & 15) == 0 && (ks & 7) == 0 && ((uintptr_t)vp & 15) == 0 && (vs & 7) == 0
                && ((uintptr_t)kop & 15) == 0 && ((uintptr_t)vop & 15) == 0);
    bool a8 = !a16 && (((uintptr_t)kp & 7) == 0 && (ks & 3) == 0 && ((uintptr_t)vp & 7) == 0 && (vs & 3) == 0);

    c10::OptionalDeviceGuard guard(key.device());
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    if (a16) {
        dim3 grid((unsigned)((n + 15) / 16));
        if (idx_i64) residual_kv_gather_kernel<true, 16><<<grid, dim3(256), 0, stream>>>(kp, vp, ip, kop, vop, n, rows, ks, vs);
        else residual_kv_gather_kernel<false, 16><<<grid, dim3(256), 0, stream>>>(kp, vp, ip, kop, vop, n, rows, ks, vs);
    } else if (a8) {
        dim3 grid((unsigned)((n + 7) / 8));
        if (idx_i64) residual_kv_gather_kernel<true, 8><<<grid, dim3(256), 0, stream>>>(kp, vp, ip, kop, vop, n, rows, ks, vs);
        else residual_kv_gather_kernel<false, 8><<<grid, dim3(256), 0, stream>>>(kp, vp, ip, kop, vop, n, rows, ks, vs);
    } else {
        dim3 grid((unsigned)((n + 1) / 2));
        if (idx_i64) residual_kv_gather_kernel<true, 2><<<grid, dim3(256), 0, stream>>>(kp, vp, ip, kop, vop, n, rows, ks, vs);
        else residual_kv_gather_kernel<false, 2><<<grid, dim3(256), 0, stream>>>(kp, vp, ip, kop, vop, n, rows, ks, vs);
    }
}

// Partition Merge
template <bool HEADS_EQ_4, bool USE_NT>
__global__ void __launch_bounds__(256)
partition_merge_vec4_kernel(
    const uint16_t* __restrict__ P,
    const uint16_t* __restrict__ R,
    const float* __restrict__ PL,
    const float* __restrict__ RL,
    uint16_t* __restrict__ O,
    float* __restrict__ OL,
    int64_t tokens,
    int64_t heads,
    int64_t pl0, int64_t pl1,
    int64_t rl0, int64_t rl1,
    int64_t ol0, int64_t ol1
) {
    // 8 rows per wave64 (sub_row = 0..7, col_g = 0..7), 4 waves per block = 32 rows/block.
    const int tid = threadIdx.x;
    const int wave_id = tid >> 6;
    const int lane = tid & 63;
    const int sub_row = lane >> 3;
    const int col_g = lane & 7;
    const int64_t total_rows = tokens * heads;
    const int64_t wave_row0 = (int64_t)blockIdx.x * 32 + wave_id * 8;

    float pw_mine = 0.0f, rw_mine = 0.0f;
    if (lane < 8) {
        int64_t r_idx = wave_row0 + lane;
        if (r_idx < total_rows) {
            int64_t tok = HEADS_EQ_4 ? (r_idx >> 2) : (r_idx / heads);
            int64_t hd  = HEADS_EQ_4 ? (r_idx & 3)  : (r_idx % heads);
            float pl = PL[tok * pl0 + hd * pl1];
            float rl = RL[hd * rl0 + tok * rl1];
            float largest = fmaxf(pl, rl);
            float diff = -fabsf(pl - rl);
            float merged = largest + log1pf(expf(diff));
            if (pl == rl && isinf(pl)) merged = pl;
            pw_mine = expf(pl - merged);
            rw_mine = expf(rl - merged);
            // Safe even when OL aliases PL: each wave owns 8 disjoint rows and only lane < 8
            // reads PL[wave_row0 + lane] (completed above) and writes OL[wave_row0 + lane].
            OL[tok * ol0 + hd * ol1] = merged;
        }
    }
    float pw = __shfl(pw_mine, sub_row);
    float rw = __shfl(rw_mine, sub_row);

    const int64_t row_idx = wave_row0 + sub_row;
    if (row_idx < total_rows) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            int64_t off = row_idx * 128 + (half * 64 + col_g * 8);
            v4u32 pv, rv;
            if constexpr (USE_NT) {
                pv = __builtin_nontemporal_load(reinterpret_cast<const v4u32*>(P + off));
                rv = __builtin_nontemporal_load(reinterpret_cast<const v4u32*>(R + off));
            } else {
                pv = *reinterpret_cast<const v4u32*>(P + off);
                rv = *reinterpret_cast<const v4u32*>(R + off);
            }
            v4u32 ov;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float a0 = bf16_low_to_f32(pv[k]) * pw + bf16_low_to_f32(rv[k]) * rw;
                float a1 = bf16_high_to_f32(pv[k]) * pw + bf16_high_to_f32(rv[k]) * rw;
                ov[k] = pack_bf16_pair_u32(a0, a1);
            }
            if constexpr (USE_NT) {
                __builtin_nontemporal_store(ov, reinterpret_cast<v4u32*>(O + off));
            } else {
                *reinterpret_cast<v4u32*>(O + off) = ov;
            }
        }
    }
}

template <int ROWS_PER_BLOCK>
__global__ void __launch_bounds__(ROWS_PER_BLOCK * 32)
partition_merge_small_kernel(
    const uint16_t* __restrict__ P,
    const uint16_t* __restrict__ R,
    const float* __restrict__ PL,
    const float* __restrict__ RL,
    uint16_t* __restrict__ O,
    float* __restrict__ OL,
    int64_t tokens,
    int64_t heads,
    int64_t pl0, int64_t pl1,
    int64_t rl0, int64_t rl1,
    int64_t ol0, int64_t ol1
) {
    const int hw_id = threadIdx.x >> 5;
    const int l32 = threadIdx.x & 31;
    const int64_t row_idx = (int64_t)blockIdx.x * ROWS_PER_BLOCK + hw_id;
    const int64_t total_rows = tokens * heads;
    if (row_idx >= total_rows) return;

    const int64_t tok = row_idx / heads;
    const int64_t hd = row_idx % heads;
    float pl = PL[tok * pl0 + hd * pl1];
    float rl = RL[hd * rl0 + tok * rl1];
    float largest = fmaxf(pl, rl);
    float diff = -fabsf(pl - rl);
    float merged = largest + log1pf(expf(diff));
    if (pl == rl && isinf(pl)) merged = pl;
    float pw = expf(pl - merged);
    float rw = expf(rl - merged);

    const int64_t off = row_idx * 128 + l32 * 4;
    v2u32 pv = *reinterpret_cast<const v2u32*>(P + off);
    v2u32 rv = *reinterpret_cast<const v2u32*>(R + off);
    float o0 = bf16_low_to_f32(pv[0]) * pw + bf16_low_to_f32(rv[0]) * rw;
    float o1 = bf16_high_to_f32(pv[0]) * pw + bf16_high_to_f32(rv[0]) * rw;
    float o2 = bf16_low_to_f32(pv[1]) * pw + bf16_low_to_f32(rv[1]) * rw;
    float o3 = bf16_high_to_f32(pv[1]) * pw + bf16_high_to_f32(rv[1]) * rw;
    v2u32 ov;
    ov[0] = pack_bf16_pair_u32(o0, o1);
    ov[1] = pack_bf16_pair_u32(o2, o3);
    *reinterpret_cast<v2u32*>(O + off) = ov;

    if (l32 == 0) {
        OL[tok * ol0 + hd * ol1] = merged;
    }
}

void attention_partition_merge(
    torch::Tensor page,
    torch::Tensor page_lse,
    torch::Tensor residual,
    torch::Tensor residual_lse,
    torch::Tensor output,
    torch::Tensor output_lse
) {
    check_device(page, {page_lse, residual, residual_lse, output, output_lse});
    TORCH_CHECK(page.is_cuda() && page.scalar_type() == at::kBFloat16 && page.dim() == 3 && page.size(2) == 128 && page.is_contiguous(), "page mismatch");
    int64_t tokens = page.size(0), heads = page.size(1);
    TORCH_CHECK(residual.is_cuda() && residual.scalar_type() == at::kBFloat16 && residual.sizes() == page.sizes() && residual.is_contiguous(), "residual mismatch");
    TORCH_CHECK(output.is_cuda() && output.scalar_type() == at::kBFloat16 && output.sizes() == page.sizes() && output.is_contiguous(), "output mismatch");
    TORCH_CHECK(page_lse.is_cuda() && page_lse.scalar_type() == at::kFloat && page_lse.dim() == 2 && page_lse.size(0) == tokens && page_lse.size(1) == heads, "page_lse mismatch");
    TORCH_CHECK(residual_lse.is_cuda() && residual_lse.scalar_type() == at::kFloat && residual_lse.dim() == 2 && residual_lse.size(0) == heads && residual_lse.size(1) == tokens, "residual_lse mismatch");
    TORCH_CHECK(output_lse.is_cuda() && output_lse.scalar_type() == at::kFloat && output_lse.dim() == 2 && output_lse.size(0) == tokens && output_lse.size(1) == heads, "output_lse mismatch");
    if (tokens == 0 || heads == 0) return;

    c10::OptionalDeviceGuard guard(page.device());
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    const uint16_t* pp = reinterpret_cast<const uint16_t*>(page.data_ptr());
    const uint16_t* rp = reinterpret_cast<const uint16_t*>(residual.data_ptr());
    uint16_t* op = reinterpret_cast<uint16_t*>(output.data_ptr());
    const float* plp = page_lse.data_ptr<float>();
    const float* rlp = residual_lse.data_ptr<float>();
    float* olp = output_lse.data_ptr<float>();

    int64_t total_rows = tokens * heads;
    if (total_rows <= 256) {
        dim3 grid((unsigned)((total_rows + 1) / 2));
        partition_merge_small_kernel<2><<<grid, dim3(64), 0, stream>>>(
            pp, rp, plp, rlp, op, olp, tokens, heads,
            page_lse.stride(0), page_lse.stride(1),
            residual_lse.stride(0), residual_lse.stride(1),
            output_lse.stride(0), output_lse.stride(1)
        );
    } else {
        dim3 grid((unsigned)((total_rows + 31) / 32));
        if (heads == 4) {
            if (tokens >= 65536) {
                partition_merge_vec4_kernel<true, true><<<grid, dim3(256), 0, stream>>>(
                    pp, rp, plp, rlp, op, olp, tokens, heads,
                    page_lse.stride(0), page_lse.stride(1),
                    residual_lse.stride(0), residual_lse.stride(1),
                    output_lse.stride(0), output_lse.stride(1)
                );
            } else {
                partition_merge_vec4_kernel<true, false><<<grid, dim3(256), 0, stream>>>(
                    pp, rp, plp, rlp, op, olp, tokens, heads,
                    page_lse.stride(0), page_lse.stride(1),
                    residual_lse.stride(0), residual_lse.stride(1),
                    output_lse.stride(0), output_lse.stride(1)
                );
            }
        } else {
            partition_merge_vec4_kernel<false, false><<<grid, dim3(256), 0, stream>>>(
                pp, rp, plp, rlp, op, olp, tokens, heads,
                page_lse.stride(0), page_lse.stride(1),
                residual_lse.stride(0), residual_lse.stride(1),
                output_lse.stride(0), output_lse.stride(1)
            );
        }
    }
}

// =========================================================================
// 9. Tail Split-KV LSE Merge (Wave 2 prep, eliminates 5 PyTorch ops)
// =========================================================================
__global__ void __launch_bounds__(128)
tail_splitkv_merge_kernel(
    const uint16_t* __restrict__ Partial,
    const float* __restrict__ PartialLse,
    uint16_t* __restrict__ Out,
    int64_t splits,
    int64_t Tq,
    int64_t heads
) {
    // 1 block (128 threads, 1 thread per d=0..127) handles 1 (tok, head)
    const int64_t row_idx = (int64_t)blockIdx.x;
    const int64_t tok = row_idx / heads;
    const int64_t hd = row_idx % heads;
    const int d = threadIdx.x;

    __shared__ float s_w[64];
    if (d < splits) {
        const float* lse = PartialLse + hd * splits * Tq + tok;
        float mx = -INFINITY;
        for (int s = 0; s < splits; ++s) mx = fmaxf(mx, lse[s * Tq]);
        if (isinf(mx)) mx = 0.f;
        // ATen reduces these short strided dimensions with four accumulators.
        float sums[4] = {};
        for (int s = 0; s < splits; ++s) sums[s % 4] += expf(lse[s * Tq] - mx);
        const float log_total = logf(((sums[0] + sums[1]) + sums[2]) + sums[3]) + mx;
        s_w[d] = expf(lse[d * Tq] - log_total);
    }
    __syncthreads();

    float sums[4] = {};
    const int64_t tok_stride = Tq * heads * 128;
    const uint16_t* p = Partial + (tok * heads + hd) * 128 + d;
    for (int s = 0; s < splits; ++s) sums[s % 4] += bf16_u16_to_f32(p[s * tok_stride]) * s_w[s];
    const float total = ((sums[0] + sums[1]) + sums[2]) + sums[3];
    Out[(tok * heads + hd) * 128 + d] = f32_to_bf16_u16(total);
}

void splitkv_lse_merge(
    torch::Tensor partial,
    torch::Tensor partial_lse,
    torch::Tensor output,
    int64_t splits,
    int64_t tail_tokens
) {
    check_device(partial, {partial_lse, output});
    TORCH_CHECK(partial.is_cuda() && partial.scalar_type() == at::kBFloat16 && partial.is_contiguous() && partial.dim() == 3 && partial.size(2) == 128, "partial mismatch");
    int64_t heads = partial.size(1);
    TORCH_CHECK(partial.size(0) == splits * tail_tokens, "partial split*Tq mismatch");
    TORCH_CHECK(splits > 0 && splits <= 64, "splits must be in 1..64");
    TORCH_CHECK(partial_lse.is_cuda() && partial_lse.scalar_type() == at::kFloat && partial_lse.is_contiguous() && partial_lse.numel() == heads * splits * tail_tokens, "partial_lse mismatch");
    TORCH_CHECK(output.is_cuda() && output.scalar_type() == at::kBFloat16 && output.is_contiguous() && output.size(0) == tail_tokens && output.size(1) == heads && output.size(2) == 128, "output mismatch");
    if (tail_tokens == 0 || heads == 0) return;

    c10::OptionalDeviceGuard guard(partial.device());
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    dim3 grid((unsigned)(tail_tokens * heads));
    tail_splitkv_merge_kernel<<<grid, dim3(128), 0, stream>>>(
        reinterpret_cast<const uint16_t*>(partial.data_ptr()),
        partial_lse.data_ptr<float>(),
        reinterpret_cast<uint16_t*>(output.data_ptr()),
        splits,
        tail_tokens,
        heads
    );
}

} // namespace aiter

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("residual_rmsnorm_smoothquant", &aiter::residual_rmsnorm_smoothquant,
          pybind11::arg("residual_in"), pybind11::arg("delta"), pybind11::arg("residual_out"), pybind11::arg("norm_weight"), pybind11::arg("inverse"), pybind11::arg("q_out"), pybind11::arg("scale_out"), pybind11::arg("norm_bf16_out"), pybind11::arg("eps"), pybind11::arg("has_delta"), pybind11::arg("write_residual"), pybind11::arg("write_norm_bf16"), pybind11::arg("write_quant"));
    m.def("qkv_permute_norm_rope", &aiter::qkv_permute_norm_rope,
          pybind11::arg("q"), pybind11::arg("k"), pybind11::arg("v"), pybind11::arg("q_norm_weight"), pybind11::arg("k_norm_weight"), pybind11::arg("inv_perm"), pybind11::arg("rope"), pybind11::arg("q_out"), pybind11::arg("k_out"), pybind11::arg("v_out"), pybind11::arg("mod_c0"), pybind11::arg("mod_c1"), pybind11::arg("eps"));
    m.def("qkv_permute_norm_rope_cp8_pack", &aiter::qkv_permute_norm_rope_cp8_pack,
          pybind11::arg("q"), pybind11::arg("k"), pybind11::arg("v"), pybind11::arg("q_norm_weight"), pybind11::arg("k_norm_weight"), pybind11::arg("inv_perm"), pybind11::arg("rope"), pybind11::arg("output"), pybind11::arg("mod_c0"), pybind11::arg("mod_c1"), pybind11::arg("eps"));
    m.def("kv_permute_norm_rope_cp8_pack", &aiter::kv_permute_norm_rope_cp8_pack,
          pybind11::arg("k"), pybind11::arg("v"), pybind11::arg("k_norm_weight"), pybind11::arg("inv_perm"), pybind11::arg("rope"), pybind11::arg("output"), pybind11::arg("mod_c0"), pybind11::arg("mod_c1"), pybind11::arg("eps"));
    m.def("q_permute_norm_rope_cp8_pack", &aiter::q_permute_norm_rope_cp8_pack,
          pybind11::arg("q"), pybind11::arg("q_norm_weight"), pybind11::arg("inv_perm"), pybind11::arg("rope"), pybind11::arg("output"), pybind11::arg("mod_c0"), pybind11::arg("mod_c1"), pybind11::arg("eps"));
    m.def("attn_permute_gate_quant", &aiter::attn_permute_gate_quant,
          pybind11::arg("x"), pybind11::arg("perm"), pybind11::arg("g"), pybind11::arg("inverse"), pybind11::arg("q_out"), pybind11::arg("scale_out"));
    m.def("attn_permute_gate_quant_cp8", &aiter::attn_permute_gate_quant_cp8,
          pybind11::arg("v_src"), pybind11::arg("t_src"), pybind11::arg("perm"), pybind11::arg("g"), pybind11::arg("inverse"), pybind11::arg("q_out"), pybind11::arg("scale_out"), pybind11::arg("total_rows"), pybind11::arg("video_rows"));
    m.def("cp8_qkv_pack", &aiter::cp8_qkv_pack,
          pybind11::arg("q"), pybind11::arg("k"), pybind11::arg("v"), pybind11::arg("output"));
    m.def("cp8_attn_slice_restore", &aiter::cp8_attn_slice_restore,
          pybind11::arg("src"), pybind11::arg("dst"), pybind11::arg("count"));
    m.def("cp8_attn_output_restore", &aiter::cp8_attn_output_restore,
          pybind11::arg("v_src"), pybind11::arg("t_src"), pybind11::arg("output"), pybind11::arg("total_rows"), pybind11::arg("video_rows"));
    m.def("gather_kv_rows", &aiter::gather_kv_rows,
          pybind11::arg("key"), pybind11::arg("value"), pybind11::arg("indices"), pybind11::arg("k_out"), pybind11::arg("v_out"));
    m.def("attention_partition_merge", &aiter::attention_partition_merge,
          pybind11::arg("page"), pybind11::arg("page_lse"), pybind11::arg("residual"), pybind11::arg("residual_lse"), pybind11::arg("output"), pybind11::arg("output_lse"));
    m.def("splitkv_lse_merge", &aiter::splitkv_lse_merge,
          pybind11::arg("partial"), pybind11::arg("partial_lse"), pybind11::arg("output"), pybind11::arg("splits"), pybind11::arg("tail_tokens"));
}
#endif
