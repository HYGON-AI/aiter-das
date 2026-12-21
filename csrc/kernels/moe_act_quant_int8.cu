// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// Pure-HIP fused SwiGLU (silu_and_mul) + per-token INT8 quantization kernel.
// Aligns strictly with aiter two-step semantics:
//   v = bf16(silu(gate) * up), scale = amax(|v|) / 127 (1.0f if amax == 0),
//   q = clamp(rn(v / scale), -127, 127).

#include "moe_act_quant_int8.h"

#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <c10/hip/HIPException.h>
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <cstdint>

namespace {

constexpr int kThreads = 256;
constexpr int kVec = 8;
#if defined(__AMDGCN_WAVEFRONT_SIZE)
constexpr int kWaveSize = __AMDGCN_WAVEFRONT_SIZE;
#elif defined(__GFX9__) || defined(__GFX8__)
constexpr int kWaveSize = 64;
#else
constexpr int kWaveSize = 32;
#endif

__device__ __forceinline__ float silu(float x) {
    return x / (1.0f + __expf(-x));
}

template <int TPR>
__global__ __launch_bounds__(kThreads)
void act_quant_vec(const uint4* __restrict__ in,
                   int8_t* __restrict__ out_q,
                   float* __restrict__ out_scale,
                   int rows, int inter) {
    constexpr int RPB = kThreads / TPR;
    constexpr int ELEMS = kVec;

    const int r = blockIdx.x * RPB + (threadIdx.x / TPR);
    const int lane = threadIdx.x % TPR;

    if constexpr (TPR <= kWaveSize) {
        // Single-wave (or sub-wave) row: zero LDS, zero __syncthreads(), safe early return.
        if (r >= rows) return;

        const uint4* gv = in + static_cast<int64_t>(r) * (2 * inter / kVec);
        const uint4* uv = gv + inter / kVec;
        const uint4 g4 = gv[lane];
        const uint4 u4 = uv[lane];

        const hip_bfloat16* gb = reinterpret_cast<const hip_bfloat16*>(&g4);
        const hip_bfloat16* ub = reinterpret_cast<const hip_bfloat16*>(&u4);

        float v[ELEMS];
        float amax = 0.0f;
#pragma unroll
        for (int j = 0; j < ELEMS; ++j) {
            v[j] = static_cast<float>(static_cast<hip_bfloat16>(
                silu(static_cast<float>(gb[j])) * static_cast<float>(ub[j])));
            amax = fmaxf(amax, fabsf(v[j]));
        }

#pragma unroll
        for (int off = TPR / 2; off > 0; off >>= 1)
            amax = fmaxf(amax, __shfl_xor(amax, off, TPR));

        const float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
        if (lane == 0) out_scale[r] = scale;

        const float inv = 1.0f / scale;
        int8_t q[ELEMS];
#pragma unroll
        for (int j = 0; j < ELEMS; ++j) {
            int32_t iv = __float2int_rn(v[j] * inv);
            q[j] = static_cast<int8_t>(max(-127, min(127, iv)));
        }
        *reinterpret_cast<int64_t*>(out_q + static_cast<int64_t>(r) * inter + lane * ELEMS) =
            *reinterpret_cast<const int64_t*>(q);
    } else {
        // Multi-wave row: clamp row index for in-bounds load (rows > 0 guaranteed by host),
        // keeping straight-line VGPR scheduling and ensuring every thread reaches __syncthreads().
        const bool valid = (r < rows);
        const int safe_r = valid ? r : (rows - 1);
        const uint4* gv = in + static_cast<int64_t>(safe_r) * (2 * inter / kVec);
        const uint4* uv = gv + inter / kVec;
        const uint4 g4 = gv[lane];
        const uint4 u4 = uv[lane];

        const hip_bfloat16* gb = reinterpret_cast<const hip_bfloat16*>(&g4);
        const hip_bfloat16* ub = reinterpret_cast<const hip_bfloat16*>(&u4);

        float v[ELEMS];
        float amax = 0.0f;
#pragma unroll
        for (int j = 0; j < ELEMS; ++j) {
            v[j] = static_cast<float>(static_cast<hip_bfloat16>(
                silu(static_cast<float>(gb[j])) * static_cast<float>(ub[j])));
            amax = fmaxf(amax, fabsf(v[j]));
        }

        constexpr int NW = TPR / 32;
        __shared__ float s_warp[kThreads / 32];
        __shared__ float s_inv[kThreads / TPR];

#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        if ((threadIdx.x & 31) == 0) s_warp[threadIdx.x >> 5] = amax;
        __syncthreads();

        const int row_slot = threadIdx.x / TPR;
        if (lane == 0) {
            float m = s_warp[row_slot * NW];
#pragma unroll
            for (int i = 1; i < NW; ++i) m = fmaxf(m, s_warp[row_slot * NW + i]);
            const float scale = (m > 0.0f) ? (m / 127.0f) : 1.0f;
            s_inv[row_slot] = 1.0f / scale;
            if (valid) out_scale[r] = scale;
        }
        __syncthreads();

        if (!valid) return;

        const float inv = s_inv[row_slot];
        int8_t q[ELEMS];
#pragma unroll
        for (int j = 0; j < ELEMS; ++j) {
            int32_t iv = __float2int_rn(v[j] * inv);
            q[j] = static_cast<int8_t>(max(-127, min(127, iv)));
        }
        *reinterpret_cast<int64_t*>(out_q + static_cast<int64_t>(r) * inter + lane * ELEMS) =
            *reinterpret_cast<const int64_t*>(q);
    }
}

__global__ __launch_bounds__(kThreads)
void act_quant_generic(const hip_bfloat16* __restrict__ in,
                       int8_t* __restrict__ out_q,
                       float* __restrict__ out_scale,
                       int rows, int inter) {
    // 32-thread sub-wave per row: zero LDS, zero __syncthreads(), safe early return.
    const int r = blockIdx.x * (kThreads / 32) + (threadIdx.x / 32);
    const int lane = threadIdx.x % 32;
    if (r >= rows) return;

    const hip_bfloat16* g = in + static_cast<int64_t>(r) * (2 * inter);
    const hip_bfloat16* u = g + inter;

    float amax = 0.0f;
    for (int j = lane; j < inter; j += 32) {
        const float v = static_cast<float>(static_cast<hip_bfloat16>(
            silu(static_cast<float>(g[j])) * static_cast<float>(u[j])));
        amax = fmaxf(amax, fabsf(v));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        amax = fmaxf(amax, __shfl_xor(amax, off, 32));

    const float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    if (lane == 0) out_scale[r] = scale;

    const float inv = 1.0f / scale;
    int8_t* dst = out_q + static_cast<int64_t>(r) * inter;
    for (int j = lane; j < inter; j += 32) {
        int32_t iv = __float2int_rn(
            static_cast<float>(static_cast<hip_bfloat16>(
                silu(static_cast<float>(g[j])) * static_cast<float>(u[j]))) * inv);
        dst[j] = static_cast<int8_t>(max(-127, min(127, iv)));
    }
}

}  // namespace

namespace aiter {
namespace moe {

void fused_silu_mul_per_token_quant_int8(
    const torch::Tensor& input,
    torch::Tensor& out_q,
    torch::Tensor& out_scale) {
    TORCH_CHECK(input.is_cuda() && input.is_contiguous() && input.dtype() == torch::kBFloat16,
                "input must be contiguous bfloat16 CUDA tensor");
    TORCH_CHECK(input.dim() == 2 && (input.size(1) % 2 == 0),
                "input must be 2D [rows, 2 * inter]");
    const int rows = static_cast<int>(input.size(0));
    const int inter = static_cast<int>(input.size(1) / 2);
    const auto dev = input.device();
    TORCH_CHECK(out_q.is_cuda() && out_q.device() == dev && out_q.is_contiguous() &&
                out_q.dtype() == torch::kInt8,
                "out_q must be contiguous int8 CUDA tensor on the same device");
    TORCH_CHECK(out_q.dim() == 2 && out_q.size(0) == rows && out_q.size(1) == inter, "out_q shape mismatch");
    TORCH_CHECK(out_scale.is_cuda() && out_scale.device() == dev && out_scale.is_contiguous() &&
                out_scale.dtype() == torch::kFloat32,
                "out_scale must be contiguous float32 CUDA tensor on the same device");
    TORCH_CHECK(out_scale.numel() == rows, "out_scale numel must equal rows");
    if (rows == 0 || inter == 0) return;

    const at::hip::OptionalHIPGuardMasqueradingAsCUDA device_guard(dev);
    auto s = at::hip::getCurrentHIPStream().stream();
    auto* qo = out_q.data_ptr<int8_t>();
    auto* so = out_scale.data_ptr<float>();
    const auto* gi = reinterpret_cast<const hip_bfloat16*>(input.data_ptr());

    const int tpr = inter / kVec;
    if (inter % kVec == 0 && tpr % 32 == 0 && kThreads % tpr == 0 && tpr <= kThreads) {
        const int rpb = kThreads / tpr;
        const int grid = (rows + rpb - 1) / rpb;
        const auto* vi = reinterpret_cast<const uint4*>(input.data_ptr());
        switch (tpr) {
            case 32:  hipLaunchKernelGGL((act_quant_vec<32>),  dim3(grid), dim3(kThreads), 0, s, vi, qo, so, rows, inter); break;
            case 64:  hipLaunchKernelGGL((act_quant_vec<64>),  dim3(grid), dim3(kThreads), 0, s, vi, qo, so, rows, inter); break;
            case 128: hipLaunchKernelGGL((act_quant_vec<128>), dim3(grid), dim3(kThreads), 0, s, vi, qo, so, rows, inter); break;
            case 256: hipLaunchKernelGGL((act_quant_vec<256>), dim3(grid), dim3(kThreads), 0, s, vi, qo, so, rows, inter); break;
            default:
                hipLaunchKernelGGL(act_quant_generic,
                                   dim3((rows + kThreads / 32 - 1) / (kThreads / 32)), dim3(kThreads), 0, s,
                                   gi, qo, so, rows, inter);
                break;
        }
    } else {
        hipLaunchKernelGGL(act_quant_generic,
                           dim3((rows + kThreads / 32 - 1) / (kThreads / 32)), dim3(kThreads), 0, s,
                           gi, qo, so, rows, inter);
    }
    C10_HIP_CHECK(hipGetLastError());
}

}  // namespace moe
}  // namespace aiter
