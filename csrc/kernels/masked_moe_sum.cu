// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// Pure-HIP Masked MoE Sum: skips non-local / invalid EP routes so
// stage-2 `second` buffer needs no zero-initialization (`torch.empty`) and
// skips ~50% of HBM reads on EP=2.

#include "masked_moe_sum.h"

#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <c10/hip/HIPException.h>
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace {

template <bool IS_BF16>
__device__ __forceinline__ float load_elem_to_f32(uint16_t raw) {
    if constexpr (IS_BF16) {
        hip_bfloat16 b;
        b.data = raw;
        return static_cast<float>(b);
    } else {
        union {
            uint16_t u;
            __half h;
        } cvt;
        cvt.u = raw;
        return __half2float(cvt.h);
    }
}

template <bool IS_BF16>
__device__ __forceinline__ uint16_t store_f32_to_elem(float v) {
    if constexpr (IS_BF16) {
        hip_bfloat16 b = hip_bfloat16(v);
        return b.data;
    } else {
        union {
            uint16_t u;
            __half h;
        } cvt;
        cvt.h = __float2half_rn(v);
        return cvt.u;
    }
}

template <bool IS_BF16>
__global__ __launch_bounds__(64)
void masked_moe_sum_vec8_kernel(
    const uint16_t* __restrict__ second,
    const void* __restrict__ topk_ids,
    int ids_is_i64,
    const int32_t* __restrict__ expert_map,
    uint16_t* __restrict__ out,
    int M,
    int top_k,
    int H,
    int global_num_experts) {
    const int m = blockIdx.x;
    const int h_base = (blockIdx.y * 64 + threadIdx.x) * 8;
    if (m >= M || h_base >= H) return;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int64_t id_row = static_cast<int64_t>(m) * top_k;
    const int64_t sec_tok_base = id_row * H + h_base;

    for (int k = 0; k < top_k; ++k) {
        int64_t gid = ids_is_i64
            ? reinterpret_cast<const int64_t*>(topk_ids)[id_row + k]
            : static_cast<int64_t>(reinterpret_cast<const int32_t*>(topk_ids)[id_row + k]);
        if (gid < 0 || gid >= global_num_experts) continue;
        if (expert_map != nullptr && expert_map[gid] < 0) continue;

        const uint4 v = *reinterpret_cast<const uint4*>(second + sec_tok_base + static_cast<int64_t>(k) * H);
        const uint16_t* raw = reinterpret_cast<const uint16_t*>(&v);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[j] += load_elem_to_f32<IS_BF16>(raw[j]);
        }
    }

    uint4 out_v;
    uint16_t* out_raw = reinterpret_cast<uint16_t*>(&out_v);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        out_raw[j] = store_f32_to_elem<IS_BF16>(acc[j]);
    }
    *reinterpret_cast<uint4*>(out + static_cast<int64_t>(m) * H + h_base) = out_v;
}

}  // namespace

namespace aiter {
namespace moe {

void masked_moe_sum(
    const torch::Tensor& input,
    const torch::Tensor& topk_ids,
    const std::optional<torch::Tensor>& expert_map,
    torch::Tensor& output,
    int64_t global_num_experts) {
    TORCH_CHECK(input.is_cuda() && input.is_contiguous() && input.dim() == 3,
                "input must be contiguous 3D [M, top_k, H] CUDA tensor");
    TORCH_CHECK(topk_ids.is_cuda() && topk_ids.is_contiguous() && topk_ids.dim() == 2,
                "topk_ids must be contiguous 2D [M, top_k] CUDA tensor");
    TORCH_CHECK(output.is_cuda() && output.is_contiguous() && output.dim() == 2,
                "output must be contiguous 2D [M, H] CUDA tensor");
    const auto dev = input.device();
    TORCH_CHECK(topk_ids.device() == dev && output.device() == dev,
                "input, topk_ids, output must be on the same device");
    TORCH_CHECK(input.dtype() == output.dtype(), "input and output dtype mismatch");
    TORCH_CHECK(input.dtype() == torch::kBFloat16 || input.dtype() == torch::kFloat16,
                "input/output must be bfloat16 or float16");

    const int M = static_cast<int>(input.size(0));
    const int top_k = static_cast<int>(input.size(1));
    const int H = static_cast<int>(input.size(2));
    TORCH_CHECK(topk_ids.size(0) == M && topk_ids.size(1) == top_k, "topk_ids shape mismatch");
    TORCH_CHECK(output.size(0) == M && output.size(1) == H, "output shape mismatch");
    TORCH_CHECK((H & 7) == 0, "H must be a multiple of 8");
    TORCH_CHECK(global_num_experts > 0, "global_num_experts must be positive");
    if (M == 0 || H == 0) return;

    int ids_is_i64 = 0;
    if (topk_ids.dtype() == torch::kInt64) {
        ids_is_i64 = 1;
    } else if (topk_ids.dtype() == torch::kInt32) {
        ids_is_i64 = 0;
    } else {
        TORCH_CHECK(false, "topk_ids must be int32 or int64");
    }

    const int32_t* emap_p = nullptr;
    if (expert_map.has_value() && expert_map->numel() > 0) {
        TORCH_CHECK(expert_map->is_cuda() && expert_map->device() == dev &&
                    expert_map->is_contiguous() && expert_map->dtype() == torch::kInt32,
                    "expert_map must be contiguous int32 CUDA tensor on the same device");
        TORCH_CHECK(expert_map->numel() >= global_num_experts,
                    "expert_map length must be >= global_num_experts");
        emap_p = expert_map->data_ptr<int32_t>();
    }

    const at::hip::OptionalHIPGuardMasqueradingAsCUDA device_guard(dev);
    auto stream = at::hip::getCurrentHIPStream().stream();
    const int h_blocks = (H + 511) / 512;
    TORCH_CHECK(h_blocks <= 65535, "H exceeds HIP grid.y limit");
    const dim3 grid(M, h_blocks);
    const dim3 block(64);
    const auto* sec_p = reinterpret_cast<const uint16_t*>(input.data_ptr());
    auto* out_p = reinterpret_cast<uint16_t*>(output.data_ptr());
    const int E = static_cast<int>(global_num_experts);

    if (input.dtype() == torch::kBFloat16) {
        hipLaunchKernelGGL(
            (masked_moe_sum_vec8_kernel<true>),
            grid, block, 0, stream,
            sec_p, topk_ids.data_ptr(), ids_is_i64, emap_p, out_p, M, top_k, H, E);
    } else {
        hipLaunchKernelGGL(
            (masked_moe_sum_vec8_kernel<false>),
            grid, block, 0, stream,
            sec_p, topk_ids.data_ptr(), ids_is_i64, emap_p, out_p, M, top_k, H, E);
    }
    C10_HIP_CHECK(hipGetLastError());
}

}  // namespace moe
}  // namespace aiter
