// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// Pure HIP C++ single-launch fused EP route-mapping + MoE sorting kernel
// for AITER INT8 ASM MoE.

#include "moe_map_sort.h"

#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <c10/hip/HIPException.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>

namespace {

constexpr int kThreads = 256;
constexpr int kMaxExperts = 256;

__device__ __forceinline__ int wave64_excl_scan(int v, int lane) {
    int x = v;
    #pragma unroll
    for (int off = 1; off < 64; off <<= 1) {
        int n = __shfl_up(x, off, 64);
        if (lane >= off) x += n;
    }
    return x - v;
}

template <typename IdT, bool HAS_MAP>
__launch_bounds__(kThreads, 2)
__global__ void moe_map_and_sort_single_cta_kernel(
    const IdT* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ expert_map,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int32_t* __restrict__ out_experts,
    int32_t* __restrict__ out_positions,
    int32_t* __restrict__ out_count,
    int M,
    int K,
    int E_global,
    int E_local,
    int block_m) {
    const int tid = threadIdx.x;
    const int routes = M * K;

    __shared__ int32_t s_map[kMaxExperts];
    __shared__ int32_t s_counts[kMaxExperts];
    __shared__ int32_t s_starts[kMaxExperts];
    __shared__ int32_t s_cursor[kMaxExperts];
    __shared__ int32_t s_wave_totals[4];

    if constexpr (HAS_MAP) {
        if (tid < E_global) s_map[tid] = expert_map[tid];
    }
    s_counts[tid] = 0;
    __syncthreads();

    // Pass 1: histogram local expert counts
    for (int r = tid; r < routes; r += kThreads) {
        int64_t gid = static_cast<int64_t>(topk_ids[r]);
        if (gid >= 0 && gid < E_global) {
            int32_t le = HAS_MAP ? s_map[static_cast<int>(gid)] : static_cast<int32_t>(gid);
            if (le >= 0 && le < E_local) {
                atomicAdd(&s_counts[le], 1);
            }
        }
    }
    __syncthreads();

    // Pass 2: exclusive prefix sum over padded counts across 256 slots (4 Wave64s)
    const int cnt_e = (tid < E_local) ? s_counts[tid] : 0;
    const int pad_e = (cnt_e > 0) ? (((cnt_e + block_m - 1) / block_m) * block_m) : 0;

    const int wave_id = tid >> 6;
    const int lane = tid & 63;
    const int excl_in_wave = wave64_excl_scan(pad_e, lane);
    if (lane == 63) {
        s_wave_totals[wave_id] = excl_in_wave + pad_e;
    }
    __syncthreads();

    int wave_off = 0;
    if (wave_id == 1) wave_off = s_wave_totals[0];
    else if (wave_id == 2) wave_off = s_wave_totals[0] + s_wave_totals[1];
    else if (wave_id == 3) wave_off = s_wave_totals[0] + s_wave_totals[1] + s_wave_totals[2];

    const int start_e = wave_off + excl_in_wave;
    if (tid < E_local) {
        s_starts[tid] = start_e;
        s_cursor[tid] = start_e;
        out_positions[tid] = cnt_e;
        out_positions[E_local + tid] = start_e;
    }
    if (tid == 0) {
        const int total_padded = s_wave_totals[0] + s_wave_totals[1] + s_wave_totals[2] + s_wave_totals[3];
        out_count[0] = total_padded;
    }
    __syncthreads();

    // Pass 3: write tile expert IDs + padding tail slots for every active expert
    const int32_t pad_id = M | (K << 24);
    if (tid < E_local && pad_e > 0) {
        const int tile_start = start_e / block_m;
        const int num_tiles = pad_e / block_m;
        for (int t = 0; t < num_tiles; ++t) {
            out_experts[tile_start + t] = tid;
        }
        for (int p = cnt_e; p < pad_e; ++p) {
            out_ids[start_e + p] = pad_id;
            out_weights[start_e + p] = 0.0f;
        }
    }

    // Pass 4: scatter valid routes into sorted bins
    for (int r = tid; r < routes; r += kThreads) {
        int64_t gid = static_cast<int64_t>(topk_ids[r]);
        if (gid >= 0 && gid < E_global) {
            int32_t le = HAS_MAP ? s_map[static_cast<int>(gid)] : static_cast<int32_t>(gid);
            if (le >= 0 && le < E_local) {
                int dst = atomicAdd(&s_cursor[le], 1);
                int tok = r / K;
                int slot = r - tok * K;
                out_ids[dst] = tok | (slot << 24);
                out_weights[dst] = topk_weights[r];
            }
        }
    }
}

}  // namespace

namespace aiter {
namespace moe {

void moe_map_and_sort_fwd(
    const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights,
    const std::optional<torch::Tensor>& expert_map,
    torch::Tensor& sorted_token_ids,
    torch::Tensor& sorted_weights,
    torch::Tensor& sorted_expert_ids,
    torch::Tensor& tokens_positions_per_expert,
    torch::Tensor& num_valid_ids,
    int64_t global_num_experts,
    int64_t local_num_experts,
    int64_t block_m) {
    TORCH_CHECK(topk_ids.is_cuda() && topk_ids.is_contiguous(), "topk_ids must be contiguous CUDA tensor");
    const auto dev = topk_ids.device();
    TORCH_CHECK(topk_weights.is_cuda() && topk_weights.device() == dev &&
                topk_weights.is_contiguous() && topk_weights.dtype() == torch::kFloat32,
                "topk_weights must be contiguous float32 CUDA tensor on the same device");
    TORCH_CHECK(topk_ids.dim() == 2 && topk_weights.dim() == 2, "topk_ids/weights must be 2D [M, K]");
    const int M = static_cast<int>(topk_ids.size(0));
    const int K = static_cast<int>(topk_ids.size(1));
    TORCH_CHECK(topk_weights.size(0) == M && topk_weights.size(1) == K, "topk_weights shape mismatch");
    const int E_global = static_cast<int>(global_num_experts);
    const int E_local = static_cast<int>(local_num_experts);
    const int bm = static_cast<int>(block_m);
    TORCH_CHECK(E_global > 0 && E_global <= kMaxExperts, "global_num_experts must be in (0, 256]");
    TORCH_CHECK(E_local > 0 && E_local <= kMaxExperts, "local_num_experts must be in (0, 256]");
    TORCH_CHECK(bm > 0, "block_m must be positive");
    TORCH_CHECK(sorted_token_ids.is_cuda() && sorted_token_ids.device() == dev &&
                sorted_token_ids.is_contiguous() && sorted_token_ids.dtype() == torch::kInt32,
                "sorted_token_ids must be contiguous int32 CUDA tensor on the same device");
    TORCH_CHECK(sorted_weights.is_cuda() && sorted_weights.device() == dev &&
                sorted_weights.is_contiguous() && sorted_weights.dtype() == torch::kFloat32,
                "sorted_weights must be contiguous float32 CUDA tensor on the same device");
    TORCH_CHECK(sorted_expert_ids.is_cuda() && sorted_expert_ids.device() == dev &&
                sorted_expert_ids.is_contiguous() && sorted_expert_ids.dtype() == torch::kInt32,
                "sorted_expert_ids must be contiguous int32 CUDA tensor on the same device");
    TORCH_CHECK(tokens_positions_per_expert.is_cuda() && tokens_positions_per_expert.device() == dev &&
                tokens_positions_per_expert.is_contiguous() &&
                tokens_positions_per_expert.dtype() == torch::kInt32 &&
                tokens_positions_per_expert.numel() >= 2 * E_local,
                "tokens_positions_per_expert must be contiguous int32 CUDA tensor with >= 2*E_local elements");
    TORCH_CHECK(num_valid_ids.is_cuda() && num_valid_ids.device() == dev &&
                num_valid_ids.is_contiguous() && num_valid_ids.dtype() == torch::kInt32 &&
                num_valid_ids.numel() >= 1,
                "num_valid_ids must be contiguous int32 CUDA tensor with >= 1 element");
    const at::hip::OptionalHIPGuardMasqueradingAsCUDA device_guard(dev);
    if (M == 0) {
        num_valid_ids.zero_();
        tokens_positions_per_expert.view({-1}).narrow(0, 0, 2 * E_local).zero_();
        return;
    }

    const int64_t routes = static_cast<int64_t>(M) * K;
    const int64_t active = std::min<int64_t>(routes, E_local);
    const int64_t max_tiles = (routes - active) / bm + active;
    const int64_t max_padded = max_tiles * bm;
    TORCH_CHECK(sorted_token_ids.numel() >= max_padded, "sorted_token_ids capacity too small");
    TORCH_CHECK(sorted_weights.numel() >= max_padded, "sorted_weights capacity too small");
    TORCH_CHECK(sorted_expert_ids.numel() >= max_tiles, "sorted_expert_ids capacity too small");

    const bool has_map = expert_map.has_value() && expert_map->numel() > 0;
    const int32_t* em = nullptr;
    if (has_map) {
        TORCH_CHECK(expert_map->is_cuda() && expert_map->device() == dev &&
                    expert_map->is_contiguous() && expert_map->dtype() == torch::kInt32,
                    "expert_map must be contiguous int32 CUDA tensor on the same device");
        TORCH_CHECK(expert_map->numel() >= E_global,
                    "expert_map length must be >= global_num_experts");
        em = expert_map->data_ptr<int32_t>();
    }

    auto stream = at::hip::getCurrentHIPStream().stream();
    const float* tw = topk_weights.data_ptr<float>();
    int32_t* oi = sorted_token_ids.data_ptr<int32_t>();
    float* ow = sorted_weights.data_ptr<float>();
    int32_t* oe = sorted_expert_ids.data_ptr<int32_t>();
    int32_t* op = tokens_positions_per_expert.data_ptr<int32_t>();
    int32_t* oc = num_valid_ids.data_ptr<int32_t>();

    if (topk_ids.dtype() == torch::kInt32) {
        const int32_t* ti = topk_ids.data_ptr<int32_t>();
        if (has_map) {
            hipLaunchKernelGGL((moe_map_and_sort_single_cta_kernel<int32_t, true>),
                               dim3(1), dim3(kThreads), 0, stream,
                               ti, tw, em, oi, ow, oe, op, oc, M, K, E_global, E_local, bm);
        } else {
            hipLaunchKernelGGL((moe_map_and_sort_single_cta_kernel<int32_t, false>),
                               dim3(1), dim3(kThreads), 0, stream,
                               ti, tw, em, oi, ow, oe, op, oc, M, K, E_global, E_local, bm);
        }
    } else if (topk_ids.dtype() == torch::kInt64) {
        const int64_t* ti = topk_ids.data_ptr<int64_t>();
        if (has_map) {
            hipLaunchKernelGGL((moe_map_and_sort_single_cta_kernel<int64_t, true>),
                               dim3(1), dim3(kThreads), 0, stream,
                               ti, tw, em, oi, ow, oe, op, oc, M, K, E_global, E_local, bm);
        } else {
            hipLaunchKernelGGL((moe_map_and_sort_single_cta_kernel<int64_t, false>),
                               dim3(1), dim3(kThreads), 0, stream,
                               ti, tw, em, oi, ow, oe, op, oc, M, K, E_global, E_local, bm);
        }
    } else {
        TORCH_CHECK(false, "topk_ids must be int32 or int64");
    }
    C10_HIP_CHECK(hipGetLastError());
}

}  // namespace moe
}  // namespace aiter
