// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
//
// Single-CTA fused EP route-mapping + MoE sorting (module_moe_map_sort).
#pragma once

#include <torch/extension.h>

#include <cstdint>
#include <optional>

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
    int64_t block_m);

}  // namespace moe
}  // namespace aiter
