// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
//
// Pure-HIP Masked MoE Sum skipping remote/invalid EP routes (module_masked_moe_sum).
#pragma once

#include <torch/extension.h>

#include <cstdint>
#include <optional>

namespace aiter {
namespace moe {

void masked_moe_sum(
    const torch::Tensor& input,
    const torch::Tensor& topk_ids,
    const std::optional<torch::Tensor>& expert_map,
    torch::Tensor& output,
    int64_t global_num_experts);

}  // namespace moe
}  // namespace aiter
