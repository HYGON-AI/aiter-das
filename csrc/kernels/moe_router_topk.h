// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
//
// Fused Direct-BF16 Wave64 MoE Router GEMM + Top-8 Softmax (module_moe_router_topk).
#pragma once

#include <torch/extension.h>

#include <cstdint>

namespace aiter {
namespace moe {

void fused_moe_router_topk_forward(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor topk_weights,
    torch::Tensor topk_ids,
    torch::Tensor ws_logits,
    torch::Tensor ws_counters,
    int64_t top_k,
    bool renormalize,
    bool bf16_round_logits);

void fused_bf16_topk_softmax_forward(
    torch::Tensor logits_bf16,
    torch::Tensor topk_weights,
    torch::Tensor topk_ids,
    int64_t top_k,
    bool renormalize);

}  // namespace moe
}  // namespace aiter
