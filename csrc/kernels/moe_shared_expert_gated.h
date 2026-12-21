// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
//
// Fused Shared Expert + Sigmoid Gate + Routed-Add (module_moe_shared_expert_gated).
#pragma once

#include <torch/extension.h>

namespace aiter {
namespace moe {

void fused_shared_expert_gated_forward(
    torch::Tensor x,
    torch::Tensor w_gate_up,
    torch::Tensor w_down,
    c10::optional<torch::Tensor> w_expert_gate,
    torch::Tensor out,
    torch::Tensor ws_h,
    torch::Tensor ws_gu,
    torch::Tensor ws_h_bf16,
    torch::Tensor ws_g,
    torch::Tensor ws_tile_cnt,
    torch::Tensor ws_barrier,
    torch::Tensor ws_d_gen);

void fused_silu_mul_bf16_forward(torch::Tensor gu, torch::Tensor out_h);

void fused_expert_gate_scale_forward(
    torch::Tensor x,
    torch::Tensor w_eg,
    torch::Tensor mlp,
    torch::Tensor out);

void fused_expert_gate_scale_add_forward(
    torch::Tensor x,
    torch::Tensor w_eg,
    torch::Tensor mlp,
    c10::optional<torch::Tensor> routed_out,
    torch::Tensor out);

}  // namespace moe
}  // namespace aiter
