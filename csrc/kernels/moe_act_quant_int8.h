// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
//
// Fused SwiGLU (silu_and_mul) + per-token INT8 quantization (module_moe_act_quant_int8).
#pragma once

#include <torch/extension.h>

namespace aiter {
namespace moe {

void fused_silu_mul_per_token_quant_int8(
    const torch::Tensor& input,
    torch::Tensor& out_q,
    torch::Tensor& out_scale);

}  // namespace moe
}  // namespace aiter
