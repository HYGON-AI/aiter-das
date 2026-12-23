// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
//
// pybind surface for fused Shared Expert + Sigmoid Gate + Routed-Add (module_moe_shared_expert_gated).
#include "moe_shared_expert_gated.h"

#include <pybind11/pybind11.h>
#include <torch/extension.h>

namespace py = pybind11;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("fused_shared_expert_gated_forward",
          &aiter::moe::fused_shared_expert_gated_forward,
          "Fused Shared Expert (Single-Launch GEMV + GPU d_gen Graph-safe).");
    m.def("fused_silu_mul_bf16_forward",
          &aiter::moe::fused_silu_mul_bf16_forward,
          "Fused BF16 SwiGLU activation.");
    m.def("fused_expert_gate_scale_forward",
          &aiter::moe::fused_expert_gate_scale_forward,
          "Fused sigmoid(x @ w_eg^T) * mlp.");
    m.def("fused_expert_gate_scale_add_forward",
          &aiter::moe::fused_expert_gate_scale_add_forward,
          "Fused sigmoid(x @ w_eg^T) * mlp (+ optional routed_out) in 1 coalesced 128-bit HIP sweep.");
}
