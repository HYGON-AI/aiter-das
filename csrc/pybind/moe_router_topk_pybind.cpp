// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
//
// pybind surface for fused MoE Router + Top-8 Softmax (module_moe_router_topk).
#include "moe_router_topk.h"

#include <pybind11/pybind11.h>
#include <torch/extension.h>

namespace py = pybind11;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("fused_moe_router_topk_forward",
          &aiter::moe::fused_moe_router_topk_forward,
          "Fused MoE Router GEMM + Softmax + TopK (Split-K MMAC + BF16 logits rounding + Graph-safe).",
          py::arg("x"),
          py::arg("weight"),
          py::arg("topk_weights"),
          py::arg("topk_ids"),
          py::arg("ws_logits"),
          py::arg("ws_counters"),
          py::arg("top_k")             = 8,
          py::arg("renormalize")       = true,
          py::arg("bf16_round_logits") = true);

    m.def("fused_bf16_topk_softmax_forward",
          &aiter::moe::fused_bf16_topk_softmax_forward,
          "Direct BF16 [T, 256] Wave64 register-only Top-8 Softmax (zero cast, zero LDS, Graph-safe).",
          py::arg("logits_bf16"),
          py::arg("topk_weights"),
          py::arg("topk_ids"),
          py::arg("top_k")       = 8,
          py::arg("renormalize") = true);
}
