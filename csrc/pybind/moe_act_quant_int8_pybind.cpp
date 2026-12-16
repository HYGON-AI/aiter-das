// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
//
// pybind surface for fused SwiGLU + per-token INT8 quantization (module_moe_act_quant_int8).
#include "moe_act_quant_int8.h"

#include <pybind11/pybind11.h>
#include <torch/extension.h>

namespace py = pybind11;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("fused_silu_mul_per_token_quant_int8",
          &aiter::moe::fused_silu_mul_per_token_quant_int8,
          "Fused BF16 SwiGLU (silu_and_mul) + per-token INT8 quantization (16B uint4 vectorized).",
          py::arg("input"),
          py::arg("out_q"),
          py::arg("out_scale"));
}
