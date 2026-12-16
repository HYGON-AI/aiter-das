// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
//
// pybind surface for pure-HIP Masked MoE Sum (module_masked_moe_sum).
#include "masked_moe_sum.h"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

namespace py = pybind11;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("masked_moe_sum",
          &aiter::moe::masked_moe_sum,
          "Pure-HIP Masked MoE Sum skipping remote/invalid EP routes (BF16/FP16, H % 8 == 0).",
          py::arg("input"),
          py::arg("topk_ids"),
          py::arg("expert_map"),
          py::arg("output"),
          py::arg("global_num_experts"));
}
