// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
//
// pybind surface for single-CTA fused EP route-mapping + MoE sorting (module_moe_map_sort).
#include "moe_map_sort.h"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

namespace py = pybind11;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("moe_map_and_sort_fwd",
          &aiter::moe::moe_map_and_sort_fwd,
          "Single-CTA fused EP route-mapping + histogram + prefix-sum + MoE sorting.",
          py::arg("topk_ids"),
          py::arg("topk_weights"),
          py::arg("expert_map"),
          py::arg("sorted_token_ids"),
          py::arg("sorted_weights"),
          py::arg("sorted_expert_ids"),
          py::arg("tokens_positions_per_expert"),
          py::arg("num_valid_ids"),
          py::arg("global_num_experts"),
          py::arg("local_num_experts"),
          py::arg("block_m") = 32);
}
