// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
//
// pybind surface for fused MTP GDN decode (module_gdn_conv_ssm_mtp).
#include "gdn_conv_ssm_mtp_decode.h"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

namespace py = pybind11;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("fused_gdn_conv_ssm_mtp_decode",
          &aiter::fla::fused_gdn_conv_ssm_mtp_decode,
          "Fused pure-HIP NT float4 MTP GDN decode (conv1d + SiLU + L2Norm + SSM + RMSNormGated).",
          py::arg("raw_qkv"),
          py::arg("conv_state"),
          py::arg("conv_weight"),
          py::arg("conv_bias"),
          py::arg("a"),
          py::arg("b"),
          py::arg("a_log"),
          py::arg("dt_bias"),
          py::arg("state_indices"),
          py::arg("cu_seqlens"),
          py::arg("num_accepted_tokens"),
          py::arg("ssm_state"),
          py::arg("output_gate"),
          py::arg("norm_weight"),
          py::arg("num_k_heads"),
          py::arg("num_v_heads"),
          py::arg("max_query_len")       = 4,
          py::arg("apply_silu")          = true,
          py::arg("use_sigmoid_gate")    = false,
          py::arg("scale")               = 0.0,
          py::arg("norm_eps")            = 1e-6,
          py::arg("out")                 = std::nullopt,
          py::arg("ws_q_norm")           = std::nullopt,
          py::arg("ws_k_norm")           = std::nullopt);
}
