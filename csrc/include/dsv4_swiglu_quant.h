// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <torch/extension.h>
#include <optional>

namespace aiter {
void fuse_silu_mul_clamp_quant(
    torch::Tensor& input,
    torch::Tensor& output,
    torch::Tensor& scales,
    double limit,
    bool use_gelu,
    const std::optional<torch::Tensor>& smooth_scale,
    const std::optional<torch::Tensor>& num_local_tokens_tensor,
    int64_t expect_m,
    bool round_silu);

void fuse_silu_mul_clamp_quant_ep(
    torch::Tensor& input,
    torch::Tensor& output,
    torch::Tensor& scales,
    double limit,
    const torch::Tensor& mask_m,
    int64_t expect_m,
    bool use_gelu,
    const std::optional<torch::Tensor>& smooth_scale,
    bool round_silu,
    bool prefill_fast);
}  // namespace aiter

#define DSV4_SWIGLU_QUANT_PYBIND                                                              \
    m.def("fuse_silu_mul_clamp_quant", &aiter::fuse_silu_mul_clamp_quant,                     \
          py::arg("input"), py::arg("output"), py::arg("scales"), py::arg("limit"),           \
          py::arg("use_gelu") = false, py::arg("smooth_scale") = py::none(),                  \
          py::arg("num_local_tokens_tensor") = py::none(), py::arg("expect_m") = -1,          \
          py::arg("round_silu") = true);                                                      \
    m.def("fuse_silu_mul_clamp_quant_ep", &aiter::fuse_silu_mul_clamp_quant_ep,               \
          py::arg("input"), py::arg("output"), py::arg("scales"), py::arg("limit"),           \
          py::arg("mask_m"), py::arg("expect_m") = -1, py::arg("use_gelu") = false,           \
          py::arg("smooth_scale") = py::none(), py::arg("round_silu") = true,                 \
          py::arg("prefill_fast") = false)
