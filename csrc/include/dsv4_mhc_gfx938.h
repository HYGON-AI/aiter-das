// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <torch/extension.h>
#include <optional>

namespace aiter {
namespace hc_boundary_v3 {
bool hc_boundary_partial_wave4_out(
    const std::optional<at::Tensor>& x, const at::Tensor& res,
    const std::optional<at::Tensor>& post, const std::optional<at::Tensor>& comb,
    const std::optional<at::Tensor>& pre, const at::Tensor& w,
    const std::optional<at::Tensor>& out, const std::optional<at::Tensor>& y,
    const at::Tensor& mix, const at::Tensor& sq);
void clear_mhc_packed_weight_cache();
bool refresh_mhc_packed_weight(const at::Tensor& weight);
}  // namespace hc_boundary_v3

namespace rms_int8_sinkhorn {
bool rmsnorm_int8_sinkhorn_out(
    const at::Tensor& x, const at::Tensor& weight, const at::Tensor& part_mix,
    const at::Tensor& part_sq, const at::Tensor& hc_scale, const at::Tensor& hc_base,
    const at::Tensor& out_norm, const at::Tensor& out_q, const at::Tensor& out_scale,
    const at::Tensor& pre, const at::Tensor& post, const at::Tensor& comb,
    double eps, double rms_eps, double hc_eps);
}  // namespace rms_int8_sinkhorn
}  // namespace aiter

#define DSV4_MHC_GFX938_PYBIND                                                                \
    m.def("hc_boundary_partial_wave4_out", &aiter::hc_boundary_v3::hc_boundary_partial_wave4_out, \
          py::arg("x"), py::arg("residual"), py::arg("post"), py::arg("comb"),                \
          py::arg("pre"), py::arg("weight"), py::arg("residual_out"), py::arg("y"),           \
          py::arg("part_mix"), py::arg("part_sq"));                                           \
    m.def("clear_mhc_packed_weight_cache", &aiter::hc_boundary_v3::clear_mhc_packed_weight_cache); \
    m.def("refresh_mhc_packed_weight", &aiter::hc_boundary_v3::refresh_mhc_packed_weight,         \
          py::arg("weight"));                                                               \
    m.def("rmsnorm_int8_sinkhorn_out", &aiter::rms_int8_sinkhorn::rmsnorm_int8_sinkhorn_out,   \
          py::arg("x"), py::arg("weight"), py::arg("part_mix"), py::arg("part_sq"),           \
          py::arg("hc_scale"), py::arg("hc_base"), py::arg("out_norm"), py::arg("out_q"),     \
          py::arg("out_scale"), py::arg("pre"), py::arg("post"), py::arg("comb"),             \
          py::arg("eps"), py::arg("rms_eps"), py::arg("hc_eps"))
