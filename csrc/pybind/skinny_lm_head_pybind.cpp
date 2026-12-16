// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
//
// pybind surface for skinny BF16 LM Head GEMM & fused Argmax (module_skinny_lm_head).
#include "skinny_lm_head.h"

#include <pybind11/pybind11.h>
#include <torch/extension.h>

namespace py = pybind11;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("skinny_bf16_gemm",
          &aiter::gemm::skinny_bf16_gemm,
          "Pure-HIP BK=128 MMAC skinny BF16 GEMM (X[M, K] @ W[N, K]^T -> Out[M, N]).",
          py::arg("x"),
          py::arg("weight"),
          py::arg("out"),
          py::arg("variant") = 0);

    m.def("skinny_bf16_gemm_argmax",
          &aiter::gemm::skinny_bf16_gemm_argmax,
          "Pure-HIP BK=128 MMAC fused BF16 LM Head + Argmax (zero [M, N] logit HBM writes).",
          py::arg("x"),
          py::arg("weight"),
          py::arg("part_vals"),
          py::arg("part_idxs"),
          py::arg("out_vals"),
          py::arg("out_idxs"),
          py::arg("valid_n"),
          py::arg("vocab_start") = 0,
          py::arg("variant") = 0);
}
