// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#include "dsv4_gather_upconvert.h"

#include <pybind11/pybind11.h>
#include <torch/extension.h>

namespace py = pybind11;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("dsv4_gather_upconvert_combined_k_cache_paged",
          &aiter::dsv4_gather_upconvert_combined_k_cache_paged);
    m.def("dsv4_gather_upconvert_query_reuse_k_cache_paged",
          &aiter::dsv4_gather_upconvert_query_reuse_k_cache_paged);
    m.def("dsv4_gather_upconvert_k_cache_paged",
          &aiter::dsv4_gather_upconvert_k_cache_paged,
          py::arg("cache"), py::arg("indices"), py::arg("lengths"),
          py::arg("dst"), py::arg("compact"), py::arg("page_size"));
    m.def("dsv4_gather_upconvert_dual_k_cache_paged",
          &aiter::dsv4_gather_upconvert_dual_k_cache_paged,
          py::arg("swa_cache"), py::arg("swa_indices"), py::arg("swa_lengths"),
          py::arg("swa_dst"), py::arg("swa_compact"), py::arg("swa_page_size"),
          py::arg("extra_cache"), py::arg("extra_indices"), py::arg("extra_lengths"),
          py::arg("extra_dst"), py::arg("extra_compact"), py::arg("extra_page_size"));
    m.def("dsv4_gather_upconvert_dedup_k_cache_paged",
          &aiter::dsv4_gather_upconvert_dedup_k_cache_paged,
          py::arg("cache"), py::arg("indices"), py::arg("lengths"),
          py::arg("dst"), py::arg("compact"), py::arg("page_size"),
          py::arg("owner_map"), py::arg("epoch"));
    m.def("dsv4_gather_upconvert_dual_dedup_k_cache_paged",
          &aiter::dsv4_gather_upconvert_dual_dedup_k_cache_paged,
          py::arg("swa_cache"), py::arg("swa_indices"), py::arg("swa_lengths"),
          py::arg("swa_dst"), py::arg("swa_compact"), py::arg("swa_page_size"),
          py::arg("swa_owner_map"), py::arg("swa_epoch"),
          py::arg("extra_cache"), py::arg("extra_indices"), py::arg("extra_lengths"),
          py::arg("extra_dst"), py::arg("extra_compact"), py::arg("extra_page_size"),
          py::arg("extra_owner_map"), py::arg("extra_epoch"));
}
