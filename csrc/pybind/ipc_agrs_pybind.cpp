// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
//
// pybind surface for 2-GPU HSW IPC AllGatherv & ReduceScatterv (module_ipc_agrs).
#include "ipc_agrs.h"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

namespace py = pybind11;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("ipc_alloc_uncached",
          &aiter::comm::ipc_alloc_uncached,
          "Allocate uncached IPC device memory, write 64B handle into handle_out, return ptr.",
          py::arg("nbytes"),
          py::arg("handle_out"));

    m.def("ipc_open_handle",
          &aiter::comm::ipc_open_handle,
          "Open a 64-byte peer hipIpcMemHandle_t from CPU uint8[64] tensor and return mapped ptr.",
          py::arg("handle_in"));

    m.def("ipc_close_handle",
          &aiter::comm::ipc_close_handle,
          "Close a peer-mapped IPC memory handle.",
          py::arg("ptr"));

    m.def("ipc_free_uncached",
          &aiter::comm::ipc_free_uncached,
          "Free uncached IPC memory allocated by ipc_alloc_uncached.",
          py::arg("ptr"));

    m.def("ipc_all_gather_2gpu",
          &aiter::comm::ipc_all_gather_2gpu,
          "Graph-capturable 2-GPU HSW IPC AllGatherv for 1..4 tensors along dim 0.",
          py::arg("inputs"),
          py::arg("outputs"),
          py::arg("data_buf0"),
          py::arg("data_buf1"),
          py::arg("flag_buf0"),
          py::arg("flag_buf1"),
          py::arg("call_cnts"),
          py::arg("s0"),
          py::arg("s1"),
          py::arg("slot_bytes"),
          py::arg("region_bytes"),
          py::arg("rank"),
          py::arg("nblocks") = 32);

    m.def("ipc_reduce_scatter_bf16_2gpu",
          &aiter::comm::ipc_reduce_scatter_bf16_2gpu,
          "Graph-capturable 2-GPU HSW IPC BF16 ReduceScatterv along dim 0.",
          py::arg("input"),
          py::arg("output"),
          py::arg("data_buf0"),
          py::arg("data_buf1"),
          py::arg("flag_buf0"),
          py::arg("flag_buf1"),
          py::arg("call_cnts"),
          py::arg("s0"),
          py::arg("s1"),
          py::arg("slot_bytes"),
          py::arg("region_bytes"),
          py::arg("rank"),
          py::arg("nblocks") = 32);

    m.def("ipc_masked_moe_sum_rs_bf16_2gpu",
          &aiter::comm::ipc_masked_moe_sum_rs_bf16_2gpu,
          "Fused masked_moe_sum + 2-GPU HSW IPC BF16 ReduceScatterv (H=2048).",
          py::arg("second"),
          py::arg("topk_ids"),
          py::arg("expert_map"),
          py::arg("output"),
          py::arg("data_buf0"),
          py::arg("data_buf1"),
          py::arg("flag_buf0"),
          py::arg("flag_buf1"),
          py::arg("call_cnts"),
          py::arg("s0"),
          py::arg("s1"),
          py::arg("global_num_experts"),
          py::arg("slot_bytes"),
          py::arg("region_bytes"),
          py::arg("rank"),
          py::arg("nblocks") = 32);

    m.def("ipc_quant_ag_2gpu",
          &aiter::comm::ipc_quant_ag_2gpu,
          "Fused per-token INT8 quantization + 2-GPU HSW IPC AllGatherv (H=2048).",
          py::arg("in_bf16"),
          py::arg("in_w"),
          py::arg("in_ids"),
          py::arg("out_q"),
          py::arg("out_scale"),
          py::arg("out_w"),
          py::arg("out_ids"),
          py::arg("data_buf0"),
          py::arg("data_buf1"),
          py::arg("flag_buf0"),
          py::arg("flag_buf1"),
          py::arg("call_cnts"),
          py::arg("s0"),
          py::arg("s1"),
          py::arg("slot_bytes"),
          py::arg("region_bytes"),
          py::arg("rank"),
          py::arg("nblocks") = 32);
}
