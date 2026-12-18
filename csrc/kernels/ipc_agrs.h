// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
//
// Pure-HIP Graph-capturable 2-GPU HSW IPC AllGatherv & ReduceScatterv (module_ipc_agrs).
#pragma once

#include <torch/extension.h>
#include <cstdint>
#include <tuple>
#include <vector>

namespace aiter {
namespace comm {

// Allocate `nbytes` uncached IPC-exportable device memory, zero-initialized.
// Writes the 64-byte hipIpcMemHandle_t into `handle_out` (CPU uint8[64]) and returns device ptr.
int64_t ipc_alloc_uncached(int64_t nbytes, torch::Tensor& handle_out);

// Open a 64-byte peer IPC handle from `handle_in` (CPU uint8[64]) and return mapped device ptr.
int64_t ipc_open_handle(const torch::Tensor& handle_in);

void ipc_close_handle(int64_t ptr);
void ipc_free_uncached(int64_t ptr);

void ipc_all_gather_2gpu(
    const std::vector<torch::Tensor>& inputs,
    const std::vector<torch::Tensor>& outputs,
    int64_t data_buf0,
    int64_t data_buf1,
    int64_t flag_buf0,
    int64_t flag_buf1,
    torch::Tensor& call_cnts,
    int64_t s0,
    int64_t s1,
    int64_t slot_bytes,
    int64_t region_bytes,
    int64_t rank,
    int64_t nblocks);

void ipc_reduce_scatter_bf16_2gpu(
    const torch::Tensor& input,
    torch::Tensor& output,
    int64_t data_buf0,
    int64_t data_buf1,
    int64_t flag_buf0,
    int64_t flag_buf1,
    torch::Tensor& call_cnts,
    int64_t s0,
    int64_t s1,
    int64_t slot_bytes,
    int64_t region_bytes,
    int64_t rank,
    int64_t nblocks);

void ipc_masked_moe_sum_rs_bf16_2gpu(
    const torch::Tensor& second,
    const torch::Tensor& topk_ids,
    const c10::optional<torch::Tensor>& expert_map,
    torch::Tensor& output,
    int64_t data_buf0,
    int64_t data_buf1,
    int64_t flag_buf0,
    int64_t flag_buf1,
    torch::Tensor& call_cnts,
    int64_t s0,
    int64_t s1,
    int64_t global_num_experts,
    int64_t slot_bytes,
    int64_t region_bytes,
    int64_t rank,
    int64_t nblocks);

void ipc_quant_ag_2gpu(
    const torch::Tensor& in_bf16,
    const torch::Tensor& in_w,
    const torch::Tensor& in_ids,
    torch::Tensor& out_q,
    torch::Tensor& out_scale,
    torch::Tensor& out_w,
    torch::Tensor& out_ids,
    int64_t data_buf0,
    int64_t data_buf1,
    int64_t flag_buf0,
    int64_t flag_buf1,
    torch::Tensor& call_cnts,
    int64_t s0,
    int64_t s1,
    int64_t slot_bytes,
    int64_t region_bytes,
    int64_t rank,
    int64_t nblocks);

}  // namespace comm
}  // namespace aiter
