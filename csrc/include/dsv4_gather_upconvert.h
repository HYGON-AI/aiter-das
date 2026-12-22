// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Migrated from lightop/csrc/kernels/dsv4_gather_upconvert.cu (commit 391a6b76):
//   - Vectorized AMDGCN perm FP8(e4m3)->BF16 expansion (dsv4_expand_four_bf16)
//   - Zero-LDS Extra dedup in dsv4_gather_query_reuse_kernel
// Exposes the 6 DSV4 paged gather/upconvert entry points under namespace aiter.
#pragma once

#include <cstdint>
#include <torch/extension.h>

namespace aiter {

void dsv4_gather_upconvert_combined_k_cache_paged(
    const torch::Tensor& swa_cache, const torch::Tensor& swa_indices,
    const torch::Tensor& swa_lengths, const torch::Tensor& extra_cache,
    const torch::Tensor& extra_indices, const torch::Tensor& extra_lengths,
    const torch::Tensor& out, const torch::Tensor& compact,
    int64_t extra_page_size);

void dsv4_gather_upconvert_query_reuse_k_cache_paged(
    const torch::Tensor& swa_cache, const torch::Tensor& swa_indices,
    const torch::Tensor& swa_lengths, const torch::Tensor& extra_cache,
    const torch::Tensor& extra_indices, const torch::Tensor& extra_lengths,
    const torch::Tensor& out, const torch::Tensor& compact,
    int64_t extra_page_size, int64_t group);

void dsv4_gather_upconvert_k_cache_paged(
    const torch::Tensor& cache, const torch::Tensor& indices,
    const torch::Tensor& lengths, const torch::Tensor& dst,
    const torch::Tensor& compact, int64_t page_size);

void dsv4_gather_upconvert_dual_k_cache_paged(
    const torch::Tensor& swa_cache, const torch::Tensor& swa_indices,
    const torch::Tensor& swa_lengths, const torch::Tensor& swa_dst,
    const torch::Tensor& swa_compact, int64_t swa_page_size,
    const torch::Tensor& extra_cache, const torch::Tensor& extra_indices,
    const torch::Tensor& extra_lengths, const torch::Tensor& extra_dst,
    const torch::Tensor& extra_compact, int64_t extra_page_size);

void dsv4_gather_upconvert_dedup_k_cache_paged(
    const torch::Tensor& cache, const torch::Tensor& indices,
    const torch::Tensor& lengths, const torch::Tensor& dst,
    const torch::Tensor& compact, int64_t page_size,
    const torch::Tensor& owner_map, const torch::Tensor& epoch);

void dsv4_gather_upconvert_dual_dedup_k_cache_paged(
    const torch::Tensor& swa_cache, const torch::Tensor& swa_indices,
    const torch::Tensor& swa_lengths, const torch::Tensor& swa_dst,
    const torch::Tensor& swa_compact, int64_t swa_page_size,
    const torch::Tensor& swa_owner_map, const torch::Tensor& swa_epoch,
    const torch::Tensor& extra_cache, const torch::Tensor& extra_indices,
    const torch::Tensor& extra_lengths, const torch::Tensor& extra_dst,
    const torch::Tensor& extra_compact, int64_t extra_page_size,
    const torch::Tensor& extra_owner_map, const torch::Tensor& extra_epoch);

} // namespace aiter
