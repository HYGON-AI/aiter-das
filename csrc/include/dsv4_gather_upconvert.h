// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#pragma once

#include <torch/extension.h>

#include <cstdint>
#include <optional>

namespace aiter {

// Gather page-planar DSV4 FP8 (E4M3FN) NoPE + BF16 RoPE keys from an SWA cache
// (page_size=256) and an extra cache (page_size in {2, 64, 128, 256}),
// dequantize/upconvert NoPE using per-64-element UE8M0 scales into a compact
// BF16 output tensor, and write compact row indices.
//
// Alignment: swa_cache, extra_cache, and out data pointers (when non-empty)
// must be 16-byte aligned, and cache page strides (stride(0)) must be
// multiples of 16 bytes.
//
// reuse_group=1 disables reuse. For groups of 5 or 6, a valid SWA slot can
// reuse the leader's output at the same column (5) or at (col + member) % Ka
// (6). A hit writes only compact_indices. Extra rows are always independent.
//
// Lengths are clamped to [0, Ka] and [0, Kb] for gathering/indexing to avoid
// out-of-bounds reads or writes on out-of-contract GPU inputs.
//
// When out_lengths is provided (contiguous int32 [Q], non-overlapping with
// swa_lengths and extra_lengths), computes out_lengths[q] = swa_lengths[q] +
// extra_lengths[q] (raw unclamped two's-complement int32 sum) without an extra
// kernel launch (when Ka + Kb > 0).
void dsv4_gather_upconvert_compact_k_cache_paged(
    const torch::Tensor& swa_cache,
    const torch::Tensor& swa_indices,
    const torch::Tensor& swa_lengths,
    const torch::Tensor& extra_cache,
    const torch::Tensor& extra_indices,
    const torch::Tensor& extra_lengths,
    const torch::Tensor& out,
    const torch::Tensor& compact_indices,
    int64_t extra_page_size,
    int64_t reuse_group = 1,
    const std::optional<torch::Tensor>& out_lengths = std::nullopt);

}  // namespace aiter
