// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
//
// Pure-HIP skinny BF16 LM Head GEMM & fused LM Head + Argmax (module_skinny_lm_head).
#pragma once

#include <torch/extension.h>
#include <cstdint>

namespace aiter {
namespace gemm {

void skinny_bf16_gemm(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    torch::Tensor& out,
    int64_t variant);

void skinny_bf16_gemm_argmax(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    torch::Tensor& part_vals,
    torch::Tensor& part_idxs,
    torch::Tensor& out_vals,
    torch::Tensor& out_idxs,
    int64_t valid_n,
    int64_t vocab_start,
    int64_t variant);

}  // namespace gemm
}  // namespace aiter
