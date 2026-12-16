// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
//
// Fused MTP GDN decode (causal_conv1d_update + SiLU + L2Norm + NT float4 SSM +
// RMSNormGated) native entry point (module_gdn_conv_ssm_mtp).
#pragma once

#include <torch/extension.h>

#include <cstdint>
#include <optional>

namespace aiter {
namespace fla {

torch::Tensor fused_gdn_conv_ssm_mtp_decode(
    const torch::Tensor& raw_qkv,
    torch::Tensor& conv_state,
    const torch::Tensor& conv_weight,
    const std::optional<torch::Tensor>& conv_bias,
    const torch::Tensor& a,
    const torch::Tensor& b,
    const torch::Tensor& a_log,
    const std::optional<torch::Tensor>& dt_bias,
    const torch::Tensor& state_indices,
    const torch::Tensor& cu_seqlens,
    const std::optional<torch::Tensor>& num_accepted_tokens,
    torch::Tensor& ssm_state,
    const torch::Tensor& output_gate,
    const torch::Tensor& norm_weight,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t max_query_len,
    bool apply_silu,
    bool use_sigmoid_gate,
    double scale,
    double norm_eps,
    const std::optional<torch::Tensor>& out,
    const std::optional<torch::Tensor>& ws_q_norm,
    const std::optional<torch::Tensor>& ws_k_norm);

}  // namespace fla
}  // namespace aiter
