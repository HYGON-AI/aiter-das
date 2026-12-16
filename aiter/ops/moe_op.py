# Copyright (c) 2024, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
import torch
from torch import Tensor
from typing import Optional,List
from ..jit.core import (
    compile_ops,
)
from .enum import ActivationType, Enum, QuantType


@compile_ops("module_cpp_api")
def topk_softmax(
    topk_weights: Tensor,
    topk_indices: Tensor,
    token_expert_indices: Tensor,
    gating_output: Tensor,
    need_renorm: bool,
) -> None: ...


@compile_ops("module_moe_utils")
def moe_sum(input: Tensor, output: Tensor) -> None:
    """Sum input [tokens, topk, hidden] into output [tokens, hidden].

    Input/output have the same dtype and HIP device. Native topk=2/4/5/6/8
    kernels require contiguous tensors and accumulate in the input dtype;
    other topk values use torch.sum (a strided FP32-accumulating HIP kernel on
    gfx946 for FP16/BF16/FP32).
    Native gfx946 launches select the multi-die path from runtime HIP topology.
    Work uses the current stream; empty output is a no-op.
    """
    ...

@compile_ops("module_moe_sum")
def asm_moe_sum(input: Tensor, output: Tensor, sorted_ids: Tensor)->None: ...

@compile_ops("module_moe_utils")
def sgl_moe_align_block_size(topk_ids: Tensor, num_experts: int,
                             block_size: int, sorted_token_ids: Tensor,
                             experts_ids: Tensor,
                             num_tokens_post_pad: Tensor) -> None: ...

@compile_ops("module_moe_utils")
def moe_align_block_size(
    topk_ids: Tensor,
    num_experts: int,
    block_size: int,
    sorted_token_ids: Tensor,
    experts_ids: Tensor,
    num_tokens_post_pad: Tensor,
) -> None: ...


@compile_ops("module_moe_utils")
def ep_scatter(
    aq: Tensor,                      # [M, H] int8, per-token quantized
    aq_scale: Tensor,                # [M] or [M, 1] fp32
    topk_ids: Tensor,                # [M, K] int32/int64, 1 <= K <= 30
    expert_map: Optional[Tensor],    # int32, -1 = dropped (None for TP)
    expert_num_tokens: Tensor,       # [E] int32 counts (in) / offsets (out)
    aq_out: Tensor,                  # [M_sum, H] int8
    aq_scale_out: Tensor,            # [M_sum, 1] fp32
    m_indices: Tensor,               # [M_sum] int32, padding rows = -1
    inv_perm: Tensor,                # [M, K] int32, invalid = -1
    local_num_experts: int,
    alignment: int,
) -> None: ...


@compile_ops("module_moe_utils")
def ep_gather(
    a: Tensor,                       # [M_sum, H] fp16/bf16/fp32
    topk_ids: Tensor,                # [M, K] int32/int64, 1 <= K <= 30
    topk_weights: Tensor,            # [M, K] fp32
    inv_perm: Tensor,                # [M, K] int32
    expert_map: Optional[Tensor],
    output: Tensor,                  # [M, H]
) -> None: ...


@compile_ops("module_moe_utils")
def ep_build_m_indices(
    topk_ids: Tensor,                # [M, K] int32/int64
    m_indices: Tensor,               # [M_sum] int32
    local_num_experts: int,
    alignment: int,
) -> None: ...


@compile_ops("module_moe_utils")
def ep_fused_quant_scatter(
    input: Tensor,                   # [M, H] fp16/bf16
    topk_ids: Tensor,                # [M, K] int32/int64, 1 <= K <= 30
    expert_map: Optional[Tensor],
    expert_num_tokens: Tensor,       # [E] int32 counts (in) / offsets (out)
    aq_out: Tensor,                  # [M_sum, H] int8
    aq_scale_out: Tensor,            # [M_sum, 1] fp32
    m_indices: Tensor,
    inv_perm: Tensor,
    local_num_experts: int,
    alignment: int,
) -> None: ...


@compile_ops("module_moe_utils")
def ep_fused_fp8_quant_scatter(
    input: Tensor,                   # [M, H] fp16/bf16
    topk_ids: Tensor,                # [M, K] int32/int64, 1 <= K <= 30
    expert_map: Optional[Tensor],
    expert_num_tokens: Tensor,       # [E] int32 counts (in) / offsets (out)
    aq_out: Tensor,                  # [M_sum, H] fp8 bytes
    aq_scale_out: Tensor,            # [M_sum, 1] fp32
    m_indices: Tensor,
    inv_perm: Tensor,
    local_num_experts: int,
    alignment: int,
    fp8type: int,                    # 0 = e4m3, 1 = e5m2
    fill_padded_m_indices: bool,
) -> None: ...


@compile_ops("module_moe_utils")
def ep_fused_smooth_quant_scatter(
    input: Tensor,                   # [M, H] fp16/bf16
    topk_ids: Tensor,                # [M, K] int32/int64, 1 <= K <= 30
    expert_map: Optional[Tensor],
    expert_offsets: Tensor,          # [E] int32 start offsets (pre-scanned)
    smooth_scale: Tensor,            # [E, H] fp32
    aq_out: Tensor,                  # [M_sum, H] int8
    aq_scale_out: Tensor,            # [M_sum, 1] fp32
    m_indices: Tensor,
    inv_perm: Tensor,
    local_num_experts: int,
    alignment: int,
) -> None: ...


@compile_ops("module_moe_asm")
def asm_fmoe_stage1(
    out: Tensor,
    input: Tensor,
    gate: Tensor,
    down: Tensor,
    sorted_token_ids: Tensor,
    sorted_weights: Tensor,
    sorted_expert_ids: Tensor,
    num_valid_ids: Tensor,
    top_k: int,
    scale_a: Optional[torch.Tensor] = None,
    scale_b: Optional[torch.Tensor] = None,
    zero_points: Optional[torch.Tensor] = None,
    mode: Optional[int] = 0,
    solidx: Optional[int] = 0,
    block_size: Optional[int] = 16,
    persist_groups: Optional[int] = 0,
) -> None: ...

@compile_ops("module_moe_asm")
def asm_fmoe_stage2(
    out: Tensor,
    input: Tensor,
    gate: Tensor,
    down: Tensor,
    sorted_token_ids: Tensor,
    sorted_weights: Tensor,
    sorted_expert_ids: Tensor,
    num_valid_ids: Tensor,
    top_k: int,
    scale_a: Optional[torch.Tensor] = None,
    scale_b: Optional[torch.Tensor] = None,
    zero_points: Optional[torch.Tensor] = None,
    mode: Optional[int] = 0,
    solidx: Optional[int] = 0,
    block_size: Optional[int] = 16,
    persist_groups: Optional[int] = 0,
)-> None: ...

@compile_ops("module_moe_asm")
def asm_fmoe_a8(
    out: Tensor,
    input: Tensor,
    gate: Tensor,
    down: Tensor,
    sorted_token_ids: Tensor,
    sorted_weights: Tensor,
    sorted_expert_ids: Tensor,
    num_valid_ids: Tensor,
    top_k: int,
    scale_a: Optional[torch.Tensor] = None,
    scale_b: Optional[torch.Tensor] = None,
    zero_points: Optional[torch.Tensor] = None,
    mode: Optional[int] = 0,
    solidx: Optional[int] = 0,
    out_type:Optional[int] = 0,
    persist_groups:Optional[int] = 0,
    use_shuffle:Optional[int] = 0,
)-> None: ...

@compile_ops("module_moe_asm")
def asm_moe_get_solutions(
    hidden_states: Tensor,
    w1: Tensor,
    w2: Tensor,
    topk_weights: Tensor,
    topk_ids: Tensor,
    use_int8_w8a16: Optional[bool] = False,
    use_int4_w4a16: Optional[bool] = False,
    use_int8_w8a8: Optional[bool] = False,
    use_int4_w4a8: Optional[bool] = False,
    use_fp8_w8a8: Optional[bool] = False,
    per_channel_quant: Optional[bool] = False,
    w1_zp: Optional[Tensor] = None,
    w2_zp: Optional[Tensor] = None,
    w1_scale: Optional[Tensor] = None,
    w2_scale: Optional[Tensor] = None,
    a1_scale: Optional[Tensor] = None,
    a2_scale: Optional[Tensor] = None,
    block_shape_n: Optional[int] = 0,
    block_shape_k: Optional[int] = 0,
    block_m: Optional[int] = 32,
    expert_mask: Optional[Tensor] = None,
) -> list[str]: ...

# @compile_ops("module_moe_asm")
# def fmoe(
#     out: Tensor,
#     input: Tensor,
#     gate: Tensor,
#     down: Tensor,
#     sorted_token_ids: Tensor,
#     sorted_weights: Tensor,
#     sorted_expert_ids: Tensor,
#     num_valid_ids: Tensor,
#     topk: int,
# ): ...


# @compile_ops("module_moe_asm")
# def fmoe_int8_g1u0(
#     out: Tensor,
#     input: Tensor,
#     gate: Tensor,
#     down: Tensor,
#     sorted_token_ids: Tensor,
#     sorted_weights: Tensor,
#     sorted_expert_ids: Tensor,
#     num_valid_ids: Tensor,
#     topk: int,
#     input_scale: Tensor,
#     fc1_scale: Tensor,
#     fc2_scale: Tensor,
#     fc2_smooth_scale: Tensor,
#     activation: Optional[Enum] = ActivationType.Silu,
# ): ...


# @compile_ops("module_moe_asm")
# def fmoe_g1u1(
#     out: Tensor,
#     input: Tensor,
#     gate: Tensor,
#     down: Tensor,
#     sorted_token_ids: Tensor,
#     sorted_weights: Tensor,
#     sorted_expert_ids: Tensor,
#     num_valid_ids: Tensor,
#     topk: int,
#     input_scale: Tensor,
#     fc1_scale: Tensor,
#     fc2_scale: Tensor,
#     fc2_smooth_scale: Optional[Tensor] = None,
#     activation: Optional[Enum] = ActivationType.Silu,
# ): ...


# @compile_ops("module_moe_asm")
# def fmoe_g1u1_tkw1(
#     out: Tensor,
#     input: Tensor,
#     gate: Tensor,
#     down: Tensor,
#     sorted_token_ids: Tensor,
#     sorted_weights: Tensor,
#     sorted_expert_ids: Tensor,
#     num_valid_ids: Tensor,
#     topk: int,
#     input_scale: Tensor,
#     fc1_scale: Tensor,
#     fc2_scale: Tensor,
#     fc2_smooth_scale: Optional[Tensor] = None,
#     activation: Optional[Enum] = ActivationType.Silu,
# ): ...


# @compile_ops("module_moe_asm")
# def fmoe_int8_g1u0_a16(
#     out: Tensor,
#     input: Tensor,  # bf16
#     gate: Tensor,
#     down: Tensor,
#     sorted_token_ids: Tensor,
#     sorted_weights: Tensor,
#     sorted_expert_ids: Tensor,
#     num_valid_ids: Tensor,
#     topk: int,
#     fc1_scale: Tensor,
#     fc2_scale: Tensor,
#     fc1_smooth_scale: Tensor,
#     fc2_smooth_scale: Tensor,
# ): ...


# @compile_ops("module_moe_asm")
# def fmoe_g1u1_a16(
#     out: Tensor,
#     input: Tensor,  # bf16
#     gate: Tensor,
#     down: Tensor,
#     sorted_token_ids: Tensor,
#     sorted_weights: Tensor,
#     sorted_expert_ids: Tensor,
#     num_valid_ids: Tensor,
#     topk: int,
#     fc1_scale: Tensor,
#     fc2_scale: Tensor,
#     fc1_smooth_scale: Tensor,
#     fc2_smooth_scale: Tensor,
# ): ...


# @compile_ops("module_moe_asm")
# def fmoe_fp8_blockscale_g1u1(
#     out: Tensor,
#     input: Tensor,
#     gate: Tensor,
#     down: Tensor,
#     sorted_token_ids: Tensor,
#     sorted_weights: Tensor,
#     sorted_expert_ids: Tensor,
#     num_valid_ids: Tensor,
#     topk: int,
#     input_scale: Tensor,
#     fc1_scale: Tensor,
#     fc2_scale: Tensor,
#     fc_scale_blkn: int = 128,
#     fc_scale_blkk: int = 128,
#     fc2_smooth_scale: Optional[Tensor] = None,
#     activation: ActivationType = ActivationType.Silu,
# ): ...


# @compile_ops("module_moe_asm")
# def moe_stage1_g1u1(
#     input: torch.Tensor,
#     w1: torch.Tensor,
#     w2: torch.Tensor,
#     sorted_token_ids: torch.Tensor,
#     sorted_expert_ids: torch.Tensor,
#     num_valid_ids: torch.Tensor,
#     out: torch.Tensor,
#     inter_dim: int,
#     kernelName: str,
#     block_m: int,
#     ksplit: int = 0,
#     activation: ActivationType = ActivationType.Silu,
#     quant_type: QuantType = QuantType.No,
#     a1_scale: Optional[torch.Tensor] = None,
#     w1_scale: Optional[torch.Tensor] = None,
#     sorted_weights: Optional[torch.Tensor] = None,
# ) -> None: ...


@compile_ops("module_moe")
def ck_moe(
    hidden_states: Tensor,
    w1: Tensor,
    w2: Tensor,
    topk_weights: Tensor,
    topk_ids: Tensor,
    use_int8_w8a16: Optional[bool] = False,
    use_int4_w4a16: Optional[bool] = False,
    use_int8_w8a8_block: Optional[bool] = False,
    use_int4_w4a8_block: Optional[bool] = False,
    w1_zp: Optional[Tensor] = None,
    w2_zp: Optional[Tensor] = None,
    w1_scale: Optional[Tensor] = None,
    w2_scale: Optional[Tensor] = None,
    a1_scale: Optional[Tensor] = None,
    a2_scale: Optional[Tensor] = None,
    block_shape_n: Optional[int] = 0,
    block_shape_k: Optional[int] = 0,
    block_m: Optional[int] = 32,
    solution_id: Optional[int] = 0,
    expert_mask: Optional[Tensor] = None,
    activation: Enum = 0,
)-> torch.Tensor: ...

@compile_ops("module_moe")
def ck_shuffle_moe(
    hidden_states: Tensor,
    w1: Tensor,
    w2: Tensor,
    topk_weights: Tensor,
    topk_ids: Tensor,
    use_int8_w8a16: Optional[bool] = False,
    use_int4_w4a16: Optional[bool] = False,
    use_int8_w8a8_block: Optional[bool] = False,
    use_int4_w4a8_block: Optional[bool] = False,
    w1_zp: Optional[Tensor] = None,
    w2_zp: Optional[Tensor] = None,
    w1_scale: Optional[Tensor] = None,
    w2_scale: Optional[Tensor] = None,
    a1_scale: Optional[Tensor] = None,
    a2_scale: Optional[Tensor] = None,
    block_shape_n: Optional[int] = 0,
    block_shape_k: Optional[int] = 0,
    block_m: Optional[int] = 32,
    solution_id: Optional[int] = 0,
    expert_mask: Optional[Tensor] = None,
    activation: Enum = 0,
)-> torch.Tensor: ...

@compile_ops("module_moe")
def ck_moe_get_solutions(
    hidden_states: Tensor,
    w1: Tensor,
    w2: Tensor,
    topk_weights: Tensor,
    topk_ids: Tensor,
    use_int8_w8a16: Optional[bool] = False,
    use_int4_w4a16: Optional[bool] = False,
    use_int8_w8a8_block: Optional[bool] = False,
    use_int4_w4a8_block: Optional[bool] = False,
    w1_zp: Optional[Tensor] = None,
    w2_zp: Optional[Tensor] = None,
    w1_scale: Optional[Tensor] = None,
    w2_scale: Optional[Tensor] = None,
    a1_scale: Optional[Tensor] = None,
    a2_scale: Optional[Tensor] = None,
    block_shape_n: Optional[int] = 0,
    block_shape_k: Optional[int] = 0,
    block_m: Optional[int] = 32,
    expert_mask: Optional[Tensor] = None,
) -> list[int]: ...

@compile_ops("module_moe")
def ck_moe_stage_1(
    hidden_states: Tensor,
    w1: Tensor,
    w2: Tensor,
    sorted_token_ids: Tensor,
    sorted_expert_ids: Tensor,
    tokens_positions_per_expert: Tensor,
    num_valid_ids: Tensor,
    out: Tensor,
    topk: int,
    use_int8_w8a8_block: Optional[bool] = False,
    use_fp8_w8a8_block: Optional[bool] = False,
    w1_scale: Optional[Tensor] = None,
    a1_scale: Optional[Tensor] = None,
    block_shape_n: Optional[int] = 0,
    block_shape_k: Optional[int] = 0,
    block_m: Optional[int] = 32,
    sorted_weights: Optional[Tensor] = None,
    act_op: Optional[int] = 0,
)->None: ...


@compile_ops("module_moe")
def ck_moe_stage_2(
    inter_states: Tensor,      # the output of stage 1
    w1: Tensor,
    w2: Tensor,
    sorted_token_ids: Tensor,
    sorted_expert_ids: Tensor,
    tokens_positions_per_expert: Tensor,
    num_valid_ids: Tensor,
    out: Tensor,
    topk: int,
    use_int8_w8a8_block: Optional[bool] = False,
    use_fp8_w8a8_block: Optional[bool] = False,
    w2_scale: Optional[Tensor] = None,
    a2_scale: Optional[Tensor] = None,
    block_shape_n: Optional[int] = 0,
    block_shape_k: Optional[int] = 0,
    block_m: Optional[int] = 32,
    sorted_weights: Optional[Tensor] = None,
)->None: ...

@compile_ops("module_moe")
def ck_moe_per_token_quant(
    input: Tensor,
    out_quant: Tensor,
    out_scale: Tensor,
)->None: ...

# @compile_ops("module_moe_ck2stages")
# def ck_moe_stage1(
#     hidden_states: Tensor,
#     w1: Tensor,
#     w2: Tensor,
#     sorted_token_ids: Tensor,
#     sorted_expert_ids: Tensor,
#     num_valid_ids: Tensor,
#     out: Tensor,
#     topk: int,
#     w1_scale: Optional[Tensor] = None,
#     a1_scale: Optional[Tensor] = None,
#     block_m: Optional[int] = 32,
#     sorted_weights: Optional[Tensor] = None,
#     act_op: Optional[int] = 0,
# ): ...


# @compile_ops("module_moe_ck2stages")
# def ck_moe_stage2(
#     inter_states: Tensor,
#     w1: Tensor,
#     w2: Tensor,
#     sorted_token_ids: Tensor,
#     sorted_expert_ids: Tensor,
#     num_valid_ids: Tensor,
#     out: Tensor,
#     topk: int,
#     w2_scale: Optional[Tensor] = None,
#     a2_scale: Optional[Tensor] = None,
#     block_m: Optional[int] = 32,
#     sorted_weights: Optional[Tensor] = None,
# ): ...


@compile_ops("module_moe_router_topk", fc_name="fused_bf16_topk_softmax_forward")
def _fused_bf16_topk_softmax_forward(
    logits_bf16: Tensor,
    topk_weights: Tensor,
    topk_ids: Tensor,
    top_k: int = 8,
    renormalize: bool = True,
) -> None: ...


@compile_ops("module_moe_router_topk", fc_name="fused_moe_router_topk_forward")
def _fused_moe_router_topk_forward(
    x: Tensor,
    weight: Tensor,
    topk_weights: Tensor,
    topk_ids: Tensor,
    ws_logits: Tensor,
    ws_counters: Tensor,
    top_k: int = 8,
    renormalize: bool = True,
    bf16_round_logits: bool = True,
) -> None: ...


_ROUTER_TOPK_WS_CACHE: dict[tuple[int, int], tuple[Tensor, Tensor]] = {}


def _get_router_topk_ws(device: torch.device, T: int, E: int) -> tuple[Tensor, Tensor]:
    dev_idx = device.index if device.index is not None else 0
    cap_t = max(512, T)
    key = (dev_idx, E)
    cached = _ROUTER_TOPK_WS_CACHE.get(key)
    if cached is not None and cached[0].size(1) >= cap_t:
        return cached
    ws_logits = torch.empty((4, cap_t, E), dtype=torch.float32, device=device)
    ws_counters = torch.zeros((cap_t,), dtype=torch.int32, device=device)
    _ROUTER_TOPK_WS_CACHE[key] = (ws_logits, ws_counters)
    return ws_logits, ws_counters


def fused_bf16_topk_softmax(
    logits_bf16: Tensor,
    top_k: int = 8,
    renormalize: bool = True,
    topk_weights: Optional[Tensor] = None,
    topk_ids: Optional[Tensor] = None,
) -> tuple[Tensor, Tensor]:
    """Direct BF16 [T, 256] Wave64 register-only Top-8 Softmax (zero FP32 cast, zero LDS)."""
    if not logits_bf16.is_contiguous():
        logits_bf16 = logits_bf16.contiguous()
    T = logits_bf16.size(0)
    if topk_weights is None:
        topk_weights = torch.empty((T, top_k), dtype=torch.float32, device=logits_bf16.device)
    if topk_ids is None:
        topk_ids = torch.empty((T, top_k), dtype=torch.int32, device=logits_bf16.device)
    if T > 0:
        _fused_bf16_topk_softmax_forward(logits_bf16, topk_weights, topk_ids, top_k, renormalize)
    return topk_weights, topk_ids


def fused_moe_router_topk(
    x: Tensor,
    weight: Tensor,
    top_k: int = 8,
    renormalize: bool = True,
    bf16_round_logits: bool = True,
    topk_weights: Optional[Tensor] = None,
    topk_ids: Optional[Tensor] = None,
) -> tuple[Tensor, Tensor]:
    """Fused MoE Router GEMM + Top-K Softmax (Graph-safe, 0-drift vs BF16 F.linear + topk_softmax)."""
    if not x.is_contiguous():
        x = x.contiguous()
    if not weight.is_contiguous():
        weight = weight.contiguous()
    T = x.size(0)
    E = weight.size(0)
    if topk_weights is None:
        topk_weights = torch.empty((T, top_k), dtype=torch.float32, device=x.device)
    if topk_ids is None:
        topk_ids = torch.empty((T, top_k), dtype=torch.int32, device=x.device)
    if T == 0:
        return topk_weights, topk_ids
    if bf16_round_logits and E == 256 and top_k == 8:
        logits_bf16 = torch.nn.functional.linear(x, weight)
        _fused_bf16_topk_softmax_forward(logits_bf16, topk_weights, topk_ids, top_k, renormalize)
        return topk_weights, topk_ids
    ws_logits, ws_counters = _get_router_topk_ws(x.device, T, E)
    _fused_moe_router_topk_forward(
        x, weight, topk_weights, topk_ids, ws_logits, ws_counters,
        top_k, renormalize, bf16_round_logits,
    )
    return topk_weights, topk_ids
@compile_ops("module_moe_shared_expert_gated", fc_name="fused_silu_mul_bf16_forward")
def _fused_silu_mul_bf16_forward(gu: Tensor, out_h: Tensor) -> None: ...


@compile_ops("module_moe_shared_expert_gated", fc_name="fused_expert_gate_scale_forward")
def _fused_expert_gate_scale_forward(
    x: Tensor, w_eg: Tensor, mlp: Tensor, out: Tensor
) -> None: ...


@compile_ops("module_moe_shared_expert_gated", fc_name="fused_expert_gate_scale_add_forward")
def _fused_expert_gate_scale_add_forward(
    x: Tensor, w_eg: Tensor, mlp: Tensor, routed_out: Optional[Tensor], out: Tensor
) -> None: ...


@compile_ops("module_moe_shared_expert_gated", fc_name="fused_shared_expert_gated_forward")
def _fused_shared_expert_gated_forward(
    x: Tensor,
    w_gate_up: Tensor,
    w_down: Tensor,
    w_expert_gate: Optional[Tensor],
    out: Tensor,
    ws_h: Tensor,
    ws_gu: Tensor,
    ws_h_bf16: Tensor,
    ws_g: Tensor,
    ws_tile_cnt: Tensor,
    ws_barrier: Tensor,
    ws_d_gen: Tensor,
) -> None: ...


_SHARED_EXPERT_WS_CACHE: dict[tuple[int, int], tuple[Tensor, ...]] = {}


def _get_shared_expert_ws(device: torch.device, T: int, I: int) -> tuple[Tensor, ...]:
    dev_idx = device.index if device.index is not None else 0
    cap_t = max(256, T)
    key = (dev_idx, I)
    cached = _SHARED_EXPERT_WS_CACHE.get(key)
    if cached is not None and cached[0].size(0) >= cap_t:
        return cached
    ws = (
        torch.empty((cap_t, I), dtype=torch.float32, device=device),
        torch.empty((cap_t, 2 * I), dtype=torch.float32, device=device),
        torch.empty((cap_t, I), dtype=torch.bfloat16, device=device),
        torch.empty((cap_t,), dtype=torch.float32, device=device),
        torch.zeros((64,), dtype=torch.int32, device=device),
        torch.zeros((1,), dtype=torch.int32, device=device),
        torch.zeros((1,), dtype=torch.int32, device=device),
    )
    _SHARED_EXPERT_WS_CACHE[key] = ws
    return ws


def fused_silu_mul_bf16(
    gate_up: Tensor, out: Optional[Tensor] = None
) -> Tensor:
    """Fused BF16 SwiGLU: out = silu(gate_up[:, :I]) * gate_up[:, I:]."""
    if not gate_up.is_contiguous():
        gate_up = gate_up.contiguous()
    T, two_i = gate_up.shape
    I = two_i // 2
    if out is None:
        out = torch.empty((T, I), dtype=torch.bfloat16, device=gate_up.device)
    if T > 0:
        _fused_silu_mul_bf16_forward(gate_up, out)
    return out


def fused_expert_gate_scale_add(
    mlp: Tensor,
    x: Tensor,
    w_expert_gate: Tensor,
    routed_out: Optional[Tensor] = None,
    out: Optional[Tensor] = None,
) -> Tensor:
    """Fused sigmoid(x @ w_eg^T) * mlp (+ optional routed_out); supports in-place out=routed_out."""
    if not mlp.is_contiguous():
        mlp = mlp.contiguous()
    if not x.is_contiguous():
        x = x.contiguous()
    if not w_expert_gate.is_contiguous():
        w_expert_gate = w_expert_gate.contiguous()
    if routed_out is not None and not routed_out.is_contiguous():
        routed_out = routed_out.contiguous()
    if out is None:
        out = torch.empty_like(mlp)
    if x.size(0) > 0:
        _fused_expert_gate_scale_add_forward(x, w_expert_gate, mlp, routed_out, out)
    return out


def fused_moe_shared_expert_gated(
    x: Tensor,
    w_gate_up: Tensor,
    w_down: Tensor,
    w_expert_gate: Optional[Tensor] = None,
    out: Optional[Tensor] = None,
) -> Tensor:
    """Fused Shared Expert + optional sigmoid gate (Graph-safe, H=2048)."""
    if not x.is_contiguous():
        x = x.contiguous()
    if not w_gate_up.is_contiguous():
        w_gate_up = w_gate_up.contiguous()
    if not w_down.is_contiguous():
        w_down = w_down.contiguous()
    if w_expert_gate is not None and not w_expert_gate.is_contiguous():
        w_expert_gate = w_expert_gate.contiguous()
    T = x.size(0)
    I = w_down.size(1)
    if out is None:
        out = torch.empty_like(x)
    if T == 0:
        return out
    if T >= 2:
        gu = torch.nn.functional.linear(x, w_gate_up)
        h_view = torch.empty((T, I), dtype=torch.bfloat16, device=x.device)
        _fused_silu_mul_bf16_forward(gu, h_view)
        if w_expert_gate is not None and w_expert_gate.numel() > 0:
            mlp = torch.nn.functional.linear(h_view, w_down)
            _fused_expert_gate_scale_forward(x, w_expert_gate, mlp, out)
        else:
            torch.mm(h_view, w_down.t(), out=out)
        return out
    ws = _get_shared_expert_ws(x.device, T, I)
    _fused_shared_expert_gated_forward(x, w_gate_up, w_down, w_expert_gate, out, *ws)
    return out
@compile_ops("module_masked_moe_sum", fc_name="masked_moe_sum")
def masked_moe_sum(
    input: Tensor,
    topk_ids: Tensor,
    expert_map: Optional[Tensor],
    output: Tensor,
    global_num_experts: int,
) -> None:
    """Pure-HIP Masked MoE Sum skipping remote/invalid EP routes (BF16/FP16, H % 8 == 0)."""
    ...
