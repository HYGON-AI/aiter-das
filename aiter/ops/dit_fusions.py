# SPDX-License-Identifier: MIT
# Modifications Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Diffusion projection, normalization and layout fusions. HIP implementation tuned and validated on gfx936."""

from torch import Tensor

from ..jit.core import compile_ops

MD_NAME = "module_dit_fusions_gfx936"


@compile_ops(MD_NAME)
def residual_rmsnorm_smoothquant(
    residual_in: Tensor,
    delta: Tensor,
    residual_out: Tensor,
    norm_weight: Tensor,
    inverse: Tensor,
    q_out: Tensor,
    scale_out: Tensor,
    norm_bf16_out: Tensor,
    eps: float,
    has_delta: bool,
    write_residual: bool,
    write_norm_bf16: bool,
    write_quant: bool,
) -> None: ...


@compile_ops(MD_NAME)
def qkv_permute_norm_rope(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_norm_weight: Tensor,
    k_norm_weight: Tensor,
    inv_perm: Tensor,
    rope: Tensor,
    q_out: Tensor,
    k_out: Tensor,
    v_out: Tensor,
    mod_c0: int,
    mod_c1: int,
    eps: float,
) -> None: ...


@compile_ops(MD_NAME)
def qkv_permute_norm_rope_cp8_pack(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_norm_weight: Tensor,
    k_norm_weight: Tensor,
    inv_perm: Tensor,
    rope: Tensor,
    output: Tensor,
    mod_c0: int,
    mod_c1: int,
    eps: float,
) -> None: ...


@compile_ops(MD_NAME)
def kv_permute_norm_rope_cp8_pack(
    k: Tensor,
    v: Tensor,
    k_norm_weight: Tensor,
    inv_perm: Tensor,
    rope: Tensor,
    output: Tensor,
    mod_c0: int,
    mod_c1: int,
    eps: float,
) -> None: ...


@compile_ops(MD_NAME)
def q_permute_norm_rope_cp8_pack(
    q: Tensor,
    q_norm_weight: Tensor,
    inv_perm: Tensor,
    rope: Tensor,
    output: Tensor,
    mod_c0: int,
    mod_c1: int,
    eps: float,
) -> None: ...


@compile_ops(MD_NAME)
def attn_permute_gate_quant(
    x: Tensor,
    perm: Tensor,
    g: Tensor,
    inverse: Tensor,
    q_out: Tensor,
    scale_out: Tensor,
) -> None: ...


@compile_ops(MD_NAME)
def attn_permute_gate_quant_cp8(
    v_src: Tensor,
    t_src: Tensor,
    perm: Tensor,
    g: Tensor,
    inverse: Tensor,
    q_out: Tensor,
    scale_out: Tensor,
    total_rows: int,
    video_rows: int,
) -> None: ...


@compile_ops(MD_NAME)
def cp8_qkv_pack(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    output: Tensor,
) -> None: ...


@compile_ops(MD_NAME)
def cp8_attn_slice_restore(
    src: Tensor,
    dst: Tensor,
    count: int,
) -> None: ...


@compile_ops(MD_NAME)
def cp8_attn_output_restore(
    v_src: Tensor,
    t_src: Tensor,
    output: Tensor,
    total_rows: int,
    video_rows: int,
) -> None: ...


@compile_ops(MD_NAME)
def gather_kv_rows(
    key: Tensor,
    value: Tensor,
    indices: Tensor,
    k_out: Tensor,
    v_out: Tensor,
) -> None: ...


@compile_ops(MD_NAME)
def attention_partition_merge(
    page: Tensor,
    page_lse: Tensor,
    residual: Tensor,
    residual_lse: Tensor,
    output: Tensor,
    output_lse: Tensor,
) -> None: ...


@compile_ops(MD_NAME)
def splitkv_lse_merge(
    partial: Tensor,
    partial_lse: Tensor,
    output: Tensor,
    splits: int,
    tail_tokens: int,
) -> None: ...
