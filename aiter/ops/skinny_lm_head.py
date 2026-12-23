# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Pure-HIP BK=128 MMAC skinny BF16 LM Head GEMM & fused LM Head + Argmax."""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from ..jit.core import compile_ops


@compile_ops("module_skinny_lm_head", fc_name="skinny_bf16_gemm")
def _skinny_bf16_gemm(
    x: Tensor,
    weight: Tensor,
    out: Tensor,
    variant: int = 0,
) -> None: ...


@compile_ops("module_skinny_lm_head", fc_name="skinny_bf16_gemm_argmax")
def _skinny_bf16_gemm_argmax(
    x: Tensor,
    weight: Tensor,
    part_vals: Tensor,
    part_idxs: Tensor,
    out_vals: Tensor,
    out_idxs: Tensor,
    valid_n: int,
    vocab_start: int = 0,
    variant: int = 0,
) -> None: ...


def select_skinny_gemm_variant(m: int, n: int) -> int:
    """Select the optimal BK=128 MMAC tile variant (1..10) for gfx936 skinny LM Head."""
    if n <= 160000:
        if m <= 16:
            return 1  # BM=16, BN=64
        if m <= 32:
            return 3  # BM=32, BN=64
        if m <= 48:
            return 5  # BM=48, BN=64
        if m <= 64:
            return 7  # BM=64, BN=64
        return 9  # BM=80, BN=64
    if m <= 16:
        return 2  # BM=16, BN=128
    if m <= 32:
        return 4  # BM=32, BN=128
    if m <= 48:
        return 5  # BM=48, BN=64
    if m <= 64:
        return 7  # BM=64, BN=64
    return 9  # BM=80, BN=64


def select_skinny_argmax_cfg(m: int, n: int) -> tuple[int, int]:
    """Select ``(variant, grid_g)`` for fused LM Head + Argmax on gfx936."""
    if m <= 16:
        return 1, 128
    if m <= 32:
        return 3, 128
    return 5, 512


def skinny_bf16_gemm(
    x: Tensor,
    weight: Tensor,
    out: Optional[Tensor] = None,
    variant: int = 0,
) -> Tensor:
    """High-bandwidth BK=128 MMAC skinny BF16 GEMM: ``out = x @ weight.T``.

    Args:
        x: BF16 tensor of shape ``[..., K]`` (``K`` multiple of 128).
        weight: Contiguous BF16 tensor of shape ``[N, K]``.
        out: Optional preallocated BF16 tensor of shape ``[..., N]``.
        variant: Tile variant ``1..10`` (``0`` auto-selects via ``select_skinny_gemm_variant``).

    Returns:
        BF16 tensor of shape ``[..., N]``.
    """
    orig_shape = x.shape
    k = weight.shape[1]
    n = weight.shape[0]
    x2 = x.reshape(-1, k)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    if not weight.is_contiguous():
        weight = weight.contiguous()
    m = x2.shape[0]
    if out is None:
        out2 = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    else:
        out2 = out.reshape(m, n)
        if not out2.is_contiguous():
            out2 = out2.contiguous()
    if m > 0 and n > 0:
        v = select_skinny_gemm_variant(m, n) if variant == 0 else variant
        _skinny_bf16_gemm(x2, weight, out2, v)
    return out2.reshape(*orig_shape[:-1], n)


def skinny_bf16_gemm_argmax(
    x: Tensor,
    weight: Tensor,
    valid_n: Optional[int] = None,
    vocab_start: int = 0,
    variant: int = 0,
    grid_g: int = 0,
    part_vals: Optional[Tensor] = None,
    part_idxs: Optional[Tensor] = None,
    out_vals: Optional[Tensor] = None,
    out_idxs: Optional[Tensor] = None,
) -> tuple[Tensor, Tensor]:
    """Fused BK=128 MMAC BF16 LM Head + Argmax with zero ``[M, N]`` logit HBM writes.

    Args:
        x: BF16 tensor of shape ``[..., K]`` (``K`` multiple of 128).
        weight: Contiguous BF16 tensor of shape ``[N, K]``.
        valid_n: Number of valid rows in ``weight`` (defaults to ``N``).
        vocab_start: Global token-id offset added to argmax indices (for TP shards).
        variant: Stage-1 tile variant ``1..6`` (``0`` auto-selects).
        grid_g: Stage-1 persistent N-reduction grid width (``0`` auto-selects).
        part_vals: Optional workspace FP32 ``[M, grid_g]``.
        part_idxs: Optional workspace INT32 ``[M, grid_g]``.
        out_vals: Optional output FP32 ``[M]``.
        out_idxs: Optional output INT64 ``[M]``.

    Returns:
        ``(out_vals, out_idxs)`` of shapes ``([M], [M])`` with dtypes ``(float32, int64)``.
    """
    k = weight.shape[1]
    n = weight.shape[0]
    vn = n if valid_n is None else int(valid_n)
    x2 = x.reshape(-1, k)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    if not weight.is_contiguous():
        weight = weight.contiguous()
    m = x2.shape[0]

    auto_v, auto_g = select_skinny_argmax_cfg(m, vn)
    v = auto_v if variant == 0 else int(variant)
    g = auto_g if grid_g == 0 else int(grid_g)

    if part_vals is None:
        part_vals = torch.empty((m, g), dtype=torch.float32, device=x.device)
    if part_idxs is None:
        part_idxs = torch.empty((m, g), dtype=torch.int32, device=x.device)
    if out_vals is None:
        out_vals = torch.empty((m,), dtype=torch.float32, device=x.device)
    if out_idxs is None:
        out_idxs = torch.empty((m,), dtype=torch.int64, device=x.device)

    if m > 0:
        _skinny_bf16_gemm_argmax(
            x2, weight, part_vals, part_idxs, out_vals, out_idxs, vn, int(vocab_start), v
        )
    return out_vals, out_idxs


__all__ = [
    "select_skinny_argmax_cfg",
    "select_skinny_gemm_variant",
    "skinny_bf16_gemm",
    "skinny_bf16_gemm_argmax",
]
