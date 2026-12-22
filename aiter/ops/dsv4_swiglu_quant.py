# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Fused clamp + SiLU/GELU + mul + per-token INT8 quant (migrated from LightOp PR #261)."""

from typing import Optional

import torch

from ..jit import core

MD_NAME = "module_dsv4_swiglu_quant"
_MOD = None


def _get_mod():
    global _MOD
    if _MOD is not None:
        return _MOD
    try:
        if core.AITER_REBUILD and MD_NAME not in core.rebuilded_list:
            core.rebuilded_list.append(MD_NAME)
            raise ModuleNotFoundError("start rebuild")
        _MOD = core.get_module(MD_NAME)
    except ModuleNotFoundError:
        d_args = core.get_args_of_build(MD_NAME)
        core.build_module(
            md_name=MD_NAME,
            srcs=d_args["srcs"],
            flags_extra_cc=d_args["flags_extra_cc"],
            flags_extra_hip=d_args["flags_extra_hip"],
            blob_gen_cmd=d_args["blob_gen_cmd"],
            extra_include=d_args["extra_include"],
            extra_ldflags=d_args["extra_ldflags"],
            verbose=d_args["verbose"],
            is_python_module=d_args["is_python_module"],
            is_standalone=d_args["is_standalone"],
            torch_exclude=d_args["torch_exclude"],
            hipify=d_args.get("hipify", False),
            prefer_hipcc=d_args.get("prefer_hipcc", False),
        )
        _MOD = core.get_module(MD_NAME)
    return _MOD


def _validate_smooth_scale(input_t: torch.Tensor, smooth_scale: Optional[torch.Tensor], hidden: int) -> None:
    if smooth_scale is None:
        return
    if smooth_scale.dim() != 1 or smooth_scale.numel() != hidden:
        raise ValueError(f"smooth_scale must be 1D with {hidden} elements")


def fuse_silu_mul_clamp_quant(
    input: torch.Tensor,
    limit: float,
    output: Optional[torch.Tensor] = None,
    scales: Optional[torch.Tensor] = None,
    mask_m: Optional[torch.Tensor] = None,
    expect_m: int = -1,
    use_gelu: bool = False,
    smooth_scale: Optional[torch.Tensor] = None,
    num_local_tokens_tensor: Optional[torch.Tensor] = None,
    round_silu: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    if mask_m is not None or (expect_m != -1 and num_local_tokens_tensor is None):
        if mask_m is None:
            raise ValueError(
                "mask_m is required when expect_m != -1 "
                "(pass num_local_tokens_tensor for the 2D contiguous path)"
            )
        return fuse_silu_mul_clamp_quant_ep(
            input,
            limit,
            mask_m,
            expect_m,
            output,
            scales,
            use_gelu=use_gelu,
            smooth_scale=smooth_scale,
            round_silu=round_silu,
        )
    if input.dim() != 2 or input.shape[-1] % 2 != 0:
        raise ValueError("input must have shape [tokens, 2 * hidden]")
    if not input.is_contiguous():
        raise ValueError("input must be contiguous")
    if limit <= 0:
        raise ValueError("limit must be positive")
    hidden = input.shape[-1] // 2
    _validate_smooth_scale(input, smooth_scale, hidden)
    if output is None:
        output = torch.empty((input.shape[0], hidden), dtype=torch.int8, device=input.device)
    if scales is None:
        scales = torch.empty((input.shape[0], 1), dtype=torch.float32, device=input.device)
    mod = _MOD if _MOD is not None else _get_mod()
    mod.fuse_silu_mul_clamp_quant(
        input, output, scales, float(limit), use_gelu, smooth_scale,
        num_local_tokens_tensor, int(expect_m), round_silu,
    )
    return output, scales


def fuse_silu_mul_clamp_quant_ep(
    input: torch.Tensor,
    limit: float,
    mask_m: torch.Tensor,
    expect_m: int = -1,
    output: Optional[torch.Tensor] = None,
    scales: Optional[torch.Tensor] = None,
    use_gelu: bool = False,
    smooth_scale: Optional[torch.Tensor] = None,
    round_silu: bool = True,
    *,
    prefill_fast: Optional[bool] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if input.dim() != 3 or input.shape[-1] % 2 != 0:
        raise ValueError("input must have shape [experts, tokens, 2 * hidden]")
    if not input.is_contiguous():
        raise ValueError("input must be contiguous")
    if limit <= 0:
        raise ValueError("limit must be positive")
    experts, tokens, doubled_hidden = input.shape
    hidden = doubled_hidden // 2
    _validate_smooth_scale(input, smooth_scale, hidden)
    if output is None:
        output = torch.empty((experts, tokens, hidden), dtype=torch.int8, device=input.device)
    if scales is None:
        scales = torch.empty((experts, tokens, 1), dtype=torch.float32, device=input.device)
    if prefill_fast is None:
        prefill_fast = False
    mod = _MOD if _MOD is not None else _get_mod()
    mod.fuse_silu_mul_clamp_quant_ep(
        input, output, scales, float(limit), mask_m, int(expect_m),
        use_gelu, smooth_scale, round_silu, bool(prefill_fast),
    )
    return output, scales


__all__ = [
    "fuse_silu_mul_clamp_quant",
    "fuse_silu_mul_clamp_quant_ep",
]
