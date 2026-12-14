# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
from typing import Optional, Tuple

import torch
from torch import Tensor

from ..jit.core import compile_ops


MD_NAME = "module_activation"


@compile_ops("module_activation")
def silu_and_mul(out: Tensor, input: Tensor, limit: float = 0.0) -> None:
    """Write gated SiLU for contiguous FP16/BF16 input ``[..., 2*K]``.

    ``out`` is contiguous ``[..., K]`` on the same device and dtype, with no
    overlap with input. Zero limit disables clipping. A positive limit caps
    the first half from above and clips the second half to [-limit, limit].
    The capped first half is rounded to input dtype before FP32 SiLU/multiply.
    """
    ...


@compile_ops("module_activation")
def scaled_silu_and_mul(out: Tensor, input: Tensor, scale: Tensor) -> None: ...


@compile_ops("module_activation")
def gelu_and_mul(out: Tensor, input: Tensor) -> None: ...


@compile_ops("module_swiglu7_padded_quant")
def swiglu7_padded_quant(
    x: Tensor, inverse: Tensor, q: Tensor, scale: Tensor, valid_cols: int, out_cols: int
) -> None:
    """Write padded INT8 SwiGLU7 activations and one FP32 scale per row.

    Takes interleaved BF16 gate/value pairs and one FP32 inverse smoothing
    scale per output column. See docs/swiglu7_padded_quant.md for the layout.
    """
    ...


@compile_ops("module_activation_eager")
def gelu_and_mul_eager(out: Tensor, input: Tensor) -> None:
    """Compute ``F.gelu(x, approximate="none") * gate`` with eager rounding.

    ``input`` is contiguous FP16/BF16 with shape ``[..., 2 * d]``, split
    into ``x`` and ``gate``. ``out`` has shape ``[..., d]`` on the same
    device and with the same dtype; it must be contiguous and not overlap
    ``input``. GELU rounds to the input dtype before FP32 multiplication.
    NaN payloads and bitwise equality across toolchain versions are not
    part of the contract. See ``docs/gelu_and_mul_eager.md``.
    """
    ...


@compile_ops("module_activation")
def gelu_tanh_and_mul(out: Tensor, input: Tensor) -> None: ...


@compile_ops("module_activation")
def swiglu_variant(
    out: Tensor,
    input: Tensor,
    alpha: float,
    limit: float,
    mode: int,
    rows_per_block: int = 1,
    vec_size: int = 2,
) -> None: ...


# ---------------------------------------------------------------------------
# Fused silu_and_mul + per-token dynamic quant
# ---------------------------------------------------------------------------


@compile_ops("module_activation", "fuse_silu_mul_quant")
def _jit_fuse_silu_mul_quant(
    out: Tensor,
    input: Tensor,
    scales: Tensor,
    num_local_tokens_tensor: Optional[Tensor],
    topk: int,
    expect_m: int,
    expert_ids: Optional[Tensor],
) -> None: ...


@compile_ops("module_activation", "fuse_silu_mul_fp8_quant")
def _jit_fuse_silu_mul_fp8_quant(
    out: Tensor,
    input: Tensor,
    scales: Tensor,
    fp8type: int,
    num_local_tokens_tensor: Optional[Tensor],
    topk: int,
    expect_m: int,
    expert_ids: Optional[Tensor],
) -> None: ...


@compile_ops("module_activation", "fuse_silu_mul_quant_ep")
def _jit_fuse_silu_mul_quant_ep(
    out: Tensor,
    input: Tensor,
    scales: Tensor,
    tokens_per_expert: Optional[Tensor],
    num_local_tokens_tensor: Optional[Tensor],
    topk: int,
    expect_m: int,
) -> None: ...


@compile_ops("module_activation", "fuse_silu_mul_fp8_quant_ep")
def _jit_fuse_silu_mul_fp8_quant_ep(
    out: Tensor,
    input: Tensor,
    scales: Tensor,
    fp8type: int,
    tokens_per_expert: Optional[Tensor],
    num_local_tokens_tensor: Optional[Tensor],
    topk: int,
    expect_m: int,
) -> None: ...


@compile_ops("module_activation", "fuse_silu_and_mul_ep")
def _jit_fuse_silu_and_mul_ep(
    out: Tensor, input: Tensor, mask_m: Tensor, expect_m: int = -1
) -> None: ...


@compile_ops("module_activation", "relu2")
def _jit_relu2(out: Tensor, input: Tensor) -> None: ...


def fuse_silu_mul_quant(
    input: Tensor,  # [..., 2 * d]
    num_local_tokens_tensor: Optional[Tensor] = None,  # int32[1], device token count
    topk: int = 1,
    expect_m: int = -1,
    output: Optional[Tensor] = None,  # [..., d] int8
    scales: Optional[Tensor] = None,  # [..., 1] fp32
    expert_ids: Optional[Tensor] = None,  # int32, -1 rows are skipped
) -> Tuple[Tensor, Tensor]:
    leading, d2 = input.shape[-2:]
    d = d2 // 2
    if output is None:
        output = torch.empty(leading, d, dtype=torch.int8, device=input.device)
    if scales is None:
        scales = torch.empty((leading, 1), device=input.device, dtype=torch.float32)
    _jit_fuse_silu_mul_quant(
        output, input, scales, num_local_tokens_tensor, topk, expect_m, expert_ids
    )
    return output, scales


def fuse_silu_mul_fp8_quant(
    input: Tensor,
    fp8type: int = 0,  # 0: float8_e4m3fn, 1: float8_e5m2
    num_local_tokens_tensor: Optional[Tensor] = None,
    topk: int = 1,
    expect_m: int = -1,
    output: Optional[Tensor] = None,  # [..., d] fp8
    scales: Optional[Tensor] = None,  # [..., 1] fp32
    expert_ids: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor]:
    leading, d2 = input.shape[-2:]
    d = d2 // 2
    if output is None:
        fp8_dtype = torch.float8_e4m3fn if fp8type == 0 else torch.float8_e5m2
        output = torch.empty(leading, d, dtype=fp8_dtype, device=input.device)
    if scales is None:
        scales = torch.empty((leading, 1), device=input.device, dtype=torch.float32)
    _jit_fuse_silu_mul_fp8_quant(
        output.view(torch.uint8),
        input,
        scales,
        fp8type,
        num_local_tokens_tensor,
        topk,
        expect_m,
        expert_ids,
    )
    return output, scales


def fuse_silu_mul_quant_ep(
    input: Tensor,  # [E, T, 2 * d]
    tokens_per_expert: Optional[Tensor] = None,  # int32[E]
    num_local_tokens_tensor: Optional[Tensor] = None,
    topk: int = 1,
    expect_m: int = -1,
) -> Tuple[Tensor, Tensor]:
    if input.dim() != 3:
        raise ValueError(
            f"Input tensor must be 3-dimensional [E, T, H], but got shape {input.shape}"
        )
    E, T, H = input.shape
    d = H // 2
    output = torch.empty(E, T, d, dtype=torch.int8, device=input.device)
    scales = torch.empty(E, T, 1, device=input.device, dtype=torch.float32)
    _jit_fuse_silu_mul_quant_ep(
        output, input, scales, tokens_per_expert, num_local_tokens_tensor, topk, expect_m
    )
    return output, scales


def fuse_silu_mul_fp8_quant_ep(
    input: Tensor,  # [E, T, 2 * d]
    fp8type: int = 0,
    tokens_per_expert: Optional[Tensor] = None,
    num_local_tokens_tensor: Optional[Tensor] = None,
    topk: int = 1,
    expect_m: int = -1,
) -> Tuple[Tensor, Tensor]:
    if input.dim() != 3:
        raise ValueError(
            f"Input tensor must be 3-dimensional [E, T, H], but got shape {input.shape}"
        )
    E, T, H = input.shape
    d = H // 2
    fp8_dtype = torch.float8_e4m3fn if fp8type == 0 else torch.float8_e5m2
    output = torch.empty(E, T, d, dtype=fp8_dtype, device=input.device)
    scales = torch.empty(E, T, 1, device=input.device, dtype=torch.float32)
    _jit_fuse_silu_mul_fp8_quant_ep(
        output.view(torch.uint8),
        input,
        scales,
        fp8type,
        tokens_per_expert,
        num_local_tokens_tensor,
        topk,
        expect_m,
    )
    return output, scales


def fuse_silu_mul_per_token_quant(
    input: Tensor,
    dtype: torch.dtype = torch.int8,
    num_local_tokens_tensor: Optional[Tensor] = None,
    topk: int = 1,
    expect_m: int = -1,
    output: Optional[Tensor] = None,
    scales: Optional[Tensor] = None,
    expert_ids: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor]:
    """Generic entry dispatching to int8 / float8_e4m3fn / float8_e5m2."""
    actual_dtype = output.dtype if output is not None else dtype
    if actual_dtype == torch.int8:
        return fuse_silu_mul_quant(
            input,
            num_local_tokens_tensor,
            topk,
            expect_m,
            output,
            scales,
            expert_ids,
        )
    elif actual_dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        fp8type = 0 if actual_dtype == torch.float8_e4m3fn else 1
        return fuse_silu_mul_fp8_quant(
            input,
            fp8type,
            num_local_tokens_tensor,
            topk,
            expect_m,
            output,
            scales,
            expert_ids,
        )
    raise ValueError(
        f"Unsupported dtype: {actual_dtype}. "
        "Supported dtypes are torch.int8, torch.float8_e4m3fn, torch.float8_e5m2"
    )


def fuse_silu_and_mul_ep(
    input: Tensor,  # [E, T, 2 * d]
    output: Tensor,  # [E, T, d], same dtype as input
    mask_m: Tensor,  # int32[E], valid tokens per expert
    expect_m: int = -1,
) -> None:
    """Masked EP silu-and-mul; mask_m holds one valid-token count per expert."""
    _jit_fuse_silu_and_mul_ep(output, input, mask_m, expect_m)


def relu2(input: Tensor) -> Tensor:
    """Squared ReLU: out = relu(x)^2."""
    output = torch.empty_like(input)
    _jit_relu2(output, input)
    return output


@compile_ops("module_moe_act_quant_int8", fc_name="fused_silu_mul_per_token_quant_int8")
def _fused_silu_mul_per_token_quant_int8(
    input: Tensor,
    out_q: Tensor,
    out_scale: Tensor,
) -> None: ...


def fused_silu_mul_per_token_quant_int8(
    input: Tensor,
    out_q: Optional[Tensor] = None,
    out_scale: Optional[Tensor] = None,
) -> tuple[Tensor, Tensor]:
    """Fused BF16 SwiGLU (silu_and_mul) + per-token INT8 quantization.

    Args:
        input: Contiguous BF16 tensor of shape ``[rows, 2 * inter]``.
        out_q: Optional preallocated INT8 tensor of shape ``[rows, inter]``.
        out_scale: Optional preallocated FP32 tensor of shape ``[rows, 1]`` or ``[rows]``.

    Returns:
        ``(out_q, out_scale)`` aligned with two-step ``silu_and_mul`` + ``per_token_quant_int8``.
    """
    if not input.is_contiguous():
        input = input.contiguous()
    rows, two_inter = input.shape
    inter = two_inter // 2
    if out_q is None:
        out_q = torch.empty((rows, inter), dtype=torch.int8, device=input.device)
    if out_scale is None:
        out_scale = torch.empty((rows, 1), dtype=torch.float32, device=input.device)
    if rows > 0 and inter > 0:
        _fused_silu_mul_per_token_quant_int8(input, out_q, out_scale)
    return out_q, out_scale
