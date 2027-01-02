# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Explicit HCU MoE operations. Keep all buffers alive through replay."""
from dataclasses import dataclass

import torch

from . import _hk_bridge as b

__all__ = ["hk_moe_topk", "hk_moe_permute", "hk_moe_grouped_gemm",
           "hk_moe_unpermute", "hk_moe_layer", "MoEWorkspace"]

_MOE = "module_hk_bridge_moe"
_OCP = {torch.float8_e4m3fn: "ocp_e4m3fn", torch.float8_e5m2: "ocp_e5m2"}
_TYPES = (*b.HALF, torch.int8, *_OCP)
_I, _F = (torch.int32,), (torch.float32,)


def _check_encoding(x, encoding):
    if encoding != _OCP.get(x.dtype):
        raise TypeError("encoding must match the OCP FP8 dtype or be None")
    if x.dtype in _OCP:
        b.require_gfx938(x)


def _topk(logits, topk_ids, topk_weights, mode, renormalize, routed_scaling_factor, bias):
    args = locals().copy()
    t, e = b.tensor(logits, b.HALF + _F, None, None)
    _, k = b.tensor(topk_ids, _I, t, None)
    b.tensor(topk_weights, _F, t, k)
    b.check(k <= e and mode in ("softmax", "sigmoid"), "invalid K or routing mode")
    b.check(type(renormalize) is bool, "renormalize must be bool")
    b.finite(routed_scaling_factor)
    if bias is not None:
        b.check(mode == "sigmoid", "bias requires sigmoid")
        b.tensor(bias, _F, e)
    return "topk", args


def hk_moe_topk(logits, topk_ids, topk_weights, *, mode, renormalize,
                routed_scaling_factor, bias=None) -> None:
    b.enabled()
    step = _topk(logits, topk_ids, topk_weights, mode, renormalize, routed_scaling_factor, bias)
    b.storage((logits, bias), (topk_ids, topk_weights))
    b.launch(_MOE, logits.device, step)


def _permute(hidden, topk_ids, permuted, expert_offsets, row_map, encoding):
    args = locals().copy()
    t, d = b.tensor(hidden, _TYPES, None, None)
    _check_encoding(hidden, encoding)
    _, k = b.tensor(topk_ids, _I, t, None)
    b.tensor(row_map, _I, t, k)
    m, _ = b.tensor(permuted, (hidden.dtype,), None, d)
    length, = b.tensor(expert_offsets, _I, None)
    b.check(length > 1 and m >= t*k, "invalid expert count or capacity")
    return "permute", args


def hk_moe_permute(hidden, topk_ids, permuted, expert_offsets, row_map, *, encoding=None) -> None:
    b.enabled()
    step = _permute(hidden, topk_ids, permuted, expert_offsets, row_map, encoding)
    b.storage((hidden, topk_ids), (permuted, expert_offsets, row_map))
    b.launch(_MOE, hidden.device, step)


def _gemm(a, w, expert_offsets, out, swiglu, scale_mode="none", scale_a=None,
          scale_b=None, a_encoding=None, w_encoding=None):
    args = locals().copy()
    b.check(type(swiglu) is bool, "swiglu must be bool")
    m, k = b.tensor(a, _TYPES, None, None)
    _check_encoding(a, a_encoding)
    _, n = b.tensor(out, b.HALF, m, None)
    p = 2 if swiglu else 1
    e, _, _ = b.tensor(w, (a.dtype,), None, p*n, k)
    b.tensor(expert_offsets, _I, e+1)
    if w_encoding != a_encoding:
        raise TypeError("matching weight and activation encodings required")
    column = False
    # H d468a999 moe/grouped.cuh:581-609. Gate and Up start separate groups.
    if a.dtype in b.HALF:
        b.check(out.dtype == a.dtype and scale_mode == "none" and
                scale_a is None and scale_b is None, "invalid half GEMM output or scales")
    elif a.dtype in _OCP and scale_mode != "B128":
        raise ValueError("OCP FP8 requires B128")
    elif scale_mode == "T":
        b.tensor(scale_a, _F, 1)
        b.tensor(scale_b, _F, None)
        b.check(scale_b.numel() in (1, e), "expected one scale or one per expert")
    elif scale_mode == "R":
        b.tensor(scale_a, _F, m)
        b.tensor(scale_b, _F, e, p*n)
    elif scale_mode in ("B128", "G128"):
        kg = (k + 127) // 128
        groups = (n + 127) // 128 if scale_mode == "B128" else n
        b.tensor(scale_a, _F, m, kg, dense=False)
        if not scale_a.is_contiguous():
            # bridge/tensor.cuh:101 requires dense physical [kg,M]. No copy.
            b.check(scale_a.stride() == (1, m), "invalid scale_a stride")
            args["scale_a"] = scale_a.t()
            column = True
        if swiglu and isinstance(scale_b, torch.Tensor) and scale_b.ndim == 4:
            b.tensor(scale_b, _F, e, 2, groups, kg)
        else:
            b.tensor(scale_b, _F, e, p*groups, kg)
    else:
        raise ValueError("invalid scale_mode")
    args["column_a"] = column
    return "grouped_gemm", args


def hk_moe_grouped_gemm(a, w, expert_offsets, out, *, swiglu, scale_mode="none",
                        scale_a=None, scale_b=None, a_encoding=None, w_encoding=None) -> None:
    """offsets must be nondecreasing from 0 to at most M. Unused rows are untouched."""
    b.enabled()
    step = _gemm(a, w, expert_offsets, out, swiglu, scale_mode,
                 scale_a, scale_b, a_encoding, w_encoding)
    b.storage((a, w, expert_offsets, scale_a, scale_b), (out,))
    b.launch(_MOE, a.device, step)


def _unpermute(expert_out, row_map, topk_weights, out):
    args = locals().copy()
    t, d = b.tensor(out, b.HALF, None, None)
    b.tensor(expert_out, (out.dtype,), None, d)
    _, k = b.tensor(row_map, _I, t, None)
    b.tensor(topk_weights, _F, t, k)
    return "unpermute", args


def hk_moe_unpermute(expert_out, row_map, topk_weights, out) -> None:
    b.enabled()
    step = _unpermute(expert_out, row_map, topk_weights, out)
    b.storage((expert_out, row_map, topk_weights), (out,))
    b.launch(_MOE, out.device, step)


@dataclass(frozen=True)
class MoEWorkspace:
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    permuted: torch.Tensor
    expert_offsets: torch.Tensor
    row_map: torch.Tensor
    mid: torch.Tensor
    expert_out: torch.Tensor


def hk_moe_layer(hidden, logits, w1, w2, out, workspace: MoEWorkspace, *,
                 mode, renormalize, routed_scaling_factor, bias=None) -> None:
    """Half layer with W1[E,2N,D] (Gate then Up), W2[E,D,N]. Allocate before capture."""
    b.enabled()
    b.tensor(hidden, b.HALF, None, None)
    s = workspace
    ids, weights, offsets = s.topk_ids, s.topk_weights, s.expert_offsets
    # Validate all five steps and cross-step aliases before the first launch.
    steps = (
        _topk(logits, ids, weights, mode, renormalize, routed_scaling_factor, bias),
        _permute(hidden, ids, s.permuted, offsets, s.row_map, None),
        _gemm(s.permuted, w1, offsets, s.mid, True),
        _gemm(s.mid, w2, offsets, s.expert_out, False),
        _unpermute(s.expert_out, s.row_map, weights, out),
    )
    b.check(w1.size(0) == logits.size(1) and hidden.shape == out.shape, "layer shape mismatch")
    b.storage((hidden, logits, w1, w2, bias),
              (ids, weights, offsets, s.row_map, s.permuted, s.mid, s.expert_out, out))
    b.launch(_MOE, out.device, *steps)
