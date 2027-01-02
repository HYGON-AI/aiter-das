# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Opt-in CE. Backward requires the saved row LSE and identical forward options."""
import functools
from ctypes import c_float

import torch
from torch import Tensor

from ..jit.utils.torch_guard import torch_compile_guard
from . import _hk_bridge as b

__all__ = ["hk_cross_entropy_fwd", "hk_cross_entropy_bwd"]


def _options(index, smoothing, z, inplace):
    b.enabled()
    b.check(type(index) is int and -(2**63) <= index < 2**63, "expected INT64 ignore_index")
    b.check(type(inplace) is bool, "allow_inplace must be bool")
    b.finite(smoothing)
    b.finite(z)
    b.check(0 <= smoothing and c_float(smoothing).value < 1 and z >= 0, "invalid CE options")


def _matrix(x, dtype=b.HALF, rows=None, vocab=None):
    # H train/loss.cuh:161-174 permits a pitch on logits and dx only.
    m, n = b.tensor(x, dtype, rows, vocab, dense=False)
    b.check((n == 1 or x.stride(1) == 1) and (m == 1 or x.stride(0) >= n),
            "invalid CE pitch")
    return m, n


def _inputs(logits, labels, lse, ignore_index, label_smoothing, z_loss, inplace=False):
    _options(ignore_index, label_smoothing, z_loss, inplace)
    m, n = _matrix(logits)
    b.tensor(labels, (torch.int32, torch.int64), m)
    b.tensor(lse, (torch.float32,), m)
    return m, n


def _check_fwd(logits, labels, loss, lse, ignore_index, label_smoothing, z_loss, *, fake=True):
    m, _ = _inputs(logits, labels, lse, ignore_index, label_smoothing, z_loss)
    b.tensor(loss, (torch.float32,), m)
    b.check(not loss.requires_grad and not lse.requires_grad, "outputs cannot require gradients")
    b.storage((logits, labels), (loss, lse), fake=fake)


def _hk_cross_entropy_fwd(logits: Tensor, labels: Tensor, loss: Tensor, lse: Tensor,
                          ignore_index: int, label_smoothing: float, z_loss: float) -> None:
    args = locals().copy()
    _check_fwd(**args, fake=False)
    b.launch("module_hk_bridge_ce", logits.device, ("cross_entropy_fwd", args))


@functools.lru_cache(maxsize=1)
def _registered_fwd():
    return torch_compile_guard(
        mutates_args=["loss", "lse"], device="cuda", gen_fake=_check_fwd
    )(_hk_cross_entropy_fwd)


def hk_cross_entropy_fwd(
    logits: Tensor,
    labels: Tensor,
    loss: Tensor,
    lse: Tensor,
    *,
    ignore_index: int,
    label_smoothing: float,
    z_loss: float,
) -> None:
    """Write per-row CE and natural-log LSE on the current stream, returning None.

    Requires AITER_ENABLE_HIPKITTENS=1. Pass BF16/FP16 [Rows, V] logits
    (row padding allowed), dense INT32/INT64 [Rows] labels and two preallocated
    FP32 [Rows] vectors. Output spans must be disjoint from each other and both
    inputs. Keep storage alive until stream completion and throughout graph replay.
    Ignored and out-of-range labels yield zero loss. LSE is still written.
    Supply an INT64 ignore_index, label_smoothing in [0, 1) and finite
    z_loss >= 0 multiplying LSE squared. No reduction or autograd is provided.
    """
    _options(ignore_index, label_smoothing, z_loss, False)
    _registered_fwd()(logits, labels, loss, lse, ignore_index, label_smoothing, z_loss)


def _check_bwd(grad_loss, logits, labels, lse, dx, ignore_index, label_smoothing,
               z_loss, allow_inplace, *, fake=True):
    m, n = _inputs(logits, labels, lse, ignore_index, label_smoothing, z_loss, allow_inplace)
    _matrix(dx, (logits.dtype,), m, n)
    b.tensor(grad_loss, (torch.float32,), m)
    b.storage((logits, labels, grad_loss, lse), (dx,),
              inplace=logits if allow_inplace else None, fake=fake)


def _hk_cross_entropy_bwd(grad_loss: Tensor, logits: Tensor, labels: Tensor, lse: Tensor,
                          dx: Tensor, ignore_index: int, label_smoothing: float,
                          z_loss: float, allow_inplace: bool) -> None:
    args = locals().copy()
    _check_bwd(**args, fake=False)
    b.launch("module_hk_bridge_ce", logits.device, ("cross_entropy_bwd", args))


@functools.lru_cache(maxsize=1)
def _registered_bwd():
    return torch_compile_guard(mutates_args=["dx"], device="cuda", gen_fake=_check_bwd)(
        _hk_cross_entropy_bwd
    )


def hk_cross_entropy_bwd(grad_loss, logits, labels, lse, dx, *, ignore_index,
                         label_smoothing, z_loss, allow_inplace=False) -> None:
    """Write dx. Opt in to exact aliasing only after the last use of logits."""
    _options(ignore_index, label_smoothing, z_loss, allow_inplace)
    _registered_bwd()(grad_loss, logits, labels, lse, dx, ignore_index,
                      label_smoothing, z_loss, allow_inplace)
