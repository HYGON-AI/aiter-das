# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Opt-in forward MLA. The caller owns all tensor storage through stream completion."""

from __future__ import annotations

import math
import struct
from typing import NamedTuple

import torch

from . import _hk_bridge as bridge

_check = bridge.check

__all__ = [
    "MLACSR", "MLAWork", "MLAFP8",
    "hk_mla_v32_csr", "hk_mla_v32_work",
    "hk_mla_v32_fp8_csr", "hk_mla_v32_fp8_work",
    "hk_mla_v40_csr", "hk_mla_v40_work", "hk_mla_reduce_work_splits",
]

_MLA = "module_hk_bridge_mla"
_MAX = 2**31 - 1


class MLACSR(NamedTuple):
    """Paged CSR. Allocate the contiguous FP32 workspace before capture."""

    qo_indptr: torch.Tensor
    kv_indptr: torch.Tensor
    indices: torch.Tensor
    last: torch.Tensor | None
    max_q: int
    max_k: int
    window_left: int
    window_right: int
    num_kv_splits: int
    workspace: torch.Tensor


class MLAWork(NamedTuple):
    """Persistent work records, including the zero-worker case. No CSR options."""

    indices: torch.Tensor
    last: torch.Tensor | None
    work_indptr: torch.Tensor
    work_info: torch.Tensor
    split_output: torch.Tensor | None
    split_lse: torch.Tensor | None


class MLAFP8(NamedTuple):
    """Declare OCP per tensor. Pass None explicitly for unused encodings/scales."""

    q_encoding: str | None
    kv_encoding: str
    out_encoding: str | None
    q_scale: torch.Tensor | None
    kv_scale: torch.Tensor | None
    v_scale: torch.Tensor | None
    out_scale: torch.Tensor | None


def _int32(name, x, low=-2**31):
    _check(type(x) is int and low <= x <= _MAX, f"invalid INT32 {name}")


def _tensor(name, x, dtype=None, *, rank=None, shapes=None):
    # H d468a999 bridge/tensor.cuh:60-98 and mla/common.cuh:54-80.
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"{name} must be a tensor")
    if dtype is not None and x.dtype != dtype:
        raise TypeError(f"{name} must have dtype {dtype}")
    _check(x.layout == torch.strided and not x.is_neg() and x.is_contiguous(),
           f"{name} must be contiguous without a negative bit")
    _check(1 <= x.ndim <= 4 and (rank is None or x.ndim == rank), f"invalid {name} rank")
    _check(shapes is None or tuple(x.shape) in shapes, f"invalid {name} shape")
    size = x.element_size()
    for d in reversed(x.shape):
        size *= d
        _check(d <= _MAX and size < 2**63, f"{name} extent overflow")


def _check_lse(lse, layout, t, h):
    # H bridge/mla.cuh:21,105 defaults to token_major, mla/common.cuh:105
    # defaults to head_major. Both forward and reduction require a choice.
    if layout == "token_major":
        shapes = ((t, h), (t, 1, h), (t, 1, h, 1))
    elif layout == "head_major":
        shapes = ((h, t),)
    else:
        raise ValueError("lse_layout must be token_major or head_major")
    if lse is not None:
        _tensor("lse", lse, torch.float32, shapes=shapes)


def _records(name, x, width):
    _tensor(name, x, torch.int32)
    _check((x.ndim == 1 and x.numel() % width == 0) or
           (x.ndim == 2 and x.size(1) == width), f"invalid {name} record width")
    return x.numel() // width


def _partials(values, logs, h):
    # H mla/work.cuh:22-40. Partial LSE is slot-major in both final layouts.
    _tensor("split_output", values, torch.float32)
    n = values.size(0)
    if values.ndim == 3:
        _check(values.size(1) % h == 0 and values.size(2) == 512, "invalid flat split_output")
        m = values.size(1) // h
    else:
        _check(values.ndim == 4 and values.shape[2:] == (h, 512), "invalid split_output")
        m = values.size(1)
    _check(m > 0 and n * m <= _MAX, "invalid split_output token capacity")
    _tensor("split_lse", logs, torch.float32,
            shapes=((n, m * h), (n, m * h, 1), (n, m, h), (n, m, h, 1)))


def _schedule(kind, sched, t, h, pages, page, v40):
    # H bridge/mla.cuh:32-53,61-100 and mla/common.cuh:200-229. Check the
    # selected public signature, never infer it from an optional work pointer.
    expected = MLACSR if kind == "csr" else MLAWork
    if type(sched) is not expected:
        raise TypeError(f"{kind} requires {expected.__name__}")
    _tensor("indices", sched.indices, torch.int32, rank=1)
    if sched.last is None:
        _check(page == 1, "last is required for page sizes greater than one")
    else:
        _tensor("last", sched.last, torch.int32, rank=1)
        _check(sched.last.numel() > 0, "last requires a positive batch size")
    if kind == "csr":
        _tensor("qo_indptr", sched.qo_indptr, torch.int32, rank=1)
        b = sched.qo_indptr.numel() - 1
        _check(b > 0, "invalid qo_indptr length")
        _tensor("kv_indptr", sched.kv_indptr, torch.int32, shapes=((b + 1,),))
        _check(sched.last is None or sched.last.numel() == b, "invalid last length")
        _int32("max_q", sched.max_q, 1)
        _int32("max_k", sched.max_k)
        _int32("window_left", sched.window_left)
        _int32("window_right", sched.window_right)
        _int32("num_kv_splits", sched.num_kv_splits, 0)
        active = min(t, b * sched.max_q)
        _check(active * h <= _MAX, "query grid overflow")
        # H mla/kernel.cuh:19-21,40 and mla/v40.cuh:491-493. Bound the grid
        # at the smallest tile height, including a padded single-query batch.
        tile = 1 if v40 else 4
        grid = b * ((h + tile - 1) // tile) if sched.max_q == 1 else active * h // tile + b
        _check(grid <= _MAX, "CSR grid overflow")
        # H mla/kernel.cuh:35-36,70-79 and mla/v40.cuh:479-488. A supplied
        # buffer bounds splitting and bypasses the internal workspace lease.
        _tensor("workspace", sched.workspace, torch.float32, rank=1)
    else:
        # H mla/work.cuh:109-121 and mla/v40.cuh:529-541. One prefix element
        # represents zero workers, and still requires a valid record array.
        _check(t * h <= _MAX and (v40 or pages * page <= _MAX), "work grid overflow")
        _tensor("work_indptr", sched.work_indptr, torch.int32, rank=1)
        _check(sched.work_indptr.numel() >= 1, "empty work_indptr")
        _records("work_info", sched.work_info, 8)
        if sched.split_output is not None or sched.split_lse is not None:
            _partials(sched.split_output, sched.split_lse, h)


def _ocp(name, x, encoding, *, half, e5m2):
    # H README.md:58,414 and bridge/tensor.cuh:14-16,42-44. Never infer
    # E4M3FN vs E5M2 from D's single AITER_DTYPE_fp8 tag. Reject FNUZ.
    if half and x.dtype in (torch.bfloat16, torch.float16) and encoding is None:
        return
    if encoding == "ocp_e4m3fn" and x.dtype == getattr(torch, "float8_e4m3fn", None):
        return
    if e5m2 and encoding == "ocp_e5m2" and x.dtype == getattr(torch, "float8_e5m2", None):
        return
    raise TypeError(f"invalid {name} dtype or OCP encoding")


def _scales(q, kv, out, fp8, h):
    # H mla/fp8.cuh:11-14 and mla/common.cuh:246-255. None explicitly means
    # identity for q/kv/out and reuse of kv_scale for v_scale.
    if type(fp8) is not MLAFP8:
        raise TypeError("native FP8 requires MLAFP8")
    _ocp("q", q, fp8.q_encoding, half=True, e5m2=True)
    _ocp("kv", kv, fp8.kv_encoding, half=False, e5m2=True)
    _ocp("out", out, fp8.out_encoding, half=True, e5m2=False)
    for name in ("kv_scale", "v_scale", "q_scale", "out_scale"):
        x = getattr(fp8, name)
        if x is None:
            continue
        if name == "q_scale":
            _check(fp8.q_encoding is not None, "q_scale requires an FP8 query")
        if name == "out_scale":
            _check(fp8.out_encoding is not None, "out_scale requires an FP8 output")
        shapes = ((1,), (h,)) if name in ("q_scale", "out_scale") else ((1,),)
        _tensor(name, x, torch.float32, shapes=shapes)


def _packed_nope(q, kv, spec):
    # H README.md:457-459 and mla/v40.cuh:36,94,168. A 512 B record is
    # 448 E4M3FN bytes + 14 E8M0 bytes + 50 padding bytes. D's planar
    # dsv4_gather_upconvert.py:83-88 (584 B/token) cannot be sliced or viewed.
    _check(spec == "ocp_e4m3fn_e8m0x14", "invalid v4.0 NoPE format")
    for name, x in (("query_nope", q), ("kv_nope", kv)):
        _ocp(name, x, "ocp_e4m3fn", half=False, e5m2=False)
        _check(x._base is None and x.storage_offset() == 0 and
               x.untyped_storage().nbytes() == x.numel(),
               f"{name} requires dedicated packed storage, no views")


def _validate_buffers(tensors, writes):
    # H mla/common.cuh:160-169, mla/work.cuh:118-120. Split buffers are
    # inputs to reduction, but outputs of persistent attention.
    outputs = tuple(tensors[k] for k in writes if tensors.get(k) is not None)
    _check(not any(x.requires_grad for x in outputs), "outputs cannot require gradients")
    bridge.storage(tuple(x for k, x in tensors.items() if k not in writes), outputs)


def _invoke(entry, tensors, params):
    out = tensors["out"]
    if not out.is_cuda:
        raise ValueError("HipKittens MLA requires HCU device tensors")
    bridge.launch(_MLA, out.device, (entry, {**tensors, **params}))


def _attention(version, entry, q, kv, out, sched, lse, lse_layout, softmax_scale, causal,
               *, fp8=None, rope=None):
    bridge.enabled()
    if version != "v32":
        bridge.require_gfx938(q)
    # H bridge/mla.cuh:64,77,90, mla/common.cuh:102 and mla/v40.cuh:13.
    # Match the exact FP32 launch factor, including callers passing rounded FP32.
    v40 = version == "v40"
    factor = 1 / math.sqrt(512) if v40 else 1 / 24
    _check(type(softmax_scale) is float and 0 < softmax_scale < 1 and
           struct.pack("f", softmax_scale) == struct.pack("f", factor),
           f"softmax_scale must equal {factor} for {version}")
    _check(type(causal) is bool, "causal must be boolean")
    # H mla/common.cuh:194-206,216-222. Packed Q and paged KV share the
    # input width. The result is always a 512-element latent vector.
    _tensor("q", q, rank=3)
    t, h, width = q.shape
    _check(t and h and width == (512 if v40 else 576), "invalid query shape")
    _tensor("out", out, shapes=((t, h, 512),))
    _tensor("kv", kv)
    _check(kv.ndim in (3, 4) and kv.size(1) > 0 and kv.shape[2:] in ((width,), (1, width)),
           "invalid paged KV shape")
    pages, page = kv.shape[:2]
    _check_lse(lse, lse_layout, t, h)
    _schedule(entry, sched, t, h, pages, page, v40)
    tensors = dict(q=q, kv=kv, out=out, lse=lse)
    params = dict(lse_layout=lse_layout, softmax_scale=softmax_scale, causal=causal)
    tensors.update(indices=sched.indices, last=sched.last)
    if entry == "csr":
        tensors.update(qo_indptr=sched.qo_indptr, kv_indptr=sched.kv_indptr,
                       workspace=sched.workspace)
        params.update(max_q=sched.max_q, max_k=sched.max_k, window_left=sched.window_left,
                      window_right=sched.window_right, num_kv_splits=sched.num_kv_splits)
    else:
        tensors.update(work_indptr=sched.work_indptr, work_info=sched.work_info,
                       split_output=sched.split_output, split_lse=sched.split_lse)
    if version == "v32":
        if q.dtype not in (torch.bfloat16, torch.float16) or not q.dtype == kv.dtype == out.dtype:
            raise TypeError("v3.2 requires matching BF16 or FP16 q, kv and out")
    elif version == "v32_fp8":
        _scales(q, kv, out, fp8, h)
        tensors.update(q_scale=fp8.q_scale, kv_scale=fp8.kv_scale,
                       v_scale=fp8.v_scale, out_scale=fp8.out_scale)
        params.update(q_encoding=fp8.q_encoding, kv_encoding=fp8.kv_encoding,
                      out_encoding=fp8.out_encoding)
    else:
        # H mla/v40.cuh:448-461. Four buffers with independent RoPE storage.
        qr, kr, sink, fmt = rope
        _packed_nope(q, kv, fmt)
        if out.dtype != torch.bfloat16:
            raise TypeError("v4.0 requires BF16 output")
        _tensor("query_rope", qr, torch.bfloat16, shapes=((t, h, 64),))
        _tensor("kv_rope", kr, torch.bfloat16,
                shapes=((pages, page, 64), (pages, page, 1, 64)))
        if sink is not None:
            _tensor("sink", sink, torch.float32, shapes=((h,),))
        tensors.update(query_rope=qr, kv_rope=kr, sink=sink)
        params["nope_format"] = fmt
    _validate_buffers(tensors, ("out", "lse", "workspace", "split_output", "split_lse"))
    _invoke(f"{version}_{entry}", tensors, params)


def hk_mla_v32_csr(q, kv, out, *, csr: MLACSR, lse, lse_layout, softmax_scale, causal):
    """Write BF16/FP16 v3.2 CSR output and optional FP32 LSE in place."""
    _attention("v32", "csr", q, kv, out, csr, lse, lse_layout, softmax_scale, causal)


def hk_mla_v32_work(q, kv, out, *, work: MLAWork, lse, lse_layout, softmax_scale, causal):
    """Run a persistent v3.2 work list. Reduce partial rows separately."""
    _attention("v32", "work", q, kv, out, work, lse, lse_layout, softmax_scale, causal)


def hk_mla_v32_fp8_csr(q, kv, out, *, csr: MLACSR, fp8: MLAFP8, lse, lse_layout,
                       softmax_scale, causal):
    """gfx938 CSR with OCP FP8 KV and explicit input/output encodings."""
    _attention("v32_fp8", "csr", q, kv, out, csr, lse, lse_layout, softmax_scale, causal, fp8=fp8)


def hk_mla_v32_fp8_work(q, kv, out, *, work: MLAWork, fp8: MLAFP8, lse, lse_layout,
                        softmax_scale, causal):
    """gfx938 persistent work with OCP FP8 KV."""
    _attention("v32_fp8", "work", q, kv, out, work, lse, lse_layout, softmax_scale, causal, fp8=fp8)


def hk_mla_v40_csr(query_nope, query_rope, kv_nope, kv_rope, out, *, csr: MLACSR,
                   nope_format, sink, lse, lse_layout, softmax_scale, causal):
    """gfx938 v4.0 CSR. Require dedicated 512-byte NoPE records and BF16 RoPE."""
    _attention("v40", "csr", query_nope, kv_nope, out, csr, lse, lse_layout,
               softmax_scale, causal, rope=(query_rope, kv_rope, sink, nope_format))


def hk_mla_v40_work(query_nope, query_rope, kv_nope, kv_rope, out, *, work: MLAWork,
                    nope_format, sink, lse, lse_layout, softmax_scale, causal):
    """gfx938 v4.0 persistent work. The caller owns both partial buffers."""
    _attention("v40", "work", query_nope, kv_nope, out, work, lse, lse_layout,
               softmax_scale, causal, rope=(query_rope, kv_rope, sink, nope_format))


def hk_mla_reduce_work_splits(split_output, split_lse, out, reduce_indptr, final_map,
                              partial_map, *, lse, lse_layout, out_encoding, out_scale):
    """Reduce H partials on the current stream using the forward LSE layout."""
    bridge.enabled()
    if out_encoding is not None or getattr(out, "dtype", None) == torch.float8_e4m3fn:
        bridge.require_gfx938(split_output)
    # H bridge/mla.cuh:103-119 and mla/work.cuh:190-208,230-243.
    _tensor("out", out, rank=3)
    t, h, width = out.shape
    _check(width == 512 and 0 < t * h <= _MAX, "invalid reduction output")
    _ocp("out", out, out_encoding, half=True, e5m2=False)
    _check_lse(lse, lse_layout, t, h)
    _partials(split_output, split_lse, h)
    _tensor("reduce_indptr", reduce_indptr, torch.int32, rank=1)
    _tensor("partial_map", partial_map, torch.int32, rank=1)
    tiles = _records("final_map", final_map, 2)
    _check(reduce_indptr.numel() == tiles + 1 and tiles * h <= _MAX, "invalid reduce grid")
    if out_scale is not None:
        _check(out_encoding is not None, "out_scale requires an FP8 output")
        _tensor("out_scale", out_scale, torch.float32, shapes=((1,), (h,)))
    tensors = dict(split_output=split_output, split_lse=split_lse, out=out, lse=lse,
                   reduce_indptr=reduce_indptr, final_map=final_map, partial_map=partial_map,
                   out_scale=out_scale)
    _validate_buffers(tensors, ("out", "lse"))
    _invoke("reduce_work_splits", tensors,
            dict(lse_layout=lse_layout, out_encoding=out_encoding))
