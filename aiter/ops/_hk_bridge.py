# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Shared HipKittens checks. Cache extensions, never tensor addresses."""
import math
import os
from ctypes import c_float

import torch

from ..jit import core

HALF = (torch.float16, torch.bfloat16)
_modules = {}


def enabled():
    if os.getenv("AITER_ENABLE_HIPKITTENS") != "1":
        raise RuntimeError("requires AITER_ENABLE_HIPKITTENS=1")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def finite(x):
    check(type(x) in (int, float) and math.isfinite(c_float(x).value), "expected finite FP32")


def tensor(x, types, *shape, dense=True):
    if not isinstance(x, torch.Tensor) or x.dtype not in types:
        raise TypeError(f"expected tensor of dtype {types}")
    check(x.layout == torch.strided and not x.is_neg(), "invalid layout or negative bit")
    check(x.ndim == len(shape) and all(0 < n < 2**31 and d in (None, n)
          for n, d in zip(x.shape, shape)), f"expected positive INT32 shape {shape}")
    check(not dense or x.is_contiguous(), "expected contiguous tensor")
    return x.shape


def storage(reads, writes, *, inplace=None, fake=False):
    # H train/common.cuh:67-88 includes padding between rows in the byte span.
    spans = []
    device = writes[0].device
    for i, x in enumerate((*writes, *reads)):
        if x is None:
            continue
        check(x.device == device, "expected same device")
        if not x.numel():  # MLA permits empty work records.
            continue
        unit = x.element_size()
        size = (1 + sum((n-1)*s for n, s in zip(x.shape, x.stride()))) * unit
        buf = x.untyped_storage()
        off = x.storage_offset() * unit
        check(0 < size < 2**63 and off + size <= buf.nbytes(), "invalid byte span")
        if fake or x.is_meta:
            key, ptr = buf._cdata, off
        else:
            key, ptr = None, x.data_ptr()
            check(ptr and ptr % unit == 0 and ptr + size < 2**64, "invalid address")
        for other, lo, hi in spans:
            if key == other and ptr < hi and lo < ptr + size:
                check(x is inplace and ptr == lo and x.stride() == writes[0].stride(),
                      "overlap requires exact in-place CE layout")
        if i < len(writes):
            spans.append((key, ptr, ptr + size))


def _load(name):
    # Call the extension directly, without develop=True argument conversion.
    reason = core._hk_bridge_skip_reason(name)
    if reason:
        raise RuntimeError(reason)
    if core.AITER_REBUILD and name not in core.rebuilded_list:
        core.rebuilded_list.append(name)
    else:
        try:
            return core.get_module(name)
        except ModuleNotFoundError as exc:
            if exc.name not in (name, f"{core.__package__}.{name}"):
                raise
    cfg = core.get_args_of_build(name)
    if cfg.pop("skip_if"):
        raise RuntimeError(core._hk_bridge_skip_reason(name) or f"cannot build {name}")
    cfg.pop("hip_clang_path")
    cfg["md_name"] = name
    core.build_module(**cfg)
    return core.get_module(name)


def require_gfx938(x):
    # Check the input before touching outputs, including on warm cache hits.
    if isinstance(x, torch.Tensor) and x.device.type == "cuda":
        props = torch.cuda.get_device_properties(x.device)
        if getattr(props, "gcnArchName", "").split(":")[0] != "gfx938":
            raise RuntimeError("native FP8 and MLA v4.0 require gfx938")


def launch(name, device, *steps):
    enabled()
    if device.type == "meta":
        return
    check(device.type == "cuda" and device.index is not None, "expected indexed HCU device")
    check(name in core._HK_BRIDGE_TARGETS, f"unknown HipKittens extension: {name}")
    with torch.cuda.device(device):
        stream = torch.cuda.current_stream(device)
        check(stream.device == device, "stream device mismatch")
        props = torch.cuda.get_device_properties(device)
        arch = getattr(props, "gcnArchName", "").split(":")[0]
        if (arch not in core._HK_BRIDGE_TARGETS[name] or arch != core.get_gfx()
                or core.get_configured_gfx() not in ("native", arch)):
            raise RuntimeError(f"incompatible {name} device {arch}")
        if name == "module_hk_bridge_mla":
            # H mla/common.cuh:123-135 also checks properties absent from Torch.
            wave = getattr(props, "warp_size", None)
            units = getattr(props, "multi_processor_count", None)
            if (isinstance(wave, int) and wave != 64) or (isinstance(units, int) and units <= 0):
                raise RuntimeError("HipKittens MLA requires a Wave64 device with active CUs")
        key = name, device.index
        ext = _modules.get(key)
        if ext is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(f"warm up {name} before capture")
            ext = _load(name)
        if getattr(ext, "build_arch", None) != arch:
            raise RuntimeError(f"{name} build_arch mismatch, use a fresh AITER_JIT_DIR")
        _modules[key] = ext
        # Check every export before the first write of a multi-step MoE launch.
        calls = [(getattr(ext, op, None), args) for op, args in steps]
        if not all(callable(fn) for fn, _ in calls):
            raise RuntimeError(f"incomplete {name}, use a fresh AITER_JIT_DIR")
        for fn, args in calls:
            fn(stream_ptr=stream.cuda_stream, **args)
