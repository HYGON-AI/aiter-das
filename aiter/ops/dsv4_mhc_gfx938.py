# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Preallocated gfx938 mHC ops (LightOp PR #261 + packed120/q11 patch).

Packed-weight caching requires explicit SGLANG_HCU_MHC_PACK120=1 (frozen weights).
Use clear_mhc_packed_weight_cache() or refresh_mhc_packed_weight(w) on updates.
"""

from ..jit import core

MD_NAME = "module_dsv4_mhc_gfx938"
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


def hc_boundary_partial_wave4_out(
    x, residual, post, comb, pre, weight, residual_out, y, part_mix, part_sq
) -> bool:
    mod = _MOD if _MOD is not None else _get_mod()
    return mod.hc_boundary_partial_wave4_out(
        x, residual, post, comb, pre, weight, residual_out, y, part_mix, part_sq
    )


def rmsnorm_int8_sinkhorn_out(
    x, weight, part_mix, part_sq, hc_scale, hc_base, out_norm, out_q,
    out_scale, pre, post, comb, eps, rms_eps, hc_eps,
) -> bool:
    mod = _MOD if _MOD is not None else _get_mod()
    return mod.rmsnorm_int8_sinkhorn_out(
        x, weight, part_mix, part_sq, hc_scale, hc_base, out_norm, out_q,
        out_scale, pre, post, comb, eps, rms_eps, hc_eps,
    )


def clear_mhc_packed_weight_cache() -> None:
    """Clear cached packed mHC weights (call before eager weight reload)."""
    mod = _MOD if _MOD is not None else _get_mod()
    mod.clear_mhc_packed_weight_cache()


def refresh_mhc_packed_weight(weight) -> bool:
    """Repack and overwrite the cached mHC buffer in place for graph replay."""
    mod = _MOD if _MOD is not None else _get_mod()
    return mod.refresh_mhc_packed_weight(weight)


__all__ = [
    "hc_boundary_partial_wave4_out",
    "rmsnorm_int8_sinkhorn_out",
    "clear_mhc_packed_weight_cache",
    "refresh_mhc_packed_weight",
]
