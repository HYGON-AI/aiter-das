# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""DSV4 FP8->BF16 paged KV gather/upconvert (migrated from lightop 391a6b76)."""

from torch import Tensor

from ..jit.core import compile_ops, get_module

MD_NAME = "module_dsv4_gather_upconvert"
_MOD = None


def _get_mod():
    global _MOD
    if _MOD is None:
        _MOD = get_module(MD_NAME)
    return _MOD


def _load_or_build(fc_name: str, fallback, *args):
    try:
        mod = _get_mod()
    except ModuleNotFoundError:
        fallback(*args)
        mod = _get_mod()
    return getattr(mod, fc_name)(*args)


@compile_ops(MD_NAME, fc_name="dsv4_gather_upconvert_combined_k_cache_paged")
def _jit_combined(
    swa_cache: Tensor,
    swa_indices: Tensor,
    swa_lengths: Tensor,
    extra_cache: Tensor,
    extra_indices: Tensor,
    extra_lengths: Tensor,
    out: Tensor,
    compact: Tensor,
    extra_page_size: int,
) -> None: ...


@compile_ops(MD_NAME, fc_name="dsv4_gather_upconvert_query_reuse_k_cache_paged")
def _jit_query_reuse(
    swa_cache: Tensor,
    swa_indices: Tensor,
    swa_lengths: Tensor,
    extra_cache: Tensor,
    extra_indices: Tensor,
    extra_lengths: Tensor,
    out: Tensor,
    compact: Tensor,
    extra_page_size: int,
    group: int,
) -> None: ...


@compile_ops(MD_NAME, fc_name="dsv4_gather_upconvert_k_cache_paged")
def _jit_single(
    cache: Tensor,
    indices: Tensor,
    lengths: Tensor,
    dst: Tensor,
    compact: Tensor,
    page_size: int,
) -> None: ...


@compile_ops(MD_NAME, fc_name="dsv4_gather_upconvert_dual_k_cache_paged")
def _jit_dual(
    swa_cache: Tensor,
    swa_indices: Tensor,
    swa_lengths: Tensor,
    swa_dst: Tensor,
    swa_compact: Tensor,
    swa_page_size: int,
    extra_cache: Tensor,
    extra_indices: Tensor,
    extra_lengths: Tensor,
    extra_dst: Tensor,
    extra_compact: Tensor,
    extra_page_size: int,
) -> None: ...


@compile_ops(MD_NAME, fc_name="dsv4_gather_upconvert_dedup_k_cache_paged")
def _jit_dedup(
    cache: Tensor,
    indices: Tensor,
    lengths: Tensor,
    dst: Tensor,
    compact: Tensor,
    page_size: int,
    owner_map: Tensor,
    epoch: Tensor,
) -> None: ...


@compile_ops(MD_NAME, fc_name="dsv4_gather_upconvert_dual_dedup_k_cache_paged")
def _jit_dual_dedup(
    swa_cache: Tensor,
    swa_indices: Tensor,
    swa_lengths: Tensor,
    swa_dst: Tensor,
    swa_compact: Tensor,
    swa_page_size: int,
    swa_owner_map: Tensor,
    swa_epoch: Tensor,
    extra_cache: Tensor,
    extra_indices: Tensor,
    extra_lengths: Tensor,
    extra_dst: Tensor,
    extra_compact: Tensor,
    extra_page_size: int,
    extra_owner_map: Tensor,
    extra_epoch: Tensor,
) -> None: ...


def dsv4_gather_upconvert_combined_k_cache_paged(
    swa_cache: Tensor,
    swa_indices: Tensor,
    swa_lengths: Tensor,
    extra_cache: Tensor,
    extra_indices: Tensor,
    extra_lengths: Tensor,
    out: Tensor,
    compact: Tensor,
    extra_page_size: int,
) -> None:
    if _MOD is not None:
        return _MOD.dsv4_gather_upconvert_combined_k_cache_paged(
            swa_cache, swa_indices, swa_lengths, extra_cache, extra_indices,
            extra_lengths, out, compact, extra_page_size)
    return _load_or_build(
        "dsv4_gather_upconvert_combined_k_cache_paged", _jit_combined,
        swa_cache, swa_indices, swa_lengths, extra_cache, extra_indices,
        extra_lengths, out, compact, extra_page_size)


def dsv4_gather_upconvert_query_reuse_k_cache_paged(
    swa_cache: Tensor,
    swa_indices: Tensor,
    swa_lengths: Tensor,
    extra_cache: Tensor,
    extra_indices: Tensor,
    extra_lengths: Tensor,
    out: Tensor,
    compact: Tensor,
    extra_page_size: int,
    group: int,
) -> None:
    if _MOD is not None:
        return _MOD.dsv4_gather_upconvert_query_reuse_k_cache_paged(
            swa_cache, swa_indices, swa_lengths, extra_cache, extra_indices,
            extra_lengths, out, compact, extra_page_size, group)
    return _load_or_build(
        "dsv4_gather_upconvert_query_reuse_k_cache_paged", _jit_query_reuse,
        swa_cache, swa_indices, swa_lengths, extra_cache, extra_indices,
        extra_lengths, out, compact, extra_page_size, group)


def dsv4_gather_upconvert_k_cache_paged(
    cache: Tensor,
    indices: Tensor,
    lengths: Tensor,
    dst: Tensor,
    compact: Tensor,
    page_size: int,
) -> None:
    if _MOD is not None:
        return _MOD.dsv4_gather_upconvert_k_cache_paged(
            cache, indices, lengths, dst, compact, page_size)
    return _load_or_build(
        "dsv4_gather_upconvert_k_cache_paged", _jit_single,
        cache, indices, lengths, dst, compact, page_size)


def dsv4_gather_upconvert_dual_k_cache_paged(
    swa_cache: Tensor,
    swa_indices: Tensor,
    swa_lengths: Tensor,
    swa_dst: Tensor,
    swa_compact: Tensor,
    swa_page_size: int,
    extra_cache: Tensor,
    extra_indices: Tensor,
    extra_lengths: Tensor,
    extra_dst: Tensor,
    extra_compact: Tensor,
    extra_page_size: int,
) -> None:
    if _MOD is not None:
        return _MOD.dsv4_gather_upconvert_dual_k_cache_paged(
            swa_cache, swa_indices, swa_lengths, swa_dst, swa_compact,
            swa_page_size, extra_cache, extra_indices, extra_lengths,
            extra_dst, extra_compact, extra_page_size)
    return _load_or_build(
        "dsv4_gather_upconvert_dual_k_cache_paged", _jit_dual,
        swa_cache, swa_indices, swa_lengths, swa_dst, swa_compact,
        swa_page_size, extra_cache, extra_indices, extra_lengths,
        extra_dst, extra_compact, extra_page_size)


def dsv4_gather_upconvert_dedup_k_cache_paged(
    cache: Tensor,
    indices: Tensor,
    lengths: Tensor,
    dst: Tensor,
    compact: Tensor,
    page_size: int,
    owner_map: Tensor,
    epoch: Tensor,
) -> None:
    if _MOD is not None:
        return _MOD.dsv4_gather_upconvert_dedup_k_cache_paged(
            cache, indices, lengths, dst, compact, page_size, owner_map, epoch)
    return _load_or_build(
        "dsv4_gather_upconvert_dedup_k_cache_paged", _jit_dedup,
        cache, indices, lengths, dst, compact, page_size, owner_map, epoch)


def dsv4_gather_upconvert_dual_dedup_k_cache_paged(
    swa_cache: Tensor,
    swa_indices: Tensor,
    swa_lengths: Tensor,
    swa_dst: Tensor,
    swa_compact: Tensor,
    swa_page_size: int,
    swa_owner_map: Tensor,
    swa_epoch: Tensor,
    extra_cache: Tensor,
    extra_indices: Tensor,
    extra_lengths: Tensor,
    extra_dst: Tensor,
    extra_compact: Tensor,
    extra_page_size: int,
    extra_owner_map: Tensor,
    extra_epoch: Tensor,
) -> None:
    if _MOD is not None:
        return _MOD.dsv4_gather_upconvert_dual_dedup_k_cache_paged(
            swa_cache, swa_indices, swa_lengths, swa_dst, swa_compact,
            swa_page_size, swa_owner_map, swa_epoch, extra_cache,
            extra_indices, extra_lengths, extra_dst, extra_compact,
            extra_page_size, extra_owner_map, extra_epoch)
    return _load_or_build(
        "dsv4_gather_upconvert_dual_dedup_k_cache_paged", _jit_dual_dedup,
        swa_cache, swa_indices, swa_lengths, swa_dst, swa_compact,
        swa_page_size, swa_owner_map, swa_epoch, extra_cache,
        extra_indices, extra_lengths, extra_dst, extra_compact,
        extra_page_size, extra_owner_map, extra_epoch)


def dsv4_gather_upconvert_compact_k_cache_paged(
    swa_cache: Tensor,
    swa_indices: Tensor,
    swa_lengths: Tensor,
    extra_cache: Tensor,
    extra_indices: Tensor,
    extra_lengths: Tensor,
    out: Tensor,
    compact_indices: Tensor,
    extra_page_size: int,
    *,
    reuse_group: int = 1,
) -> None:
    if reuse_group == 1:
        return dsv4_gather_upconvert_combined_k_cache_paged(
            swa_cache, swa_indices, swa_lengths, extra_cache, extra_indices,
            extra_lengths, out, compact_indices, extra_page_size)
    if reuse_group not in (5, 6):
        raise ValueError("reuse_group must be 1, 5 or 6")
    return dsv4_gather_upconvert_query_reuse_k_cache_paged(
        swa_cache, swa_indices, swa_lengths, extra_cache, extra_indices,
        extra_lengths, out, compact_indices, extra_page_size, reuse_group)


__all__ = [
    "dsv4_gather_upconvert_combined_k_cache_paged",
    "dsv4_gather_upconvert_query_reuse_k_cache_paged",
    "dsv4_gather_upconvert_compact_k_cache_paged",
    "dsv4_gather_upconvert_k_cache_paged",
    "dsv4_gather_upconvert_dual_k_cache_paged",
    "dsv4_gather_upconvert_dedup_k_cache_paged",
    "dsv4_gather_upconvert_dual_dedup_k_cache_paged",
]
