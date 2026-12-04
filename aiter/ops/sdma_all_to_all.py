# SPDX-License-Identifier: MIT
# Modifications Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Native hardware SDMA 8-GPU variable-length all_to_allv for gfx936."""

from __future__ import annotations

import gc
from typing import Optional, Sequence, Tuple, Union

import torch
import torch.distributed as dist
from torch import Tensor

from ..jit.core import get_module

MD_NAME = "module_sdma_all_to_all_gfx936"

_MIB = 1024 * 1024

# Disjoint byte-range slot layout inside a single 1,352 MiB (1.32 GiB) raw hipMalloc arena:
#   [   0 ..  784 MiB) : SLOT_QKV   (Packed QKV [<=535210, 6, 128] BF16)
#   [   0 ..  264 MiB) : SLOT_KV    (Split KV [<=540672, 2, 128] BF16)
#   [ 264 ..  784 MiB) : SLOT_Q     (Split Q [<=532480, 4, 128] BF16; disjoint from SLOT_KV)
#   [ 784 .. 1304 MiB) : SLOT_VIDEO (Return main sequence [<=532480, 4, 128] BF16)
#   [1304 .. 1352 MiB) : SLOT_TAIL  (Return tail sequence [<=49152, 4, 128] BF16)
SLOT_QKV = 0
SLOT_KV = 1
SLOT_Q = 2
SLOT_VIDEO = 3
SLOT_TAIL = 4

DEFAULT_ARENA_BYTES = 1352 * _MIB

_SLOT_TABLE: Tuple[Tuple[int, int], ...] = (
    (0 * _MIB, 784 * _MIB),     # SLOT_QKV
    (0 * _MIB, 264 * _MIB),     # SLOT_KV
    (264 * _MIB, 520 * _MIB),   # SLOT_Q
    (784 * _MIB, 520 * _MIB),   # SLOT_VIDEO
    (1304 * _MIB, 48 * _MIB),   # SLOT_TAIL
)

_EXT = None
_GROUP: Optional[dist.ProcessGroup] = None


def _ext():
    global _EXT
    if _EXT is None:
        _EXT = get_module(MD_NAME)
    return _EXT


def _slot_bounds(slot: int, arena_bytes: int) -> Tuple[int, int]:
    if slot < 0 or slot >= len(_SLOT_TABLE):
        raise ValueError(f"invalid SDMA slot {slot}; expected 0..{len(_SLOT_TABLE) - 1}")
    offset, limit = _SLOT_TABLE[slot]
    if offset + limit > arena_bytes:
        raise ValueError(
            f"SDMA slot {slot} [{offset}, +{limit}) exceeds initialized arena_bytes={arena_bytes}"
        )
    return offset, limit


def is_initialized() -> bool:
    return bool(_ext().is_initialized())


def arena_bytes() -> int:
    return int(_ext().arena_bytes())


def active_views() -> int:
    return int(_ext().active_views())


def init(group: dist.ProcessGroup, arena_bytes: int = DEFAULT_ARENA_BYTES) -> None:
    """Initialize 8-GPU raw hipMalloc IPC arena and uncached barrier flags (idempotent)."""
    global _GROUP
    ext = _ext()
    if ext.is_initialized():
        if int(ext.arena_bytes()) >= arena_bytes:
            if _GROUP is None:
                _GROUP = group
            return
        release(group)

    world_size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    if world_size != 8:
        raise ValueError(f"sdma_all_to_all requires world_size == 8, got {world_size}")

    arena_h, flags_h = ext.alloc_local(rank, world_size, int(arena_bytes))
    all_arena_h = [None] * world_size
    all_flags_h = [None] * world_size
    dist.all_gather_object(all_arena_h, arena_h, group=group)
    dist.all_gather_object(all_flags_h, flags_h, group=group)
    ext.open_peers(all_arena_h, all_flags_h)
    dist.barrier(group=group)
    _GROUP = group


def release(group: Optional[dist.ProcessGroup] = None) -> None:
    """Release 8-GPU raw hipMalloc IPC arena and uncached flags safely (idempotent)."""
    global _GROUP
    ext = _ext()
    if not ext.is_initialized():
        _GROUP = None
        return

    g = group if group is not None else _GROUP
    if g is None:
        raise RuntimeError("sdma_all_to_all.release() requires a valid ProcessGroup")

    if ext.active_views() > 0:
        gc.collect()
    ext.sync_and_check_idle()
    dist.barrier(group=g)
    ext.close_peers()
    dist.barrier(group=g)
    ext.free_local()
    dist.barrier(group=g)
    _GROUP = None


def _ensure_init(group: dist.ProcessGroup) -> int:
    ext = _ext()
    if not ext.is_initialized():
        init(group)
    return int(ext.rank())


def all_to_allv_gather_seq(
    input: Tensor,
    cp_split_sizes: Sequence[int],
    group: dist.ProcessGroup,
    *,
    slot: int = SLOT_QKV,
    row_offset: int = 0,
    async_op: bool = False,
    pre_barrier: bool = True,
    post_barrier: bool = True,
) -> Union[Tensor, Tuple[Tensor, object]]:
    """Scatter heads / gather seqlen: input [8*chunk_rows, ...] -> zero-copy recv [sum(cp_split_sizes), ...].

    Setting post_barrier=False omits the post-copy barrier; only safe when followed on the same
    FIFO sdma_stream by another op with post_barrier=True before any rank reads this view.
    """
    rank = _ensure_init(group)
    ext = _ext()
    splits = [int(x) for x in cp_split_sizes]
    if len(splits) != 8:
        raise ValueError(f"cp_split_sizes must have length 8, got {len(splits)}")
    rows = int(input.shape[0])
    if rows % 8 != 0:
        raise ValueError(f"all_to_allv_gather_seq requires input.shape[0] % 8 == 0, got {rows}")
    chunk_rows = rows // 8
    if row_offset < 0 or row_offset + chunk_rows > splits[rank]:
        raise ValueError(f"invalid gather chunk [{row_offset}, +{chunk_rows}) for rank split {splits[rank]}")
    prefix = sum(splits[:rank]) + int(row_offset)
    total_recv = sum(splits)
    slot_off, slot_lim = _slot_bounds(slot, int(ext.arena_bytes()))
    result, work = ext.all_to_allv_launch(
        input,
        None,
        [chunk_rows] * 8,
        [prefix] * 8,
        total_recv,
        slot_off,
        slot_lim,
        bool(async_op),
        bool(pre_barrier),
        bool(post_barrier),
    )
    return (result, work) if async_op else result


def all_to_allv_scatter_seq(
    input: Tensor,
    split_sizes: Sequence[int],
    group: dist.ProcessGroup,
    *,
    slot: int = SLOT_VIDEO,
    async_op: bool = False,
    pre_barrier: bool = True,
    post_barrier: bool = True,
) -> Union[Tensor, Tuple[Tensor, object]]:
    """Scatter seqlen / gather heads: input [sum(split_sizes), ...] -> zero-copy recv [8*split_sizes[rank], ...]."""
    rank = _ensure_init(group)
    ext = _ext()
    splits = [int(x) for x in split_sizes]
    if len(splits) != 8:
        raise ValueError(f"split_sizes must have length 8, got {len(splits)}")
    local_rows = splits[rank]
    dst_offsets = [rank * s for s in splits]
    slot_off, slot_lim = _slot_bounds(slot, int(ext.arena_bytes()))
    result, work = ext.all_to_allv_launch(
        input,
        None,
        splits,
        dst_offsets,
        8 * local_rows,
        slot_off,
        slot_lim,
        bool(async_op),
        bool(pre_barrier),
        bool(post_barrier),
    )
    return (result, work) if async_op else result


def all_to_all_equal(
    input: Tensor,
    group: dist.ProcessGroup,
    *,
    slot: int = SLOT_QKV,
    async_op: bool = False,
    pre_barrier: bool = True,
    post_barrier: bool = True,
) -> Union[Tensor, Tuple[Tensor, object]]:
    """Equal-split 8-GPU all_to_all: input [8*chunk, ...] -> zero-copy recv [8*chunk, ...]."""
    rank = _ensure_init(group)
    ext = _ext()
    rows = int(input.shape[0])
    if rows % 8 != 0:
        raise ValueError(f"all_to_all_equal requires input.shape[0] % 8 == 0, got {rows}")
    chunk = rows // 8
    slot_off, slot_lim = _slot_bounds(slot, int(ext.arena_bytes()))
    result, work = ext.all_to_allv_launch(
        input,
        None,
        [chunk] * 8,
        [rank * chunk] * 8,
        rows,
        slot_off,
        slot_lim,
        bool(async_op),
        bool(pre_barrier),
        bool(post_barrier),
    )
    return (result, work) if async_op else result


def all_to_allv(
    output: Optional[Tensor],
    input: Tensor,
    output_split_sizes: Optional[Sequence[int]],
    input_split_sizes: Optional[Sequence[int]],
    group: dist.ProcessGroup,
    *,
    dst_row_offsets: Optional[Sequence[int]] = None,
    slot: int = SLOT_QKV,
    async_op: bool = False,
    pre_barrier: bool = True,
    post_barrier: bool = True,
) -> Union[None, object, Tensor, Tuple[Tensor, object]]:
    """General 8-GPU SDMA all_to_allv (copy-out when output is Tensor, zero-copy view when output is None)."""
    rank = _ensure_init(group)
    ext = _ext()
    if input_split_sizes is None and output_split_sizes is None:
        rows = int(input.shape[0])
        if rows % 8 != 0:
            raise ValueError(f"equal-split all_to_allv requires input.shape[0] % 8 == 0, got {rows}")
        chunk = rows // 8
        in_splits = [chunk] * 8
        total_recv = rows
        dst_offs = [rank * chunk] * 8 if dst_row_offsets is None else [int(x) for x in dst_row_offsets]
    else:
        if input_split_sizes is None or output_split_sizes is None:
            raise ValueError("input_split_sizes and output_split_sizes must both be set or both None")
        in_splits = [int(x) for x in input_split_sizes]
        out_splits = [int(x) for x in output_split_sizes]
        if len(in_splits) != 8 or len(out_splits) != 8:
            raise ValueError("split_sizes must have length 8")
        total_recv = sum(out_splits)
        if dst_row_offsets is None:
            raise ValueError(
                "dst_row_offsets is required for general unequal all_to_allv "
                "(or use all_to_allv_gather_seq / all_to_allv_scatter_seq)"
            )
        dst_offs = [int(x) for x in dst_row_offsets]

    slot_off, slot_lim = _slot_bounds(slot, int(ext.arena_bytes()))
    result, work = ext.all_to_allv_launch(
        input,
        output,
        in_splits,
        dst_offs,
        total_recv,
        slot_off,
        slot_lim,
        bool(async_op),
        bool(pre_barrier),
        bool(post_barrier),
    )
    if output is not None:
        return work if async_op else None
    return (result, work) if async_op else result
