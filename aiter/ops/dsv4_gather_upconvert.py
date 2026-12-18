# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
from typing import Optional

from torch import Tensor

from ..jit.core import compile_ops

__all__ = ["dsv4_gather_upconvert_compact_k_cache_paged"]


@compile_ops("module_dsv4_gather_upconvert")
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
    reuse_group: int = 1,
    out_lengths: Optional[Tensor] = None,
) -> None:
    """Gather packed DSV4 paged KV caches into BF16 and write compact indices.

    Caches are uint8 ``[pages, page_size, 1, 584]`` with compact inner strides
    (``stride(0) >= page_size * 584``). Each page is stored planar:
    ``page_size * 576`` bytes of token data (448 bytes OCP FP8 E4M3FN NoPE +
    128 bytes BF16 RoPE) followed by ``page_size * 8`` bytes of scales (7 bytes
    UE8M0, one per 64 NoPE elements, plus 1 pad byte).

    ``swa_cache`` uses ``page_size=256``. ``extra_page_size`` must be one of
    ``2, 64, 128, 256``. Indices are contiguous int32 ``[Q, K]``, lengths are
    contiguous int32 with ``Q`` elements (clamped to ``[0, Ka]`` and
    ``[0, Kb]`` for gathering and indexing), ``out`` is contiguous bfloat16 with
    ``Q * (Ka + Kb) * 512`` elements, and ``compact_indices`` is contiguous
    int32 with ``Q * (Ka + Kb)`` elements.

    ``reuse_group=1`` disables reuse. For groups of 5 or 6, SWA column ``c``
    is compared with the group leader's column ``c`` (5) or
    ``(c + q % 6) % Ka`` (6). If both columns are in their valid prefixes and
    refer to the same valid slot, the follower writes only ``compact_indices``
    pointing to the leader's row. Extra keys are never shared. When
    ``Q * (Ka + Kb) > 0``, ``Q`` must be divisible by ``reuse_group``, and
    only group 6 requires ``Ka >= 5``.

    When ``out_lengths`` is provided (contiguous int32 with ``Q`` elements,
    non-overlapping with ``swa_lengths`` and ``extra_lengths``), writes
    ``out_lengths[q] = swa_lengths[q] + extra_lengths[q]`` (raw unclamped
    two's-complement int32 sum) in the same launch when ``Ka + Kb > 0``.

    Supported targets: ``gfx936`` and ``gfx938`` compiled with ``aicc`` using
    AITER's default ``-fgpu-flush-denormals-to-zero``. On ``gfx938``, hardware
    FP8 conversion emits qNaN payloads ``0x7ff0``/``0xfff0`` (vs
    ``0x7fc0``/``0xffc0`` on ``gfx936``).
    """
    ...
