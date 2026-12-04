# SPDX-License-Identifier: MIT
# Modifications Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Tiled INT8 MoE projections for head width 256 and expert width 2560. HIP implementation tuned and validated on gfx936."""

from typing import List
from torch import Tensor

from ..jit.core import compile_ops

MD_NAME = "module_tiled_moe_w8a8_gfx936"


@compile_ops(MD_NAME)
def quantize_dynamic_down_tiles(
    x: Tensor,
    q: Tensor,
    scale: Tensor,
    experts: Tensor,
    starts: Tensor,
    ends: Tensor,
    inverse: Tensor,
    tile_base: int,
    active: int,
    bm: int = 64,
    pack_k: int = 0,
) -> None: ...


@compile_ops(MD_NAME)
def gate_up(
    qx: Tensor,
    xs: Tensor,
    wg: Tensor,
    wgs: Tensor,
    wu: Tensor,
    wus: Tensor,
    hidden: Tensor,
    experts: Tensor,
    starts: Tensor,
    ends: Tensor,
    tile_base: int,
    active: int,
    per_channel: bool = True,
    static_sq: bool = False,
    skip_expert: int = -1,
) -> None: ...


@compile_ops(MD_NAME)
def down_project_scatter(
    qh: Tensor,
    sh: Tensor,
    wd: Tensor,
    wds: Tensor,
    output: Tensor,
    prob: Tensor,
    route: Tensor,
    experts: Tensor,
    starts: Tensor,
    ends: Tensor,
    tile_base: int,
    active: int,
    per_channel: bool = True,
    skip_expert: int = -1,
) -> None: ...


@compile_ops(MD_NAME)
def route_tiles(
    offsets: Tensor,
    routes: int,
    experts: int,
    bm: int = 64,
) -> List[Tensor]: ...


@compile_ops(MD_NAME)
def quantize_dynamic_in_tiles(
    x: Tensor,
    q: Tensor,
    scale: Tensor,
    gather: Tensor,
    experts: Tensor,
    starts: Tensor,
    ends: Tensor,
    inverse: Tensor,
    tile_base: int,
    active: int,
    heads: int,
    eph: int,
    bm: int = 64,
) -> None: ...


@compile_ops(MD_NAME)
def fused_gate_up_quant_down(
    qx: Tensor,
    xs: Tensor,
    wg: Tensor,
    wgs: Tensor,
    wu: Tensor,
    wus: Tensor,
    invd: Tensor,
    qh: Tensor,
    sh: Tensor,
    experts: Tensor,
    starts: Tensor,
    ends: Tensor,
    tile_base: int,
    active: int,
    per_channel: bool = True,
    static_sq: bool = False,
    skip_expert: int = -1,
) -> None: ...


@compile_ops(MD_NAME)
def top6_route_reduce(
    routed: Tensor,
    output: Tensor,
    sequence: int,
    heads: int,
) -> None: ...
