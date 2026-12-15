# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Pure-HIP Graph-capturable 2-GPU HSW IPC AllGatherv & ReduceScatterv."""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.distributed as dist
from torch import Tensor

from ..jit.core import compile_ops


@compile_ops("module_ipc_agrs", fc_name="ipc_alloc_uncached")
def ipc_alloc_uncached(nbytes: int, handle_out: Tensor) -> int: ...


@compile_ops("module_ipc_agrs", fc_name="ipc_open_handle")
def ipc_open_handle(handle_in: Tensor) -> int: ...


@compile_ops("module_ipc_agrs", fc_name="ipc_close_handle")
def ipc_close_handle(ptr: int) -> None: ...


@compile_ops("module_ipc_agrs", fc_name="ipc_free_uncached")
def ipc_free_uncached(ptr: int) -> None: ...


@compile_ops("module_ipc_agrs", fc_name="ipc_all_gather_2gpu")
def ipc_all_gather_2gpu(
    inputs: list[Tensor],
    outputs: list[Tensor],
    data_buf0: int,
    data_buf1: int,
    flag_buf0: int,
    flag_buf1: int,
    call_cnts: Tensor,
    s0: int,
    s1: int,
    slot_bytes: int,
    region_bytes: int,
    rank: int,
    nblocks: int = 32,
) -> None: ...


@compile_ops("module_ipc_agrs", fc_name="ipc_reduce_scatter_bf16_2gpu")
def ipc_reduce_scatter_bf16_2gpu(
    input: Tensor,
    output: Tensor,
    data_buf0: int,
    data_buf1: int,
    flag_buf0: int,
    flag_buf1: int,
    call_cnts: Tensor,
    s0: int,
    s1: int,
    slot_bytes: int,
    region_bytes: int,
    rank: int,
    nblocks: int = 32,
) -> None: ...


@compile_ops("module_ipc_agrs", fc_name="ipc_masked_moe_sum_rs_bf16_2gpu")
def ipc_masked_moe_sum_rs_bf16_2gpu(
    second: Tensor,
    topk_ids: Tensor,
    expert_map: Optional[Tensor],
    output: Tensor,
    data_buf0: int,
    data_buf1: int,
    flag_buf0: int,
    flag_buf1: int,
    call_cnts: Tensor,
    s0: int,
    s1: int,
    global_num_experts: int,
    slot_bytes: int,
    region_bytes: int,
    rank: int,
    nblocks: int = 32,
) -> None: ...


@compile_ops("module_ipc_agrs", fc_name="ipc_quant_ag_2gpu")
def ipc_quant_ag_2gpu(
    in_bf16: Tensor,
    in_w: Tensor,
    in_ids: Tensor,
    out_q: Tensor,
    out_scale: Tensor,
    out_w: Tensor,
    out_ids: Tensor,
    data_buf0: int,
    data_buf1: int,
    flag_buf0: int,
    flag_buf1: int,
    call_cnts: Tensor,
    s0: int,
    s1: int,
    slot_bytes: int,
    region_bytes: int,
    rank: int,
    nblocks: int = 32,
) -> None: ...


class IpcAgRs2Gpu:
    """Self-contained 2-GPU HSW P2P IPC AllGatherv / ReduceScatterv communicator.

    Uses double-buffered uncached IPC buffers (``slot = call & 1``) with per-block
    monotonic call counters so all operations require only a single system-scope
    release/acquire signal per call and are 100% CUDA/HIP Graph capturable.
    """

    def __init__(
        self,
        rank: int,
        cpu_group: dist.ProcessGroup,
        *,
        region_bytes: int = 4 * 1024 * 1024,
        nblocks: int = 32,
        device: Optional[torch.device] = None,
    ) -> None:
        if rank not in (0, 1):
            raise ValueError(f"IpcAgRs2Gpu requires rank in (0, 1), got {rank}")
        self.rank = int(rank)
        self.peer = 1 - self.rank
        self.region_bytes = int(region_bytes)
        self.slot_bytes = self.region_bytes * 2
        self.nblocks = int(nblocks)
        self.device = torch.device(f"cuda:{torch.cuda.current_device()}") if device is None else device
        self._closed = False

        data_bytes = 2 * self.slot_bytes
        flag_bytes = 2 * self.nblocks * 8

        self.data_ptrs = self._share_buf(data_bytes, cpu_group)
        self.flag_ptrs = self._share_buf(flag_bytes, cpu_group)
        self.call_cnts = torch.zeros(self.nblocks, dtype=torch.int64, device=self.device)

    def _share_buf(self, nbytes: int, cpu_group: dist.ProcessGroup) -> list[int]:
        local_handle = torch.empty(64, dtype=torch.uint8, device="cpu")
        local_ptr = ipc_alloc_uncached(nbytes, local_handle)
        handles: list[Optional[Tensor]] = [None, None]
        dist.all_gather_object(handles, local_handle, group=cpu_group)
        ptrs = [0, 0]
        for r in (0, 1):
            if r == self.rank:
                ptrs[r] = local_ptr
            else:
                assert handles[r] is not None
                ptrs[r] = ipc_open_handle(handles[r])
        dist.barrier(group=cpu_group)
        return ptrs

    def all_gather(
        self,
        inputs: Sequence[Tensor],
        outputs: Sequence[Tensor],
        sizes: tuple[int, int],
        nblocks: Optional[int] = None,
    ) -> None:
        ipc_all_gather_2gpu(
            list(inputs),
            list(outputs),
            self.data_ptrs[0],
            self.data_ptrs[1],
            self.flag_ptrs[0],
            self.flag_ptrs[1],
            self.call_cnts,
            int(sizes[0]),
            int(sizes[1]),
            self.slot_bytes,
            self.region_bytes,
            self.rank,
            self.nblocks if nblocks is None else int(nblocks),
        )

    def reduce_scatter(
        self,
        input: Tensor,
        output: Tensor,
        sizes: tuple[int, int],
        nblocks: Optional[int] = None,
    ) -> None:
        ipc_reduce_scatter_bf16_2gpu(
            input,
            output,
            self.data_ptrs[0],
            self.data_ptrs[1],
            self.flag_ptrs[0],
            self.flag_ptrs[1],
            self.call_cnts,
            int(sizes[0]),
            int(sizes[1]),
            self.slot_bytes,
            self.region_bytes,
            self.rank,
            self.nblocks if nblocks is None else int(nblocks),
        )

    def masked_moe_sum_reduce_scatter(
        self,
        second: Tensor,
        topk_ids: Tensor,
        expert_map: Optional[Tensor],
        output: Tensor,
        sizes: tuple[int, int],
        global_num_experts: int,
        nblocks: Optional[int] = None,
    ) -> None:
        ipc_masked_moe_sum_rs_bf16_2gpu(
            second,
            topk_ids,
            expert_map,
            output,
            self.data_ptrs[0],
            self.data_ptrs[1],
            self.flag_ptrs[0],
            self.flag_ptrs[1],
            self.call_cnts,
            int(sizes[0]),
            int(sizes[1]),
            int(global_num_experts),
            self.slot_bytes,
            self.region_bytes,
            self.rank,
            self.nblocks if nblocks is None else int(nblocks),
        )

    def quant_all_gather(
        self,
        in_bf16: Tensor,
        in_w: Tensor,
        in_ids: Tensor,
        out_q: Tensor,
        out_scale: Tensor,
        out_w: Tensor,
        out_ids: Tensor,
        sizes: tuple[int, int],
        nblocks: Optional[int] = None,
    ) -> None:
        ipc_quant_ag_2gpu(
            in_bf16,
            in_w,
            in_ids,
            out_q,
            out_scale,
            out_w,
            out_ids,
            self.data_ptrs[0],
            self.data_ptrs[1],
            self.flag_ptrs[0],
            self.flag_ptrs[1],
            self.call_cnts,
            int(sizes[0]),
            int(sizes[1]),
            self.slot_bytes,
            self.region_bytes,
            self.rank,
            self.nblocks if nblocks is None else int(nblocks),
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        ipc_close_handle(self.data_ptrs[self.peer])
        ipc_close_handle(self.flag_ptrs[self.peer])
        ipc_free_uncached(self.data_ptrs[self.rank])
        ipc_free_uncached(self.flag_ptrs[self.rank])

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


__all__ = [
    "IpcAgRs2Gpu",
    "ipc_all_gather_2gpu",
    "ipc_alloc_uncached",
    "ipc_close_handle",
    "ipc_free_uncached",
    "ipc_masked_moe_sum_rs_bf16_2gpu",
    "ipc_open_handle",
    "ipc_quant_ag_2gpu",
    "ipc_reduce_scatter_bf16_2gpu",
]
