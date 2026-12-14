# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Accuracy, FP32 checkpoint snapshot, NULL slot 0, and HIP Graph replay tests
for `aiter.ck_gdn_prefill_slot`."""

from __future__ import annotations

import pytest
import torch

import aiter


def _build_chunk_meta(lengths: list[int], device: torch.device):
    cu = [0]
    chunk_indices = []
    chunk_offsets = [0]
    for seq_idx, length in enumerate(lengths):
        cu.append(cu[-1] + length)
        n_chunks = (length + 63) // 64
        for c in range(n_chunks):
            chunk_indices.append([seq_idx, c])
        chunk_offsets.append(chunk_offsets[-1] + n_chunks)
    return (
        torch.tensor(cu, dtype=torch.int64, device=device),
        torch.tensor(chunk_indices, dtype=torch.int64, device=device),
        torch.tensor(chunk_offsets, dtype=torch.int64, device=device),
    )


def _make_inputs(lengths: list[int], seed: int = 42):
    torch.manual_seed(seed)
    dev = torch.device("cuda")
    total_t = sum(lengths)
    q = torch.randn((total_t, 16, 128), dtype=torch.bfloat16, device=dev) * 0.25
    k = torch.randn((total_t, 16, 128), dtype=torch.bfloat16, device=dev) * 0.25
    v = torch.randn((total_t, 32, 128), dtype=torch.bfloat16, device=dev) * 0.25
    g = -torch.rand((total_t, 32), dtype=torch.float32, device=dev) * 0.5
    beta = torch.rand((total_t, 32), dtype=torch.float32, device=dev) * 0.5
    cu, c_idx, c_off = _build_chunk_meta(lengths, dev)
    return q, k, v, g, beta, cu, c_idx, c_off


def test_ck_gdn_prefill_slot_cold_warm_and_checkpoint():
    dev = torch.device("cuda")
    lengths = [192, 135, 256]
    q, k, v, g, beta, cu, c_idx, c_off = _make_inputs(lengths, seed=101)
    total_t = sum(lengths)
    num_chunks = c_idx.shape[0]

    # Reference via dense ck_gdn_prefill (seq 0 cold, seq 1 warm, seq 2 cold)
    init_dense = torch.zeros((3, 32, 128, 128), dtype=torch.float32, device=dev)
    init_dense[1].normal_(0.0, 0.1)
    ref_out, ref_final = aiter.ck_gdn_prefill(
        q, k, v, g, beta,
        initial_state=init_dense,
        cu_seqlens=cu,
        use_g=True,
        use_exp2=False,
        transpose_state=True,
        output_final_state=True,
    )

    # Prefix-cut reference for checkpoint at offset=128 of seq 0 and offset=64 of seq 2
    ref_cp0_out, ref_cp0_state = aiter.ck_gdn_prefill(
        q[:128], k[:128], v[:128], g[:128], beta[:128],
        use_g=True, use_exp2=False, transpose_state=True, output_final_state=True,
    )
    s2 = cu[2].item()
    ref_cp2_out, ref_cp2_state = aiter.ck_gdn_prefill(
        q[s2 : s2 + 64], k[s2 : s2 + 64], v[s2 : s2 + 64],
        g[s2 : s2 + 64], beta[s2 : s2 + 64],
        use_g=True, use_exp2=False, transpose_state=True, output_final_state=True,
    )

    # Slot pool: slot 0 is NULL (must stay untouched), live slots = [2, 5, 7], cp slots = [3, 0, 8]
    pool = torch.zeros((10, 32, 128, 128), dtype=torch.float32, device=dev)
    pool[0].fill_(123.0)
    pool[5].copy_(init_dense[1])
    state_slots = torch.tensor([2, 5, 7], dtype=torch.int32, device=dev)
    has_history = torch.tensor([False, True, False], dtype=torch.bool, device=dev)
    cp_offsets = torch.tensor([128, 0, 64], dtype=torch.int64, device=dev)
    cp_slots = torch.tensor([3, 0, 8], dtype=torch.int64, device=dev)

    ws = aiter.ck_gdn_prefill_slot_alloc_workspace(total_t, num_chunks, h_v=32, device=dev)
    out = aiter.ck_gdn_prefill_slot(
        q, k, v, g, beta, cu, c_idx, c_off,
        pool, state_slots, has_history,
        checkpoint_offsets=cp_offsets,
        checkpoint_slots=cp_slots,
        workspace=ws,
    )
    torch.cuda.synchronize()

    assert torch.allclose(out.float(), ref_out.float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(pool[2], ref_final[0], atol=5e-3, rtol=5e-3)
    assert torch.allclose(pool[5], ref_final[1], atol=5e-3, rtol=5e-3)
    assert torch.allclose(pool[7], ref_final[2], atol=5e-3, rtol=5e-3)
    assert torch.allclose(pool[3], ref_cp0_state[0], atol=5e-3, rtol=5e-3)
    assert torch.allclose(pool[8], ref_cp2_state[0], atol=5e-3, rtol=5e-3)
    assert torch.equal(pool[0], torch.full_like(pool[0], 123.0))


def test_ck_gdn_prefill_slot_hip_graph_replay():
    dev = torch.device("cuda")
    lengths = [256, 128]
    q, k, v, g, beta, cu, c_idx, c_off = _make_inputs(lengths, seed=202)
    total_t = sum(lengths)
    num_chunks = c_idx.shape[0]

    pool_eager = torch.zeros((6, 32, 128, 128), dtype=torch.float32, device=dev)
    pool_graph = torch.zeros((6, 32, 128, 128), dtype=torch.float32, device=dev)
    state_slots = torch.tensor([1, 2], dtype=torch.int32, device=dev)
    has_history = torch.tensor([False, False], dtype=torch.bool, device=dev)
    cp_offsets = torch.tensor([128, 64], dtype=torch.int64, device=dev)
    cp_slots = torch.tensor([3, 4], dtype=torch.int64, device=dev)
    ws = aiter.ck_gdn_prefill_slot_alloc_workspace(total_t, num_chunks, h_v=32, device=dev)

    out_eager = aiter.ck_gdn_prefill_slot(
        q, k, v, g, beta, cu, c_idx, c_off,
        pool_eager, state_slots, has_history,
        checkpoint_offsets=cp_offsets, checkpoint_slots=cp_slots, workspace=ws,
    )
    torch.cuda.synchronize()

    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        out_graph = aiter.ck_gdn_prefill_slot(
            q, k, v, g, beta, cu, c_idx, c_off,
            pool_graph, state_slots, has_history,
            checkpoint_offsets=cp_offsets, checkpoint_slots=cp_slots, workspace=ws,
        )
    for _ in range(10):
        pool_graph.zero_()
        cg.replay()
    torch.cuda.synchronize()

    assert torch.equal(out_eager, out_graph)
    assert torch.equal(pool_eager, pool_graph)


if __name__ == "__main__":
    test_ck_gdn_prefill_slot_cold_warm_and_checkpoint()
    test_ck_gdn_prefill_slot_hip_graph_replay()
    print("ALL PASS: test_ck_gdn_slot_checkpoint")
