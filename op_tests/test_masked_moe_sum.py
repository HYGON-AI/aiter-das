# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Tests & GPU-Graph A/B benchmark for `masked_moe_sum`."""

import statistics
import pytest
import torch

import aiter
from aiter.ops.moe_op import masked_moe_sum


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("id_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("M", [1, 4, 16, 64, 256])
def test_masked_moe_sum_bit_exact_and_nan_poison(dtype, id_dtype, M: int):
    torch.manual_seed(77 + M)
    device = torch.device("cuda")
    top_k, H, E_global, E_local = 8, 2048, 256, 128

    topk_ids = torch.randint(0, E_global, (M, top_k), device=device, dtype=id_dtype)
    if M >= 4:
        topk_ids[0, 0] = -1
        topk_ids[1, top_k - 1] = E_global

    emap = torch.full((E_global,), -1, device=device, dtype=torch.int32)
    emap[:E_local] = torch.arange(E_local, device=device, dtype=torch.int32)

    valid_mask = (topk_ids >= 0) & (topk_ids < E_global)
    safe_ids = torch.where(valid_mask, topk_ids.to(torch.int64), torch.zeros_like(topk_ids, dtype=torch.int64))
    local_mask = valid_mask & (emap[safe_ids] >= 0)

    vals = torch.randn((M, top_k, H), device=device, dtype=dtype)
    second_clean = torch.zeros((M, top_k, H), device=device, dtype=dtype)
    second_clean[local_mask] = vals[local_mask]

    second_poison = torch.full((M, top_k, H), float("nan"), device=device, dtype=dtype)
    second_poison[local_mask] = vals[local_mask]

    out_ref = torch.empty((M, H), device=device, dtype=dtype)
    aiter.moe_sum(second_clean, out_ref)

    out_ours = torch.empty((M, H), device=device, dtype=dtype)
    masked_moe_sum(second_poison, topk_ids, emap, out_ours, E_global)
    torch.cuda.synchronize()

    ref_fp32 = second_clean.float().sum(dim=1).to(dtype)
    assert not torch.isnan(out_ours).any()
    assert torch.equal(out_ours, ref_fp32)
    # aiter.moe_sum accumulates in bf16/fp16 (up to 1-2 ULPs vs exact FP32 reduction)
    torch.testing.assert_close(out_ours, out_ref, atol=1e-1, rtol=2e-2)


def test_masked_moe_sum_graph_replay():
    device = torch.device("cuda")
    torch.manual_seed(321)
    M, top_k, H, E_global, E_local = 64, 8, 2048, 256, 128
    topk_ids = torch.randint(0, E_global, (M, top_k), device=device, dtype=torch.int32)
    emap = torch.full((E_global,), -1, device=device, dtype=torch.int32)
    emap[:E_local] = torch.arange(E_local, device=device, dtype=torch.int32)
    second = torch.randn((M, top_k, H), device=device, dtype=torch.bfloat16)
    out = torch.empty((M, H), device=device, dtype=torch.bfloat16)

    for _ in range(3):
        masked_moe_sum(second, topk_ids, emap, out, E_global)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        masked_moe_sum(second, topk_ids, emap, out, E_global)
    g.replay()
    torch.cuda.synchronize()
    ref = out.clone()
    for _ in range(50):
        g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, ref)


def test_masked_moe_sum_short_expert_map_raises():
    device = torch.device("cuda")
    M, top_k, H, E_global = 4, 8, 2048, 256
    second = torch.randn((M, top_k, H), device=device, dtype=torch.bfloat16)
    topk_ids = torch.randint(0, E_global, (M, top_k), device=device, dtype=torch.int32)
    short_emap = torch.zeros((E_global - 1,), device=device, dtype=torch.int32)
    out = torch.empty((M, H), device=device, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError):
        masked_moe_sum(second, topk_ids, short_emap, out, E_global)


def test_masked_moe_sum_large_m_exceeds_grid_y():
    """Verify M > 65535 succeeds without hitting HIP grid.y limit (M is mapped to grid.x)."""
    device = torch.device("cuda")
    M, top_k, H, E_global = 65537, 2, 16, 8
    second = torch.randn((M, top_k, H), device=device, dtype=torch.bfloat16)
    topk_ids = torch.randint(0, E_global, (M, top_k), device=device, dtype=torch.int32)
    emap = torch.tensor([0, 1, 2, 3, -1, -1, -1, -1], device=device, dtype=torch.int32)
    out = torch.full((M, H), float("nan"), device=device, dtype=torch.bfloat16)

    masked_moe_sum(second, topk_ids, emap, out, E_global)
    torch.cuda.synchronize()

    local_mask = emap[topk_ids.to(torch.int64)] >= 0
    clean = torch.where(local_mask.unsqueeze(-1), second, torch.zeros_like(second))
    ref = clean.float().sum(dim=1).to(torch.bfloat16)
    assert not torch.isnan(out).any()
    assert torch.equal(out, ref)


def run_benchmark():
    device = torch.device("cuda")
    top_k, H, E_global, E_local = 8, 2048, 256, 128
    emap = torch.full((E_global,), -1, device=device, dtype=torch.int32)
    emap[:E_local] = torch.arange(E_local, device=device, dtype=torch.int32)

    print("=== EP2 Paired GPU-Graph A/B (E=256, E_local=128, top_k=8, H=2048, BF16) ===")
    print(f"{'M':>6s} {'Zero+Sum(us)':>13s} {'SumOnly(us)':>12s} {'Ours(us)':>10s} {'vs Full':>9s} {'vs Sum':>9s}")
    for M in (32, 64, 128, 256, 512):
        topk_ids = torch.randint(0, E_global, (M, top_k), device=device, dtype=torch.int32)
        second = torch.randn((M, top_k, H), device=device, dtype=torch.bfloat16)
        out = torch.empty((M, H), device=device, dtype=torch.bfloat16)

        def _time(fn, inner=40, trials=15):
            for _ in range(5):
                fn()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(inner):
                    fn()
            s, e = torch.cuda.Event(True), torch.cuda.Event(True)
            vals = []
            for _ in range(trials):
                s.record()
                g.replay()
                e.record()
                e.synchronize()
                vals.append(s.elapsed_time(e) * 1000.0 / inner)
            return statistics.median(vals)

        t_full = _time(lambda: (second.zero_(), aiter.moe_sum(second, out)))
        t_sum = _time(lambda: aiter.moe_sum(second, out))
        t_ours = _time(lambda: masked_moe_sum(second, topk_ids, emap, out, E_global))
        print(f"{M:6d} {t_full:13.2f} {t_sum:12.2f} {t_ours:10.2f} {t_full/t_ours:8.2f}x {t_sum/t_ours:8.2f}x")


if __name__ == "__main__":
    run_benchmark()
