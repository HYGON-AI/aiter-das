# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Tests & GPU-Graph A/B benchmark for `moe_map_and_sort_fwd`."""

import statistics
import pytest
import torch

import aiter
from aiter.ops.moe_sorting import moe_map_and_sort_fwd


@pytest.mark.parametrize("use_emap,E_local", [(True, 128), (False, 256)])
@pytest.mark.parametrize("id_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("M", [1, 4, 16, 64, 128, 192])
def test_moe_map_and_sort_accuracy(use_emap: bool, E_local: int, id_dtype, M: int):
    torch.manual_seed(42 + M * 7 + (1 if use_emap else 0))
    device = torch.device("cuda")
    K, E_global, block_m = 8, 256, 32
    topk_ids = torch.randint(0, E_global, (M, K), device=device, dtype=id_dtype)
    topk_weights = torch.rand((M, K), device=device, dtype=torch.float32)

    emap = None
    if use_emap:
        emap = torch.full((E_global,), -1, device=device, dtype=torch.int32)
        emap[:E_local] = torch.arange(E_local, device=device, dtype=torch.int32)

    domain = E_local if use_emap else E_global
    cap = M * K + domain * block_m
    o_ids = torch.full((cap,), -999, device=device, dtype=torch.int32)
    o_w = torch.full((cap,), -1.0, device=device, dtype=torch.float32)
    o_exp = torch.full(((cap + block_m - 1) // block_m,), -999, device=device, dtype=torch.int32)
    o_pos = torch.full((2 * domain,), -999, device=device, dtype=torch.int32)
    o_cnt = torch.full((1,), -999, device=device, dtype=torch.int32)

    moe_map_and_sort_fwd(
        topk_ids, topk_weights, emap, o_ids, o_w, o_exp, o_pos, o_cnt,
        E_global, domain, block_m,
    )
    torch.cuda.synchronize()

    ids_cpu = topk_ids.cpu().tolist()
    w_cpu = topk_weights.cpu().tolist()
    emap_cpu = emap.cpu().tolist() if emap is not None else None
    bins = [[] for _ in range(domain)]
    for tok in range(M):
        for slot in range(K):
            gid = ids_cpu[tok][slot]
            le = emap_cpu[gid] if emap_cpu is not None else gid
            if 0 <= le < domain:
                bins[le].append((tok | (slot << 24), w_cpu[tok][slot]))

    expected_total = 0
    expected_exp_tiles = []
    for e in range(domain):
        cnt = len(bins[e])
        pad = ((cnt + block_m - 1) // block_m) * block_m if cnt > 0 else 0
        expected_total += pad
        expected_exp_tiles.extend([e] * (pad // block_m))

    got_total = int(o_cnt.item())
    assert got_total == expected_total
    assert o_exp[:got_total // block_m].cpu().tolist() == expected_exp_tiles

    pad_id = M | (K << 24)
    o_ids_cpu = o_ids[:got_total].cpu().tolist()
    o_w_cpu = o_w[:got_total].cpu().tolist()
    o_pos_cpu = o_pos.cpu().tolist()
    cur = 0
    for e in range(domain):
        cnt = len(bins[e])
        pad = ((cnt + block_m - 1) // block_m) * block_m if cnt > 0 else 0
        assert o_pos_cpu[e] == cnt
        assert o_pos_cpu[domain + e] == cur
        if cnt > 0:
            assert sorted(zip(o_ids_cpu[cur:cur + cnt], o_w_cpu[cur:cur + cnt])) == sorted(bins[e])
            for p in range(cnt, pad):
                assert o_ids_cpu[cur + p] == pad_id and o_w_cpu[cur + p] == 0.0
        cur += pad


def test_moe_map_and_sort_graph_replay():
    device = torch.device("cuda")
    torch.manual_seed(123)
    M, K, E_global, E_local, block_m = 64, 8, 256, 128, 32
    topk_ids = torch.randint(0, E_global, (M, K), device=device, dtype=torch.int32)
    topk_weights = torch.rand((M, K), device=device, dtype=torch.float32)
    emap = torch.full((E_global,), -1, device=device, dtype=torch.int32)
    emap[:E_local] = torch.arange(E_local, device=device, dtype=torch.int32)

    cap = M * K + E_local * block_m
    o_ids = torch.empty(cap, device=device, dtype=torch.int32)
    o_w = torch.empty(cap, device=device, dtype=torch.float32)
    o_exp = torch.empty((cap + block_m - 1) // block_m, device=device, dtype=torch.int32)
    o_pos = torch.empty(2 * E_local, device=device, dtype=torch.int32)
    o_cnt = torch.empty(1, device=device, dtype=torch.int32)

    for _ in range(3):
        moe_map_and_sort_fwd(topk_ids, topk_weights, emap, o_ids, o_w, o_exp, o_pos, o_cnt, E_global, E_local, block_m)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        moe_map_and_sort_fwd(topk_ids, topk_weights, emap, o_ids, o_w, o_exp, o_pos, o_cnt, E_global, E_local, block_m)

    def snap():
        cnt = int(o_cnt.item())
        pos = o_pos.cpu().tolist()
        ids_c, w_c = o_ids[:cnt].cpu().tolist(), o_w[:cnt].cpu().tolist()
        return (
            cnt, pos, o_exp[:cnt // block_m].cpu().tolist(),
            [sorted(zip(ids_c[pos[E_local + e]:pos[E_local + e] + pos[e]],
                        w_c[pos[E_local + e]:pos[E_local + e] + pos[e]])) for e in range(E_local)],
        )

    g.replay()
    torch.cuda.synchronize()
    s0 = snap()
    for _ in range(50):
        g.replay()
    torch.cuda.synchronize()
    assert snap() == s0


def test_moe_map_and_sort_input_validation():
    device = torch.device("cuda")
    M, K, E_global, E_local, block_m = 4, 8, 256, 128, 32
    topk_ids = torch.randint(0, E_global, (M, K), device=device, dtype=torch.int32)
    topk_weights = torch.rand((M, K), device=device, dtype=torch.float32)
    emap = torch.full((E_global,), -1, device=device, dtype=torch.int32)
    cap = M * K + E_local * block_m
    o_ids = torch.empty(cap, device=device, dtype=torch.int32)
    o_w = torch.empty(cap, device=device, dtype=torch.float32)
    o_exp = torch.empty((cap + block_m - 1) // block_m, device=device, dtype=torch.int32)
    o_pos = torch.empty(2 * E_local, device=device, dtype=torch.int32)
    o_cnt = torch.empty(1, device=device, dtype=torch.int32)

    # expert_map shorter than global_num_experts
    with pytest.raises(RuntimeError):
        moe_map_and_sort_fwd(
            topk_ids, topk_weights, emap[:-1].contiguous(), o_ids, o_w, o_exp, o_pos, o_cnt,
            E_global, E_local, block_m,
        )
    # undersized sorted_token_ids
    with pytest.raises(RuntimeError):
        moe_map_and_sort_fwd(
            topk_ids, topk_weights, emap, torch.empty(16, device=device, dtype=torch.int32),
            o_w, o_exp, o_pos, o_cnt, E_global, E_local, block_m,
        )
    # undersized tokens_positions_per_expert
    with pytest.raises(RuntimeError):
        moe_map_and_sort_fwd(
            topk_ids, topk_weights, emap, o_ids, o_w, o_exp,
            torch.empty(E_local, device=device, dtype=torch.int32), o_cnt,
            E_global, E_local, block_m,
        )


def test_moe_map_and_sort_empty_batch():
    device = torch.device("cuda")
    K, E_global, E_local, block_m = 8, 256, 128, 32
    topk_ids = torch.empty((0, K), device=device, dtype=torch.int32)
    topk_weights = torch.empty((0, K), device=device, dtype=torch.float32)
    o_ids = torch.empty(1, device=device, dtype=torch.int32)
    o_w = torch.empty(1, device=device, dtype=torch.float32)
    o_exp = torch.empty(1, device=device, dtype=torch.int32)
    o_pos = torch.full((2 * E_local,), 77, device=device, dtype=torch.int32)
    o_cnt = torch.full((1,), 99, device=device, dtype=torch.int32)

    moe_map_and_sort_fwd(
        topk_ids, topk_weights, None, o_ids, o_w, o_exp, o_pos, o_cnt,
        E_global, E_local, block_m,
    )
    torch.cuda.synchronize()
    assert int(o_cnt.item()) == 0
    assert torch.all(o_pos == 0)


def run_benchmark():
    device = torch.device("cuda")
    K, E_global, E_local, block_m = 8, 256, 128, 32
    emap = torch.full((E_global,), -1, device=device, dtype=torch.int32)
    emap[:E_local] = torch.arange(E_local, device=device, dtype=torch.int32)

    print("=== EP2 Paired GPU-Graph A/B (E_global=256, E_local=128, K=8, block_m=32) ===")
    print(f"{'M':>6s} {'Ref(us)':>10s} {'Ours(us)':>10s} {'Speedup':>9s}")
    for M in (4, 16, 32, 64, 128, 160, 192):
        topk_ids = torch.randint(0, E_global, (M, K), device=device, dtype=torch.int32)
        topk_weights = torch.rand((M, K), device=device, dtype=torch.float32)
        cap_o = M * K + E_local * block_m
        cap_r = M * K + (E_local + 1) * block_m
        o_ids = torch.empty(cap_o, device=device, dtype=torch.int32)
        o_w = torch.empty(cap_o, device=device, dtype=torch.float32)
        o_exp = torch.empty((cap_o + block_m - 1) // block_m, device=device, dtype=torch.int32)
        o_pos = torch.empty(2 * E_local, device=device, dtype=torch.int32)
        o_cnt = torch.empty(1, device=device, dtype=torch.int32)
        r_ids = torch.empty(cap_r, device=device, dtype=torch.int32)
        r_w = torch.empty(cap_r, device=device, dtype=torch.float32)
        r_exp = torch.empty((cap_r + block_m - 1) // block_m, device=device, dtype=torch.int32)
        r_pos = torch.empty(2 * (E_local + 1), device=device, dtype=torch.int32)
        r_cnt = torch.empty(1, device=device, dtype=torch.int32)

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

        t_ref = _time(lambda: aiter.moe_sorting_fwd(
            torch.where(emap[topk_ids.to(torch.int64)] >= 0, emap[topk_ids.to(torch.int64)], E_local).to(torch.int32),
            topk_weights, r_ids, r_w, r_exp, r_pos, r_cnt, None, E_local + 1, block_m, None,
        ))
        t_ours = _time(lambda: moe_map_and_sort_fwd(
            topk_ids, topk_weights, emap, o_ids, o_w, o_exp, o_pos, o_cnt, E_global, E_local, block_m,
        ))
        print(f"{M:6d} {t_ref:10.2f} {t_ours:10.2f} {t_ref / t_ours:8.2f}x")


if __name__ == "__main__":
    run_benchmark()
