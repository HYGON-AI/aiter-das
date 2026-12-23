# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""PyTorch reference parity, CUDA Graph replay, and microbench for aiter dsv4_mhc_gfx938."""

from __future__ import annotations

import os
import sys
import torch

from aiter.ops.dsv4_mhc_gfx938 import (
    clear_mhc_packed_weight_cache,
    hc_boundary_partial_wave4_out,
    refresh_mhc_packed_weight,
    rmsnorm_int8_sinkhorn_out,
)

H, S, EPS = 5120, 80, 1e-6


def bench_eager_us(fn, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e) * 1000.0)
    times.sort()
    return times[len(times) // 2]


def bench_graph_us(fn, reps: int = 20, iters: int = 30) -> float:
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        g.replay()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e) * 1000.0 / reps)
    times.sort()
    return times[len(times) // 2]


def run_boundary_parity():
    print("=== mHC Boundary Partial Wave4 Parity ===")
    for m in (6, 96, 120, 192):
        clear_mhc_packed_weight_cache()
        prev_mix = None
        for pack_mode in ("0", "1"):
            os.environ["SGLANG_HCU_MHC_PACK120"] = pack_mode
            gen = torch.Generator().manual_seed(261 + m)
            x = torch.randint(-2, 3, (m, H), generator=gen).float()
            res = torch.randint(-2, 3, (m, 4, H), generator=gen).float()
            post = torch.full((m, 4), 0.5)
            comb = torch.eye(4).unsqueeze(0).expand(m, 4, 4).contiguous()
            pre = torch.full((m, 4), 0.25)
            w = torch.randint(-2, 3, (24, 4, H), generator=gen).float()

            x_d, r_d = x.bfloat16().cuda(), res.bfloat16().cuda()
            post_d, comb_d, pre_d = post.cuda(), comb.cuda(), pre.cuda()
            w_d = w.flatten(1).cuda()
            ro_d = torch.empty_like(r_d)
            y_d = torch.empty_like(x_d)
            mix_d = torch.empty(S, m, 24, device="cuda")
            sq_d = torch.empty(S, m, device="cuda")

            ok = hc_boundary_partial_wave4_out(
                x_d, r_d, post_d, comb_d, pre_d, w_d, ro_d, y_d, mix_d, sq_d
            )
            assert ok, f"hc_boundary_partial_wave4_out returned False for M={m} PACK120={pack_mode}"
            ref_ro = res + x.unsqueeze(1) * post.unsqueeze(-1)
            ref_y = (ref_ro * pre.unsqueeze(-1)).sum(1)
            ref_mix = torch.einsum("misk,nisk->smn", ref_ro.view(m, 4, S, 64), w.view(24, 4, S, 64))
            ref_sq = ref_ro.square().view(m, 4, S, 64).sum((1, 3)).T
            assert torch.equal(ro_d.cpu(), ref_ro.bfloat16()), f"ro mismatch M={m} PACK120={pack_mode}"
            assert torch.equal(y_d.cpu(), ref_y.bfloat16()), f"y mismatch M={m} PACK120={pack_mode}"
            assert torch.equal(mix_d.cpu(), ref_mix), f"mix mismatch M={m} PACK120={pack_mode}"
            assert torch.equal(sq_d.cpu(), ref_sq), f"sq mismatch M={m} PACK120={pack_mode}"

            if prev_mix is None:
                prev_mix = (ro_d.clone(), y_d.clone(), mix_d.clone(), sq_d.clone())
            else:
                assert torch.equal(ro_d, prev_mix[0])
                assert torch.equal(y_d, prev_mix[1])
                assert torch.equal(mix_d, prev_mix[2])
                assert torch.equal(sq_d, prev_mix[3])

            # Guard check: invalid shape returns False without mutating output
            mix_d.fill_(42.0)
            assert not hc_boundary_partial_wave4_out(
                x_d, r_d, post_d, comb_d, pre_d, w_d, ro_d, y_d, mix_d, sq_d[:-1]
            )
            assert (mix_d == 42.0).all()
            tile = "Rows=16" if (pack_mode == "1" and m <= 96) else ("Rows=32" if pack_mode == "1" else "wave4")
            print(f"  OK M={m:3d} (PACK120={pack_mode}, {tile})")


def run_sinkhorn_parity():
    print("=== RMSNorm INT8 Sinkhorn Parity (q11) ===")
    for m in (6, 96, 120, 192):
        gen = torch.Generator().manual_seed(361 + m)
        x = torch.randint(-3, 4, (m, H), generator=gen).bfloat16()
        w = torch.ones(H, dtype=torch.bfloat16)
        mix = torch.randn(S, m, 24, generator=gen)
        sq = torch.full((S, m), 256.0)
        scale = torch.tensor([0.05, 0.1, 0.15])
        base = torch.randn(24, generator=gen)
        inputs = [t.cuda() for t in (x, w, mix, sq, scale, base)]
        norm = torch.empty_like(inputs[0])
        q = torch.empty_like(norm, dtype=torch.int8)
        deq, pre, post, comb = [
            torch.empty(m, *sh, device="cuda") for sh in [(1,), (4,), (4,), (4, 4)]
        ]
        assert rmsnorm_int8_sinkhorn_out(*inputs, norm, q, deq, pre, post, comb, EPS, EPS, EPS)
        ref = (x.float() / (x.float().square().mean(1, keepdim=True) + EPS).sqrt()).bfloat16()
        peak = ref.float().abs().amax(1, keepdim=True)
        assert torch.equal(norm.cpu(), ref), f"norm mismatch M={m}"
        assert torch.equal(q.cpu(), (ref.float() * (127 / peak)).round().to(torch.int8)), f"q mismatch M={m}"
        torch.testing.assert_close(deq.cpu(), peak / 127, rtol=1e-5, atol=1e-6)
        logits = mix.sum(0) / (sq.sum(0)[:, None] / (4 * H) + EPS).sqrt()
        logits = logits * scale.repeat_interleave(torch.tensor([4, 4, 16])) + base
        torch.testing.assert_close(pre.cpu(), logits[:, :4].sigmoid() + EPS, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(post.cpu(), 2 * logits[:, 4:8].sigmoid(), rtol=1e-5, atol=1e-6)
        mat = logits[:, 8:].reshape(m, 4, 4).softmax(-1) + EPS
        for i in range(20):
            if i:
                mat = mat / (mat.sum(-1, keepdim=True) + EPS)
            mat = mat / (mat.sum(-2, keepdim=True) + EPS)
        torch.testing.assert_close(comb.cpu(), mat, rtol=1e-5, atol=1e-6)
        q.fill_(-128)
        assert not rmsnorm_int8_sinkhorn_out(*inputs, norm, q, deq, pre, post, comb, -1.0, EPS, EPS)
        assert (q == -128).all()
        print(f"  OK M={m:3d}")


def run_graph_and_bench():
    print("\n=== CUDA Graph Replay & Latency (gfx938) ===")
    os.environ["SGLANG_HCU_MHC_PACK120"] = "1"
    for m in (6, 96, 120, 192):
        x = torch.randn((m, H), device="cuda", dtype=torch.bfloat16)
        res = torch.randn((m, 4, H), device="cuda", dtype=torch.bfloat16)
        post = torch.full((m, 4), 0.5, device="cuda")
        comb = torch.eye(4, device="cuda").unsqueeze(0).expand(m, 4, 4).contiguous()
        pre = torch.full((m, 4), 0.25, device="cuda")
        w = torch.randn((24, 4 * H), device="cuda") * 0.01
        ro = torch.empty_like(res)
        y = torch.empty_like(x)
        mix = torch.empty(S, m, 24, device="cuda")
        sq = torch.empty(S, m, device="cuda")
        nw = torch.ones(H, device="cuda", dtype=torch.bfloat16)
        sc = torch.tensor([0.05, 0.1, 0.15], device="cuda")
        base = torch.zeros(24, device="cuda")
        norm = torch.empty_like(x)
        q = torch.empty_like(x, dtype=torch.int8)
        deq = torch.empty((m, 1), device="cuda")
        pre_o = torch.empty((m, 4), device="cuda")
        post_o = torch.empty((m, 4), device="cuda")
        comb_o = torch.empty((m, 4, 4), device="cuda")

        # Warm up pack120 cache outside graph capture
        assert hc_boundary_partial_wave4_out(x, res, post, comb, pre, w, ro, y, mix, sq)
        assert rmsnorm_int8_sinkhorn_out(y, nw, mix, sq, sc, base, norm, q, deq, pre_o, post_o, comb_o, EPS, EPS, EPS)
        torch.cuda.synchronize()
        ref_mix, ref_sq, ref_q = mix.clone(), sq.clone(), q.clone()

        def f_b():
            hc_boundary_partial_wave4_out(x, res, post, comb, pre, w, ro, y, mix, sq)

        def f_s():
            rmsnorm_int8_sinkhorn_out(y, nw, mix, sq, sc, base, norm, q, deq, pre_o, post_o, comb_o, EPS, EPS, EPS)

        be, bg = bench_eager_us(f_b), bench_graph_us(f_b)
        se, sg = bench_eager_us(f_s), bench_graph_us(f_s)
        x.normal_()
        res.normal_()
        ro.zero_(); y.zero_(); mix.zero_(); sq.zero_()
        norm.zero_(); q.zero_(); deq.zero_(); pre_o.zero_(); post_o.zero_(); comb_o.zero_()
        assert hc_boundary_partial_wave4_out(x, res, post, comb, pre, w, ro, y, mix, sq)
        assert rmsnorm_int8_sinkhorn_out(y, nw, mix, sq, sc, base, norm, q, deq, pre_o, post_o, comb_o, EPS, EPS, EPS)
        torch.cuda.synchronize()
        er = (ro.clone(), y.clone(), mix.clone(), sq.clone(), norm.clone(), q.clone(), deq.clone(), pre_o.clone(), post_o.clone(), comb_o.clone())
        gb = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gb):
            f_b()
            f_s()
        ro.zero_(); y.zero_(); mix.zero_(); sq.zero_()
        norm.zero_(); q.zero_(); deq.zero_(); pre_o.zero_(); post_o.zero_(); comb_o.zero_()
        gb.replay()
        torch.cuda.synchronize()
        for t_got, t_ref in zip((ro, y, mix, sq, norm, q, deq, pre_o, post_o, comb_o), er):
            assert torch.equal(t_got, t_ref), f"graph replay mismatch M={m}" 
        tile = "R16" if m <= 96 else "R32"
        tag = f" (PK={tile})"
        print(f"  M={m:3d}{tag:10s}: boundary eager={be:6.2f}us graph={bg:6.2f}us | sinkhorn eager={se:6.2f}us graph={sg:6.2f}us")




def run_weight_update_regression():
    print("\n=== mHC Packed Weight Update Regression ===")
    m = 6
    x = torch.zeros((m, H), device="cuda", dtype=torch.bfloat16)
    res = torch.ones((m, 4, H), device="cuda", dtype=torch.bfloat16)
    post = torch.full((m, 4), 0.5, device="cuda")
    comb = torch.eye(4, device="cuda").unsqueeze(0).expand(m, 4, 4).contiguous()
    pre = torch.full((m, 4), 0.25, device="cuda")
    ro = torch.empty_like(res)
    y = torch.empty_like(x)
    mix = torch.empty(S, m, 24, device="cuda")
    sq = torch.empty(S, m, device="cuda")

    old_env = os.environ.pop("SGLANG_HCU_MHC_PACK120", None)
    try:
        clear_mhc_packed_weight_cache()
        w = torch.zeros((24, 4 * H), device="cuda", dtype=torch.float32)
        assert hc_boundary_partial_wave4_out(x, res, post, comb, pre, w, ro, y, mix, sq)
        assert float(mix[0, 0, 0].item()) == 0.0
        w.data.copy_(torch.ones_like(w))
        assert hc_boundary_partial_wave4_out(x, res, post, comb, pre, w, ro, y, mix, sq)
        assert float(mix[0, 0, 0].item()) == 256.0, f"default unset cached stale weight: {mix[0, 0, 0].item()}"
        print("  OK default unset (no silent caching on .data.copy_)")

        os.environ["SGLANG_HCU_MHC_PACK120"] = "1"
        clear_mhc_packed_weight_cache()
        w = torch.zeros((24, 4 * H), device="cuda", dtype=torch.float32)
        assert hc_boundary_partial_wave4_out(x, res, post, comb, pre, w, ro, y, mix, sq)
        assert float(mix[0, 0, 0].item()) == 0.0
        w.data.copy_(torch.ones_like(w))
        clear_mhc_packed_weight_cache()
        assert hc_boundary_partial_wave4_out(x, res, post, comb, pre, w, ro, y, mix, sq)
        assert float(mix[0, 0, 0].item()) == 256.0, f"eager clear failed: {mix[0, 0, 0].item()}"
        print("  OK PACK120=1 eager clear_mhc_packed_weight_cache()")

        clear_mhc_packed_weight_cache()
        w = torch.zeros((24, 4 * H), device="cuda", dtype=torch.float32)
        assert hc_boundary_partial_wave4_out(x, res, post, comb, pre, w, ro, y, mix, sq)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            hc_boundary_partial_wave4_out(x, res, post, comb, pre, w, ro, y, mix, sq)
        mix.fill_(-1.0)
        g.replay()
        torch.cuda.synchronize()
        assert float(mix[0, 0, 0].item()) == 0.0
        w.data.copy_(torch.ones_like(w))
        assert refresh_mhc_packed_weight(w) is True
        ro.zero_(); y.zero_(); mix.fill_(-1.0); sq.fill_(-1.0)
        g.replay()
        torch.cuda.synchronize()
        assert float(mix[0, 0, 0].item()) == 256.0, f"graph refresh failed: {mix[0, 0, 0].item()}"
        assert float(ro[0, 0, 0].item()) == 1.0 and float(sq[0, 0].item()) == 256.0
        print("  OK PACK120=1 graph replay + refresh_mhc_packed_weight()")
    finally:
        clear_mhc_packed_weight_cache()
        if old_env is None:
            os.environ.pop("SGLANG_HCU_MHC_PACK120", None)
        else:
            os.environ["SGLANG_HCU_MHC_PACK120"] = old_env

if __name__ == "__main__":
    run_boundary_parity()
    run_sinkhorn_parity()
    run_weight_update_regression()
    run_graph_and_bench()
    sys.exit(0)
