# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Parity, CUDA Graph replay, and Eager/Graph perf for aiter dsv4_swiglu_quant (d=2304) vs lightop."""

from __future__ import annotations

import os
import sys
import torch

from aiter.ops import dsv4_swiglu_quant as ai_sq
from lightop import fuse_silu_mul_clamp_quant as lo_sq
from lightop import fuse_silu_mul_clamp_quant_ep as lo_sq_ep

HIDDEN = 2304
LIMIT = 10.0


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


def ref_swiglu_clamp_int8(x: torch.Tensor, limit: float, round_silu: bool):
    gate, up = x.float().chunk(2, dim=-1)
    gate = gate.clamp(max=limit).to(x.dtype).float()
    up = up.clamp(-limit, limit).to(x.dtype).float()
    act = torch.nn.functional.silu(gate)
    if round_silu:
        act = act.to(x.dtype).float()
    prod = (act * up).to(x.dtype).float()
    amax = prod.abs().amax(dim=-1, keepdim=True).clamp(min=1e-10)
    scale = amax / 127.0
    q = (prod * (127.0 / amax)).round().clamp(-128, 127).to(torch.int8)
    return q, scale


def run_parity():
    print("=== SwiGLU Clamp Quant d=2304 Parity ===")
    for dtype in (torch.bfloat16, torch.float16):
        for round_silu in (True, False):
            torch.manual_seed(261)
            # Dense 2D
            x = torch.randn((32, 2 * HIDDEN), device="cuda", dtype=dtype) * 2.0
            q_ai, s_ai = ai_sq.fuse_silu_mul_clamp_quant(x, LIMIT, round_silu=round_silu)
            q_ref, s_ref = ref_swiglu_clamp_int8(x, LIMIT, round_silu)
            max_q = int((q_ai.int() - q_ref.int()).abs().max().item())
            max_s = float((s_ai - s_ref).abs().max().item())
            assert max_q <= 1 and max_s < 1e-4, f"dense fail {dtype} rs={round_silu}: q={max_q} s={max_s}"

            # EP 3D masked
            e, cap = 16, 64
            xe = torch.randn((e, cap, 2 * HIDDEN), device="cuda", dtype=dtype) * 2.0
            mask = torch.tensor([0, 5, 12, 32, 1, 64, 0, 8, 16, 3, 0, 24, 9, 0, 15, 7], dtype=torch.int32, device="cuda")
            qe = torch.full((e, cap, HIDDEN), -128, dtype=torch.int8, device="cuda")
            se = torch.full((e, cap, 1), -1.0, dtype=torch.float32, device="cuda")
            ai_sq.fuse_silu_mul_clamp_quant_ep(xe, LIMIT, mask, output=qe, scales=se, expect_m=64, round_silu=round_silu)
            q_er, s_er = ref_swiglu_clamp_int8(xe, LIMIT, round_silu)
            for idx in range(e):
                n = int(mask[idx].item())
                if n > 0:
                    mq = int((qe[idx, :n].int() - q_er[idx, :n].int()).abs().max().item())
                    ms = float((se[idx, :n] - s_er[idx, :n]).abs().max().item())
                    assert mq <= 1 and ms < 1e-4, f"ep fail e={idx} {dtype} rs={round_silu}: q={mq} s={ms}"
                if n < cap:
                    assert (qe[idx, n:] == -128).all() and (se[idx, n:] == -1.0).all()
            print(f"  OK dtype={str(dtype):14s} round_silu={str(round_silu):5s} (dense max_q_diff={max_q}, max_s_diff={max_s:.2e}, ep OK)")


def run_graph_and_bench():
    print("\n=== Benchmark (aiter PR #261 multi-wave 2304 vs installed lightop) ===")
    print(f"{'case':28s} {'lo_e_us':>8s} {'ai_e_us':>8s} {'e_ratio':>8s} {'lo_g_us':>8s} {'ai_g_us':>8s} {'g_ratio':>8s}")
    cases = [
        ("dense_m32_bf16", "dense", 32),
        ("dense_m192_bf16", "dense", 192),
        ("ep_e16_cap256_bf16", "ep", (16, 256)),
        ("ep_e16_cap64_bf16", "ep", (16, 64)),
    ]
    for name, kind, sz in cases:
        if kind == "dense":
            x = torch.randn((sz, 2 * HIDDEN), device="cuda", dtype=torch.bfloat16)
            q = torch.empty((sz, HIDDEN), device="cuda", dtype=torch.int8)
            sc = torch.empty((sz, 1), device="cuda", dtype=torch.float32)
            f_lo = lambda: lo_sq(x, LIMIT, output=q, scales=sc, round_silu=True)
            f_ai = lambda: ai_sq.fuse_silu_mul_clamp_quant(x, LIMIT, output=q, scales=sc, round_silu=True)
        else:
            e, cap = sz
            x = torch.randn((e, cap, 2 * HIDDEN), device="cuda", dtype=torch.bfloat16)
            mask = torch.full((e,), max(1, cap // 4), dtype=torch.int32, device="cuda")
            q = torch.empty((e, cap, HIDDEN), device="cuda", dtype=torch.int8)
            sc = torch.empty((e, cap, 1), device="cuda", dtype=torch.float32)
            f_lo = lambda: lo_sq_ep(x, LIMIT, mask, expect_m=cap, output=q, scales=sc, round_silu=True)
            f_ai = lambda: ai_sq.fuse_silu_mul_clamp_quant_ep(x, LIMIT, mask, expect_m=cap, output=q, scales=sc, round_silu=True)
        lo_e, ai_e = bench_eager_us(f_lo), bench_eager_us(f_ai)
        lo_g, ai_g = bench_graph_us(f_lo), bench_graph_us(f_ai)
        print(f"{name:28s} {lo_e:8.2f} {ai_e:8.2f} {ai_e/lo_e:8.3f} {lo_g:8.2f} {ai_g:8.2f} {ai_g/lo_g:8.3f}")




def run_dense_mask_bounds_regression():
    print("=== Dense Mask Bounds Regression (OOB Sentinel) ===")
    pad = 8
    cases = [
        ("fast_d2304", HIDDEN, None, "0"),
        ("vec_fallback_smooth", HIDDEN, True, "0"),
        ("vec_fallback_legacy", HIDDEN, None, "1"),
        ("scalar_fallback_d2305", 2305, None, "0"),
    ]
    for name, d, use_smooth, legacy in cases:
        old_legacy = os.environ.get("LIGHTOP_SWIGLU_CLAMP_QUANT_LEGACY")
        os.environ["LIGHTOP_SWIGLU_CLAMP_QUANT_LEGACY"] = legacy
        try:
            for cap in (1, 4):
                torch.manual_seed(740 + cap + d)
                x = torch.randn((cap, 2 * d), device="cuda", dtype=torch.bfloat16) * 1.5
                smooth = torch.ones(d, device="cuda", dtype=torch.float32) if use_smooth else None
                q_ref, s_ref = ref_swiglu_clamp_int8(x, LIMIT, True)
                for n in (-1, 0, cap, cap + 3):
                    q_buf = torch.full((cap + pad, d), -128, dtype=torch.int8, device="cuda")
                    s_buf = torch.full((cap + pad, 1), -1.0, dtype=torch.float32, device="cuda")
                    mask = torch.tensor([n], dtype=torch.int32, device="cuda")
                    ai_sq.fuse_silu_mul_clamp_quant(
                        x,
                        LIMIT,
                        output=q_buf[:cap],
                        scales=s_buf[:cap],
                        smooth_scale=smooth,
                        num_local_tokens_tensor=mask,
                        round_silu=True,
                    )
                    torch.cuda.synchronize()
                    assert (q_buf[cap:] == -128).all(), f"OOB q write in {name} cap={cap} n={n}"
                    assert (s_buf[cap:] == -1.0).all(), f"OOB scale write in {name} cap={cap} n={n}"
                    eff = max(0, min(n, cap))
                    if eff > 0:
                        mq = int((q_buf[:eff].int() - q_ref[:eff].int()).abs().max().item())
                        ms = float((s_buf[:eff] - s_ref[:eff]).abs().max().item())
                        assert mq <= 1 and ms < 1e-4, f"parity fail {name} cap={cap} n={n}: q={mq} s={ms}"
        finally:
            if old_legacy is None:
                os.environ.pop("LIGHTOP_SWIGLU_CLAMP_QUANT_LEGACY", None)
            else:
                os.environ["LIGHTOP_SWIGLU_CLAMP_QUANT_LEGACY"] = old_legacy
        print(f"  OK {name}")

if __name__ == "__main__":
    run_parity()
    run_dense_mask_bounds_regression()
    run_graph_and_bench()
    sys.exit(0)
