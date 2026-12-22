# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Bit-exact parity, CUDA graph replay, and microbenchmark for aiter DSV4 gather vs lightop."""

from __future__ import annotations

import argparse
import torch

from aiter.ops import dsv4_gather_upconvert as ai_gather
from lightop import op as lo_op
from lightop.kvcache import dsv4_gather_upconvert_compact_k_cache_paged as lo_compact


def bench_us(fn, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e) * 1000.0)
    times.sort()
    return times[len(times) // 2]


def make_inputs(nq: int, swa_k: int, extra_k: int, page: int, group: int, seed: int = 123):
    g = torch.Generator(device="cuda").manual_seed(seed)
    swa_pages = 256
    extra_pages = 512 if page <= 256 else 128
    swa_cache = torch.randint(0, 256, (swa_pages, 256, 1, 584), generator=g, device="cuda", dtype=torch.uint8)
    swa_cache[..., 512:] = torch.randint(0x00, 0xFF, (swa_pages, 256, 1, 72), generator=g, device="cuda", dtype=torch.uint8)
    extra_cache = torch.randint(0, 256, (extra_pages, page, 1, 584), generator=g, device="cuda", dtype=torch.uint8)
    extra_cache[..., 512:] = torch.randint(0x00, 0xFF, (extra_pages, page, 1, 72), generator=g, device="cuda", dtype=torch.uint8)
    nreq = max(1, nq // group)
    swa_base = torch.randint(0, swa_pages * 256, (nreq, swa_k), generator=g, device="cuda", dtype=torch.int32)
    swa_ids = swa_base.repeat_interleave(group, dim=0)[:nq].contiguous()
    swa_lens = torch.full((nq,), swa_k, device="cuda", dtype=torch.int32)
    if extra_k > 0:
        ext_base = torch.randint(0, extra_pages * page, (nreq, extra_k), generator=g, device="cuda", dtype=torch.int32)
        ext_ids = ext_base.repeat_interleave(group, dim=0)[:nq].contiguous()
        ext_lens = torch.full((nq,), extra_k, device="cuda", dtype=torch.int32)
    else:
        ext_ids = swa_ids[:, :0].contiguous()
        ext_lens = torch.zeros((nq,), device="cuda", dtype=torch.int32)
    return swa_cache, swa_ids, swa_lens, extra_cache, ext_ids, ext_lens


def assert_bit_exact(a: torch.Tensor, b: torch.Tensor, label: str) -> None:
    assert a.view(torch.uint8).equal(b.view(torch.uint8)), (
        f"Mismatch in {label}: max_abs={(a.float() - b.float()).abs().max().item()}"
    )


def run_accuracy() -> None:
    print("=== Accuracy (bit-exact vs lightop) ===")
    for page in (2, 64, 128, 256):
        for group in (1, 5, 6):
            nq = 12 if group == 6 else (10 if group == 5 else 8)
            swa_k = 128
            extra_k = 0 if group == 5 else 64
            swa_c, swa_i, swa_l, ext_c, ext_i, ext_l = make_inputs(nq, swa_k, extra_k, page, group, seed=10 + page + group)
            k = swa_k + extra_k
            out_lo = torch.zeros((nq, k, 1, 512), device="cuda", dtype=torch.bfloat16)
            cmp_lo = torch.full((nq, 1, k), -1, device="cuda", dtype=torch.int32)
            out_ai = torch.zeros_like(out_lo)
            cmp_ai = torch.full_like(cmp_lo, -1)
            lo_compact(swa_c, swa_i, swa_l, ext_c, ext_i, ext_l, out_lo, cmp_lo, page, reuse_group=group)
            ai_gather.dsv4_gather_upconvert_compact_k_cache_paged(
                swa_c, swa_i, swa_l, ext_c, ext_i, ext_l, out_ai, cmp_ai, page, reuse_group=group
            )
            assert_bit_exact(out_ai, out_lo, f"compact_out_p{page}_g{group}")
            assert_bit_exact(cmp_ai, cmp_lo, f"compact_cmp_p{page}_g{group}")
    print("  OK compact (page=2,64,128,256 x group=1,5,6)")

    # single, dual, dedup, dual_dedup
    swa_c, swa_i, swa_l, ext_c, ext_i, ext_l = make_inputs(30, 128, 512, 256, 6, seed=77)
    o_lo = torch.zeros((30, 128, 1, 512), device="cuda", dtype=torch.bfloat16)
    c_lo = torch.full((30, 1, 128), -1, device="cuda", dtype=torch.int32)
    o_ai = torch.zeros_like(o_lo)
    c_ai = torch.full_like(c_lo, -1)
    lo_op.dsv4_gather_upconvert_k_cache_paged(swa_c, swa_i, swa_l, o_lo, c_lo, 256)
    ai_gather.dsv4_gather_upconvert_k_cache_paged(swa_c, swa_i, swa_l, o_ai, c_ai, 256)
    assert_bit_exact(o_ai, o_lo, "single_out")
    assert_bit_exact(c_ai, c_lo, "single_cmp")

    eo_lo = torch.zeros((30, 512, 1, 512), device="cuda", dtype=torch.bfloat16)
    ec_lo = torch.full((30, 1, 512), -1, device="cuda", dtype=torch.int32)
    eo_ai = torch.zeros_like(eo_lo)
    ec_ai = torch.full_like(ec_lo, -1)
    lo_op.dsv4_gather_upconvert_dual_k_cache_paged(swa_c, swa_i, swa_l, o_lo, c_lo, 256, ext_c, ext_i, ext_l, eo_lo, ec_lo, 256)
    ai_gather.dsv4_gather_upconvert_dual_k_cache_paged(swa_c, swa_i, swa_l, o_ai, c_ai, 256, ext_c, ext_i, ext_l, eo_ai, ec_ai, 256)
    assert_bit_exact(o_ai, o_lo, "dual_swa_out")
    assert_bit_exact(eo_ai, eo_lo, "dual_ext_out")
    assert_bit_exact(c_ai, c_lo, "dual_swa_cmp")
    assert_bit_exact(ec_ai, ec_lo, "dual_ext_cmp")

    swa_own_lo = torch.zeros((swa_c.shape[0] * 256,), device="cuda", dtype=torch.int64)
    swa_ep_lo = torch.zeros((2,), device="cuda", dtype=torch.int64)
    swa_own_ai = torch.zeros_like(swa_own_lo)
    swa_ep_ai = torch.zeros_like(swa_ep_lo)
    ext_own_lo = torch.zeros((ext_c.shape[0] * 256,), device="cuda", dtype=torch.int64)
    ext_ep_lo = torch.zeros((2,), device="cuda", dtype=torch.int64)
    ext_own_ai = torch.zeros_like(ext_own_lo)
    ext_ep_ai = torch.zeros_like(ext_ep_lo)
    lo_op.dsv4_gather_upconvert_dedup_k_cache_paged(swa_c, swa_i, swa_l, o_lo, c_lo, 256, swa_own_lo, swa_ep_lo)
    ai_gather.dsv4_gather_upconvert_dedup_k_cache_paged(swa_c, swa_i, swa_l, o_ai, c_ai, 256, swa_own_ai, swa_ep_ai)
    assert_bit_exact(o_ai, o_lo, "dedup_out")
    assert_bit_exact(c_ai, c_lo, "dedup_cmp")
    lo_op.dsv4_gather_upconvert_dual_dedup_k_cache_paged(
        swa_c, swa_i, swa_l, o_lo, c_lo, 256, swa_own_lo, swa_ep_lo,
        ext_c, ext_i, ext_l, eo_lo, ec_lo, 256, ext_own_lo, ext_ep_lo,
    )
    ai_gather.dsv4_gather_upconvert_dual_dedup_k_cache_paged(
        swa_c, swa_i, swa_l, o_ai, c_ai, 256, swa_own_ai, swa_ep_ai,
        ext_c, ext_i, ext_l, eo_ai, ec_ai, 256, ext_own_ai, ext_ep_ai,
    )
    assert_bit_exact(eo_ai, eo_lo, "dual_dedup_ext_out")
    assert_bit_exact(ec_ai, ec_lo, "dual_dedup_ext_cmp")
    print("  OK single / dual / dedup / dual_dedup")

    # Graph capture/replay
    g = torch.cuda.CUDAGraph()
    swa_c, swa_i, swa_l, ext_c, ext_i, ext_l = make_inputs(48, 128, 512, 256, 6, seed=99)
    out = torch.empty((48, 640, 1, 512), device="cuda", dtype=torch.bfloat16)
    cmp = torch.empty((48, 1, 640), device="cuda", dtype=torch.int32)
    ai_gather.dsv4_gather_upconvert_compact_k_cache_paged(swa_c, swa_i, swa_l, ext_c, ext_i, ext_l, out, cmp, 256, reuse_group=6)
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        ai_gather.dsv4_gather_upconvert_compact_k_cache_paged(swa_c, swa_i, swa_l, ext_c, ext_i, ext_l, out, cmp, 256, reuse_group=6)
    g.replay()
    torch.cuda.synchronize()
    print("  OK CUDA graph capture/replay")


def run_bench() -> None:
    print("\n=== Benchmark (aiter vs lightop) ===")
    gcases = [
        ("ver_q192_g6_p256", 192, 128, 512, 256, 6),
        ("ver_q192_g1_p256", 192, 128, 512, 256, 1),
        ("ver_q48_g6_p256",   48, 128, 512, 256, 6),
        ("ver_q30_g6_p256",   30, 128, 512, 256, 6),
        ("drf_q30_g5_p256",   30, 128,   0, 256, 5),
        ("drf_q40_g5_p256",   40, 128,   0, 256, 5),
    ]
    for name, nq, swa_k, extra_k, page, group in gcases:
        swa_c, swa_i, swa_l, ext_c, ext_i, ext_l = make_inputs(nq, swa_k, extra_k, page, group, seed=42)
        out = torch.empty((nq, swa_k + extra_k, 1, 512), device="cuda", dtype=torch.bfloat16)
        cmp = torch.empty((nq, 1, swa_k + extra_k), device="cuda", dtype=torch.int32)
        lo_us = bench_us(lambda: lo_compact(swa_c, swa_i, swa_l, ext_c, ext_i, ext_l, out, cmp, page, reuse_group=group))
        ai_us = bench_us(lambda: ai_gather.dsv4_gather_upconvert_compact_k_cache_paged(swa_c, swa_i, swa_l, ext_c, ext_i, ext_l, out, cmp, page, reuse_group=group))
        print(f"  {name:22s}  lightop={lo_us:7.1f} us  aiter={ai_us:7.1f} us  ratio={ai_us/lo_us:.3f}")

    swa_c, swa_i, swa_l, ext_c, ext_i, ext_l = make_inputs(192, 128, 512, 256, 6, seed=42)
    swa_g = torch.empty((192, 128, 1, 512), device="cuda", dtype=torch.bfloat16)
    swa_cmp = torch.empty((192, 1, 128), device="cuda", dtype=torch.int32)
    ext_g = torch.empty((192, 512, 1, 512), device="cuda", dtype=torch.bfloat16)
    ext_cmp = torch.empty((192, 1, 512), device="cuda", dtype=torch.int32)
    swa_own = torch.zeros((swa_c.shape[0] * 256,), device="cuda", dtype=torch.int64)
    swa_ep = torch.zeros((2,), device="cuda", dtype=torch.int64)
    ext_own = torch.zeros((ext_c.shape[0] * 256,), device="cuda", dtype=torch.int64)
    ext_ep = torch.zeros((2,), device="cuda", dtype=torch.int64)
    lo_us = bench_us(lambda: lo_op.dsv4_gather_upconvert_dual_dedup_k_cache_paged(
        swa_c, swa_i, swa_l, swa_g, swa_cmp, 256, swa_own, swa_ep,
        ext_c, ext_i, ext_l, ext_g, ext_cmp, 256, ext_own, ext_ep,
    ))
    ai_us = bench_us(lambda: ai_gather.dsv4_gather_upconvert_dual_dedup_k_cache_paged(
        swa_c, swa_i, swa_l, swa_g, swa_cmp, 256, swa_own, swa_ep,
        ext_c, ext_i, ext_l, ext_g, ext_cmp, 256, ext_own, ext_ep,
    ))
    print(f"  {'dual_dedup_q192_p256':22s}  lightop={lo_us:7.1f} us  aiter={ai_us:7.1f} us  ratio={ai_us/lo_us:.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--acc", action="store_true")
    p.add_argument("--bench", action="store_true")
    args = p.parse_args()
    if not args.acc and not args.bench:
        args.acc = args.bench = True
    if args.acc:
        run_accuracy()
    if args.bench:
        run_bench()
