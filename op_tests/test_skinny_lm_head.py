# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Tests & GPU kernel-time A/B benchmark for `skinny_bf16_gemm` & `skinny_bf16_gemm_argmax`."""

import pytest
import torch
import torch.nn.functional as F

from aiter.ops.skinny_lm_head import (
    skinny_bf16_gemm,
    skinny_bf16_gemm_argmax,
)


@pytest.mark.parametrize("m", [1, 4, 16, 20, 32, 40, 48, 64, 80])
@pytest.mark.parametrize("n", [124160, 248320])
def test_skinny_bf16_gemm_accuracy(m: int, n: int):
    torch.manual_seed(m + n)
    k = 2048
    x = (torch.randn((m, k), device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    w = (torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * (k ** -0.5)).contiguous()

    ref = F.linear(x, w)
    got = skinny_bf16_gemm(x, w)

    assert got.shape == ref.shape and got.dtype == torch.bfloat16
    cos = F.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
    max_abs = (got.float() - ref.float()).abs().max().item()
    assert cos >= 0.9999, f"M={m} N={n}: cos={cos:.7f}, max_abs={max_abs:.5f}"
    assert max_abs <= 0.15, f"M={m} N={n}: max_abs={max_abs:.5f}"


@pytest.mark.parametrize("m", [1, 8, 16, 20, 32, 40, 48])
@pytest.mark.parametrize("n,valid_n,vocab_start", [
    (124160, 124160, 0),
    (124160, 124100, 124160),
    (248320, 248320, 0),
])
def test_skinny_bf16_gemm_argmax_accuracy(m: int, n: int, valid_n: int, vocab_start: int):
    torch.manual_seed(m * 17 + valid_n)
    k = 2048
    x = (torch.randn((m, k), device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    w = (torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * (k ** -0.5)).contiguous()
    # Inject a distinct peak per row to avoid random near-ties across bf16 rounding
    peaks = torch.randint(0, valid_n, (m,), device="cuda")
    for i in range(m):
        w[peaks[i]] = x[i] * 0.1

    ref_logits = F.linear(x, w[:valid_n])
    ref_vals, ref_idxs = ref_logits.float().max(dim=-1)
    ref_idxs = ref_idxs + vocab_start

    got_vals, got_idxs = skinny_bf16_gemm_argmax(
        x, w, valid_n=valid_n, vocab_start=vocab_start
    )

    assert torch.equal(got_idxs, ref_idxs), f"M={m} valid_n={valid_n}: idx mismatch"
    assert (got_vals - ref_vals).abs().max().item() <= 0.05


def test_skinny_bf16_gemm_and_argmax_hip_graph_replay():
    torch.manual_seed(2026)
    m, n, k = 40, 248320, 2048
    x = (torch.randn((m, k), device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    w = (torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * (k ** -0.5)).contiguous()

    g_out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    p_vals = torch.empty((m, 512), device="cuda", dtype=torch.float32)
    p_idxs = torch.empty((m, 512), device="cuda", dtype=torch.int32)
    o_vals = torch.empty((m,), device="cuda", dtype=torch.float32)
    o_idxs = torch.empty((m,), device="cuda", dtype=torch.int64)

    for _ in range(3):
        skinny_bf16_gemm(x, w, out=g_out)
        skinny_bf16_gemm_argmax(
            x, w, valid_n=n, vocab_start=0,
            part_vals=p_vals, part_idxs=p_idxs, out_vals=o_vals, out_idxs=o_idxs,
        )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        skinny_bf16_gemm(x, w, out=g_out)
        skinny_bf16_gemm_argmax(
            x, w, valid_n=n, vocab_start=0,
            part_vals=p_vals, part_idxs=p_idxs, out_vals=o_vals, out_idxs=o_idxs,
        )

    ref_out = skinny_bf16_gemm(x, w)
    ref_v, ref_i = skinny_bf16_gemm_argmax(x, w)
    torch.cuda.synchronize()

    for _ in range(50):
        g_out.zero_()
        o_vals.zero_()
        o_idxs.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(g_out, ref_out)
        assert torch.equal(o_vals, ref_v)
        assert torch.equal(o_idxs, ref_i)
