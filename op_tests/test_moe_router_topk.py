# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Tests & GPU-Graph A/B benchmark for `fused_bf16_topk_softmax` and `fused_moe_router_topk`."""

import statistics
import pytest
import torch
import torch.nn.functional as F

import aiter
from aiter.ops.moe_op import (
    _fused_moe_router_topk_forward,
    _get_router_topk_ws,
    fused_bf16_topk_softmax,
    fused_moe_router_topk,
)


def _ref_topk_softmax(logits_bf16: torch.Tensor, top_k: int, renormalize: bool):
    T = logits_bf16.size(0)
    w = torch.empty((T, top_k), dtype=torch.float32, device=logits_bf16.device)
    ids = torch.empty((T, top_k), dtype=torch.int32, device=logits_bf16.device)
    tmp = torch.empty((T, top_k), dtype=torch.int32, device=logits_bf16.device)
    aiter.topk_softmax(w, ids, tmp, logits_bf16.float(), False)
    if renormalize:
        w = w / w.sum(dim=-1, keepdim=True)
    return w, ids


@pytest.mark.parametrize("renormalize", [True, False])
def test_fused_bf16_topk_softmax_parity(renormalize: bool):
    torch.manual_seed(42)
    device = torch.device("cuda")
    mismatches = 0
    total = 0
    max_w_diff = 0.0
    for layer in range(40):
        logits = (torch.randn((32, 256), device=device, dtype=torch.bfloat16) * 1.5)
        ref_w, ref_ids = _ref_topk_softmax(logits, top_k=8, renormalize=renormalize)
        out_w, out_ids = fused_bf16_topk_softmax(logits, top_k=8, renormalize=renormalize)
        mismatches += int((ref_ids != out_ids).any(dim=-1).sum().item())
        total += 32
        max_w_diff = max(max_w_diff, float((ref_w - out_w).abs().max().item()))
    assert mismatches == 0, f"Routing mismatch {mismatches}/{total}"
    assert max_w_diff < 1e-5, f"Weight max diff {max_w_diff}"


def test_fused_moe_router_topk_parity_and_graph():
    torch.manual_seed(123)
    device = torch.device("cuda")
    x = torch.randn((32, 2048), device=device, dtype=torch.bfloat16) * 0.5
    w = torch.randn((256, 2048), device=device, dtype=torch.bfloat16) * 0.05

    logits_ref = F.linear(x, w)
    ref_w, ref_ids = _ref_topk_softmax(logits_ref, top_k=8, renormalize=True)
    out_w, out_ids = fused_moe_router_topk(x, w, top_k=8, renormalize=True, bf16_round_logits=True)
    assert torch.equal(out_ids, ref_ids)
    assert (out_w - ref_w).abs().max().item() < 1e-5

    # 50x CUDA Graph bit-exact replay
    gw = torch.empty((32, 8), dtype=torch.float32, device=device)
    gi = torch.empty((32, 8), dtype=torch.int32, device=device)
    for _ in range(3):
        fused_bf16_topk_softmax(logits_ref, 8, True, topk_weights=gw, topk_ids=gi)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fused_bf16_topk_softmax(logits_ref, 8, True, topk_weights=gw, topk_ids=gi)
    g.replay()
    torch.cuda.synchronize()
    gw0, gi0 = gw.clone(), gi.clone()
    for _ in range(50):
        g.replay()
    torch.cuda.synchronize()
    assert torch.equal(gw, gw0) and torch.equal(gi, gi0)


@pytest.mark.parametrize("T", [1, 4, 20, 64])
def test_fused_moe_router_topk_cpp_paths(T: int):
    """Exercise decode GEMV (T<=2) and split-K MMAC (P_K=4/2/1) C++ router kernels."""
    torch.manual_seed(500 + T)
    device = torch.device("cuda")
    E, H = 256, 2048
    x = torch.randn((T, H), device=device, dtype=torch.bfloat16) * 0.5
    w = torch.randn((E, H), device=device, dtype=torch.bfloat16) * 0.05
    ref_w, ref_ids = _ref_topk_softmax(F.linear(x, w), top_k=8, renormalize=True)

    out_w = torch.empty((T, 8), dtype=torch.float32, device=device)
    out_ids = torch.empty((T, 8), dtype=torch.int32, device=device)
    ws_logits, ws_counters = _get_router_topk_ws(device, T, E)
    _fused_moe_router_topk_forward(x, w, out_w, out_ids, ws_logits, ws_counters, 8, True, True)
    torch.cuda.synchronize()
    assert (out_w - ref_w).abs().max().item() < 2e-2


def test_fused_moe_router_topk_input_validation():
    device = torch.device("cuda")
    T, E, H = 8, 256, 2048
    x = torch.randn((T, H), device=device, dtype=torch.bfloat16)
    w = torch.randn((E, H), device=device, dtype=torch.bfloat16)
    ow = torch.empty((T, 8), dtype=torch.float32, device=device)
    oi = torch.empty((T, 8), dtype=torch.int32, device=device)
    ws_l, ws_c = _get_router_topk_ws(device, T, E)

    # E < top_k
    with pytest.raises(RuntimeError):
        _fused_moe_router_topk_forward(
            x, torch.randn((4, H), device=device, dtype=torch.bfloat16),
            ow, oi, ws_l, ws_c, 8, True, True,
        )
    # Undersized ws_logits (T=8 -> P_K=4 -> needs 4*8*256=8192 floats)
    with pytest.raises(RuntimeError):
        _fused_moe_router_topk_forward(
            x, w, ow, oi, torch.empty((1024,), dtype=torch.float32, device=device), ws_c,
            8, True, True,
        )
    # Undersized ws_counters (T=32 -> needs 2)
    x32 = torch.randn((32, H), device=device, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError):
        _fused_moe_router_topk_forward(
            x32, w,
            torch.empty((32, 8), dtype=torch.float32, device=device),
            torch.empty((32, 8), dtype=torch.int32, device=device),
            ws_l, torch.zeros((1,), dtype=torch.int32, device=device),
            8, True, True,
        )
    # Bad output shape for fused_bf16_topk_softmax
    with pytest.raises(RuntimeError):
        fused_bf16_topk_softmax(
            torch.randn((T, E), device=device, dtype=torch.bfloat16),
            topk_weights=torch.empty((T, 4), dtype=torch.float32, device=device),
            topk_ids=oi,
        )


def run_benchmark():
    device = torch.device("cuda")
    w = torch.randn((256, 2048), device=device, dtype=torch.bfloat16) * 0.05
    print(f"{'T':>5s} {'FullRef':>9s} {'FullOurs':>9s} {'FullSpd':>8s} {'TopKRef':>9s} {'TopKOurs':>9s} {'TopKSpd':>8s}")
    for T in (1, 4, 16, 32, 64, 128, 256):
        x = torch.randn((T, 2048), device=device, dtype=torch.bfloat16)
        logits = F.linear(x, w)
        ow = torch.empty((T, 8), dtype=torch.float32, device=device)
        oi = torch.empty((T, 8), dtype=torch.int32, device=device)
        tmp = torch.empty((T, 8), dtype=torch.int32, device=device)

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

        t_fr = _time(lambda: (
            aiter.topk_softmax(ow, oi, tmp, F.linear(x, w).float(), False),
            ow.div_(ow.sum(dim=-1, keepdim=True)),
        ))
        t_fo = _time(lambda: fused_moe_router_topk(x, w, 8, True, True, topk_weights=ow, topk_ids=oi))
        t_tr = _time(lambda: (
            aiter.topk_softmax(ow, oi, tmp, logits.float(), False),
            ow.div_(ow.sum(dim=-1, keepdim=True)),
        ))
        t_to = _time(lambda: fused_bf16_topk_softmax(logits, 8, True, topk_weights=ow, topk_ids=oi))
        print(f"{T:5d} {t_fr:9.2f} {t_fo:9.2f} {t_fr/t_fo:7.2f}x {t_tr:9.2f} {t_to:9.2f} {t_tr/t_to:7.2f}x")


if __name__ == "__main__":
    run_benchmark()
