# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Tests & GPU kernel-time A/B benchmark for `fused_silu_mul_per_token_quant_int8`."""

import pytest
import torch

from aiter.ops.activation import fused_silu_mul_per_token_quant_int8, silu_and_mul
from aiter.ops.triton.fused_moe import moe_activation

try:
    from boltops.fused_moe.triton.quant import dynamic_per_token_quant_fp8_i8 as _boltops_quant
except Exception:
    _boltops_quant = None


def _ref_per_token_quant_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rows, inter = x.shape
    if _boltops_quant is not None:
        q = torch.empty((rows, inter), dtype=torch.int8, device=x.device)
        s = torch.empty((rows,), dtype=torch.float32, device=x.device)
        _boltops_quant(q, x, s)
        return q, s.view(rows, 1)
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True)
    s = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))
    q = torch.clamp(torch.round(xf / s), -127, 127).to(torch.int8)
    return q, s


@pytest.mark.parametrize("rows", [320, 1024, 2560, 6400, 12800, 25600])
@pytest.mark.parametrize("inter", [256, 512, 1024])
def test_fused_silu_mul_per_token_quant_int8_accuracy(rows: int, inter: int):
    torch.manual_seed(rows + inter)
    device = torch.device("cuda")
    g = torch.randn((rows, 2 * inter), dtype=torch.bfloat16, device=device)

    silu_ref = torch.empty((rows, inter), dtype=torch.bfloat16, device=device)
    moe_activation(activated_out=silu_ref, ffn1_out_2d=g, activation="silu", is_gated=True)
    q_ref, s_ref = _ref_per_token_quant_int8(silu_ref)

    q_my, s_my = fused_silu_mul_per_token_quant_int8(g)
    torch.cuda.synchronize()

    scale_diff = float((s_my - s_ref).abs().max().item())
    q_diff = int((q_my.to(torch.int16) - q_ref.to(torch.int16)).abs().max().item())
    deq_my = q_my.float() * s_my
    deq_ref = silu_ref.float()
    err_lsb = float(((deq_my - deq_ref).abs() / s_ref.clamp_min(1e-12)).max().item())

    assert scale_diff < 1e-6, f"scale diff {scale_diff}"
    assert q_diff <= 1, f"int8 diff {q_diff} > 1"
    assert err_lsb <= 1.0, f"dequant error {err_lsb} LSB > 1.0"


@pytest.mark.parametrize("rows", [1, 2, 3, 5, 7, 9, 15])
@pytest.mark.parametrize("inter", [192, 256, 384, 512, 1024, 2048])
def test_fused_silu_mul_per_token_quant_int8_unaligned_small_batch(rows: int, inter: int):
    """Cover non-multiple-of-RPB small batches (decode/MTP) for both vec and generic kernels."""
    torch.manual_seed(1000 + rows * 31 + inter)
    device = torch.device("cuda")
    g = torch.randn((rows, 2 * inter), dtype=torch.bfloat16, device=device)

    silu_ref = torch.empty((rows, inter), dtype=torch.bfloat16, device=device)
    moe_activation(activated_out=silu_ref, ffn1_out_2d=g, activation="silu", is_gated=True)
    q_ref, s_ref = _ref_per_token_quant_int8(silu_ref)

    q_my, s_my = fused_silu_mul_per_token_quant_int8(g)
    torch.cuda.synchronize()

    scale_diff = float((s_my - s_ref).abs().max().item())
    q_diff = int((q_my.to(torch.int16) - q_ref.to(torch.int16)).abs().max().item())
    deq_my = q_my.float() * s_my
    deq_ref = silu_ref.float()
    err_lsb = float(((deq_my - deq_ref).abs() / s_ref.clamp_min(1e-12)).max().item())

    assert scale_diff < 1e-6, f"scale diff {scale_diff}"
    assert q_diff <= 1, f"int8 diff {q_diff} > 1"
    assert err_lsb <= 1.0, f"dequant error {err_lsb} LSB > 1.0"


@pytest.mark.parametrize("inter", [192, 512])
def test_fused_silu_mul_per_token_quant_int8_zero_row(inter: int):
    device = torch.device("cuda")
    g = torch.zeros((3, 2 * inter), dtype=torch.bfloat16, device=device)
    q_my, s_my = fused_silu_mul_per_token_quant_int8(g)
    torch.cuda.synchronize()
    assert torch.all(s_my == 1.0)
    assert torch.all(q_my == 0)


def test_fused_silu_mul_per_token_quant_int8_graph_replay():
    device = torch.device("cuda")
    torch.manual_seed(7)
    rows, inter = 1024, 512
    g = torch.randn((rows, 2 * inter), dtype=torch.bfloat16, device=device)
    q_out = torch.empty((rows, inter), dtype=torch.int8, device=device)
    s_out = torch.empty((rows, 1), dtype=torch.float32, device=device)

    for _ in range(3):
        fused_silu_mul_per_token_quant_int8(g, out_q=q_out, out_scale=s_out)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fused_silu_mul_per_token_quant_int8(g, out_q=q_out, out_scale=s_out)
    graph.replay()
    torch.cuda.synchronize()
    q0, s0 = q_out.clone(), s_out.clone()
    for _ in range(50):
        graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(q_out, q0) and torch.equal(s_out, s0)


def run_benchmark():
    from torch.profiler import ProfilerActivity, profile

    def gpu_time(fn, iters=60):
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(iters):
                fn()
            torch.cuda.synchronize()
        return sum(e.self_device_time_total for e in prof.key_averages() if not e.key.startswith("aiter::")) / iters

    device = torch.device("cuda")
    inter = 512
    print(f"{'rows':>8s} {'ref_us':>9s} {'ours_us':>9s} {'speedup':>8s}")
    for rows in (320, 1024, 2560, 6400, 12800, 25600):
        g = torch.randn((rows, 2 * inter), dtype=torch.bfloat16, device=device)
        silu_ref = torch.empty((rows, inter), dtype=torch.bfloat16, device=device)
        q_my = torch.empty((rows, inter), dtype=torch.int8, device=device)
        s_my = torch.empty((rows, 1), dtype=torch.float32, device=device)

        t_ref = gpu_time(lambda: (
            moe_activation(activated_out=silu_ref, ffn1_out_2d=g, activation="silu", is_gated=True),
            _ref_per_token_quant_int8(silu_ref),
        ))
        t_ours = gpu_time(lambda: fused_silu_mul_per_token_quant_int8(g, out_q=q_my, out_scale=s_my))
        print(f"{rows:8d} {t_ref:9.2f} {t_ours:9.2f} {t_ref / t_ours:7.2f}x")


if __name__ == "__main__":
    run_benchmark()
