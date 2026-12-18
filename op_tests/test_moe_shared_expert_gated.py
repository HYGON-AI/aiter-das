# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Tests & GPU-Graph A/B benchmark for `moe_shared_expert_gated`."""

import statistics
import pytest
import torch
import torch.nn.functional as F

from aiter.ops.moe_op import (
    _fused_shared_expert_gated_forward,
    _get_shared_expert_ws,
    fused_expert_gate_scale_add,
    fused_moe_shared_expert_gated,
    fused_silu_mul_bf16,
)


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item())


@pytest.mark.parametrize("T", [1, 4, 32, 128, 256])
@pytest.mark.parametrize("I", [128, 256, 512])
@pytest.mark.parametrize("use_gate", [True, False])
def test_fused_moe_shared_expert_gated_accuracy(T: int, I: int, use_gate: bool):
    torch.manual_seed(42 + T + I)
    device = torch.device("cuda")
    H = 2048
    x = torch.randn((T, H), device=device, dtype=torch.bfloat16) * 0.5
    w_gu = torch.randn((2 * I, H), device=device, dtype=torch.bfloat16) * 0.05
    w_down = torch.randn((H, I), device=device, dtype=torch.bfloat16) * 0.05
    w_eg = torch.randn((1, H), device=device, dtype=torch.bfloat16) * 0.05 if use_gate else None

    gu = F.linear(x, w_gu)
    ref = F.linear(F.silu(gu[:, :I].float()).to(torch.bfloat16) * gu[:, I:], w_down)
    if use_gate:
        g = torch.sigmoid(F.linear(x, w_eg))
        ref = ref * g

    out = fused_moe_shared_expert_gated(x, w_gu, w_down, w_eg)
    assert _cos_sim(out, ref) > 0.9999
    torch.testing.assert_close(out.float(), ref.float(), atol=5e-2, rtol=2e-2)


@pytest.mark.parametrize("T", [1, 4, 20, 64])
@pytest.mark.parametrize("I", [128, 256, 512])
@pytest.mark.parametrize("use_gate", [True, False])
def test_fused_shared_expert_gated_cpp_kernels(T: int, I: int, use_gate: bool):
    """Directly exercise single-launch (T=1), 64-CTA persistent (T<=32), and 2-stage (T>32) HIP kernels."""
    torch.manual_seed(142 + T + I)
    device = torch.device("cuda")
    H = 2048
    x = torch.randn((T, H), device=device, dtype=torch.bfloat16) * 0.5
    w_gu = torch.randn((2 * I, H), device=device, dtype=torch.bfloat16) * 0.05
    w_down = torch.randn((H, I), device=device, dtype=torch.bfloat16) * 0.05
    w_eg = torch.randn((1, H), device=device, dtype=torch.bfloat16) * 0.05 if use_gate else None

    gu = F.linear(x, w_gu)
    ref = F.linear(F.silu(gu[:, :I].float()).to(torch.bfloat16) * gu[:, I:], w_down)
    if use_gate:
        ref = ref * torch.sigmoid(F.linear(x, w_eg))

    out = torch.empty((T, H), device=device, dtype=torch.bfloat16)
    ws = _get_shared_expert_ws(device, T, I)
    _fused_shared_expert_gated_forward(x, w_gu, w_down, w_eg, out, *ws)
    torch.cuda.synchronize()
    assert _cos_sim(out, ref) > 0.999
    torch.testing.assert_close(out.float(), ref.float(), atol=8e-2, rtol=3e-2)


def test_fused_shared_expert_input_validation():
    device = torch.device("cuda")
    T, H, I = 4, 2048, 256
    x = torch.randn((T, H), device=device, dtype=torch.bfloat16)
    w_gu = torch.randn((2 * I, H), device=device, dtype=torch.bfloat16)
    w_down = torch.randn((H, I), device=device, dtype=torch.bfloat16)
    w_eg = torch.randn((1, H), device=device, dtype=torch.bfloat16)
    ws = _get_shared_expert_ws(device, T, I)

    # Wrong out shape / non-contiguous out
    with pytest.raises(RuntimeError):
        _fused_shared_expert_gated_forward(
            x, w_gu, w_down, w_eg, torch.empty((T, H // 2), device=device, dtype=torch.bfloat16), *ws
        )
    with pytest.raises(RuntimeError):
        _fused_shared_expert_gated_forward(
            x, w_gu, w_down, w_eg, torch.empty((H, T), device=device, dtype=torch.bfloat16).t(), *ws
        )
    # Undersized ws_tile_cnt for persistent path (T=4, I=256 -> num_tiles=16)
    bad_ws = list(ws)
    bad_ws[4] = torch.zeros((1,), device=device, dtype=torch.int32)
    with pytest.raises(RuntimeError):
        _fused_shared_expert_gated_forward(
            x, w_gu, w_down, w_eg, torch.empty((T, H), device=device, dtype=torch.bfloat16), *bad_ws
        )
    # Invalid H != 2048 for tail epilogue
    with pytest.raises(RuntimeError):
        fused_expert_gate_scale_add(
            torch.randn((T, 1024), device=device, dtype=torch.bfloat16),
            torch.randn((T, 1024), device=device, dtype=torch.bfloat16),
            torch.randn((1, 1024), device=device, dtype=torch.bfloat16),
        )
    # Invalid I > 512 for fused_silu_mul_bf16
    with pytest.raises(RuntimeError):
        fused_silu_mul_bf16(torch.randn((T, 2 * 1024), device=device, dtype=torch.bfloat16))


def test_fused_tail_inplace_and_graph():
    torch.manual_seed(99)
    device = torch.device("cuda")
    T, H = 64, 2048
    x = torch.randn((T, H), device=device, dtype=torch.bfloat16) * 0.5
    mlp = torch.randn((T, H), device=device, dtype=torch.bfloat16) * 0.5
    w_eg = torch.randn((1, H), device=device, dtype=torch.bfloat16) * 0.05
    routed = torch.randn((T, H), device=device, dtype=torch.bfloat16) * 0.5

    ref = routed + mlp * torch.sigmoid(F.linear(x, w_eg))
    routed_inplace = routed.clone()
    out = fused_expert_gate_scale_add(mlp, x, w_eg, routed_out=routed_inplace, out=routed_inplace)
    assert out.data_ptr() == routed_inplace.data_ptr()
    assert _cos_sim(out, ref) > 0.9999

    # 50x CUDA Graph bit-exact replay
    out_g = torch.empty((T, H), device=device, dtype=torch.bfloat16)
    for _ in range(3):
        fused_expert_gate_scale_add(mlp, x, w_eg, routed_out=routed, out=out_g)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fused_expert_gate_scale_add(mlp, x, w_eg, routed_out=routed, out=out_g)
    g.replay()
    torch.cuda.synchronize()
    ref_g = out_g.clone()
    for _ in range(50):
        g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_g, ref_g)


def run_benchmark():
    device = torch.device("cuda")
    H, I = 2048, 512
    w_eg = torch.randn((1, H), device=device, dtype=torch.bfloat16) * 0.05
    print(f"{'T':>5s} {'TailRef(us)':>12s} {'TailOurs(us)':>13s} {'TailSpd':>9s}")
    for T in (1, 4, 16, 32, 64, 128, 256):
        x = torch.randn((T, H), device=device, dtype=torch.bfloat16) * 0.5
        mlp = torch.randn((T, H), device=device, dtype=torch.bfloat16) * 0.5
        routed = torch.randn((T, H), device=device, dtype=torch.bfloat16) * 0.5
        out = torch.empty((T, H), device=device, dtype=torch.bfloat16)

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

        t_ref = _time(lambda: torch.add(routed, mlp * torch.sigmoid(F.linear(x, w_eg)), out=out))
        t_ours = _time(lambda: fused_expert_gate_scale_add(mlp, x, w_eg, routed_out=routed, out=out))
        print(f"{T:5d} {t_ref:12.2f} {t_ours:13.2f} {t_ref / t_ours:8.2f}x")


if __name__ == "__main__":
    run_benchmark()
