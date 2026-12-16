# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Accuracy, NULL slot 0 protection, 1D/2D state_indices, optional inputs,
DS/SD conv_state layouts, input validation, and 50x HIP Graph replay tests
for `aiter.fused_gdn_conv_ssm_mtp_decode`."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

import aiter


def _ref_fused_gdn_conv_ssm_mtp(
    raw_qkv: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor | None,
    state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_accepted: torch.Tensor | None,
    ssm_state: torch.Tensor,
    output_gate: torch.Tensor,
    norm_weight: torch.Tensor,
    hk: int,
    hv: int,
    apply_silu: bool = True,
    use_sigmoid_gate: bool = False,
    norm_eps: float = 1e-6,
):
    L = raw_qkv.shape[0]
    D = (2 * hk + hv) * 128
    is_ds = conv_state.shape[1] == D
    cs = conv_state.clone()
    ss = ssm_state.float().clone()
    out = torch.zeros((L, hv, 128), dtype=torch.float32, device=raw_qkv.device)
    cw = conv_weight.float()
    cb = conv_bias.float() if conv_bias is not None else None
    scale = 1.0 / math.sqrt(128.0)
    ratio = hv // hk
    num_reqs = cu_seqlens.shape[0] - 1
    num_conv_slots = conv_state.shape[0]
    num_ssm_slots = ssm_state.shape[0]
    sidx_w = state_indices.shape[1] if state_indices.ndim == 2 else 1

    for r in range(num_reqs):
        s_start = int(cu_seqlens[r].item())
        s_end = int(cu_seqlens[r + 1].item())
        qlen = s_end - s_start
        if qlen <= 0:
            continue
        acc = int(num_accepted[r].item()) if num_accepted is not None else 1
        src_col = max(0, acc - 1)
        conv_slot = int(state_indices[r, 0].item()) if state_indices.ndim == 2 else int(state_indices[r].item())
        if state_indices.ndim == 1:
            ssm_src_slot = conv_slot
        elif 0 < acc <= sidx_w:
            ssm_src_slot = int(state_indices[r, src_col].item())
        else:
            ssm_src_slot = 0

        full_cs_len = cs.shape[2] if is_ds else cs.shape[1]
        if (
            conv_slot <= 0
            or conv_slot >= num_conv_slots
            or ssm_src_slot <= 0
            or ssm_src_slot >= num_ssm_slots
            or acc <= 0
            or src_col + 2 >= full_cs_len
        ):
            continue

        full_cs = (cs[conv_slot] if is_ds else cs[conv_slot].transpose(0, 1)).float()  # [D, conv_state_len]
        hist = full_cs[:, src_col : src_col + 3]  # [D, 3]
        h_state = ss[ssm_src_slot].clone()  # [HV, 128, 128]
        x_seq = raw_qkv[s_start:s_end].float()  # [qlen, D]

        buf = torch.cat([hist, x_seq.transpose(0, 1)], dim=1)  # [D, 3 + qlen]
        write_len = min(2 + qlen, full_cs_len)
        buf_start = (3 + qlen) - write_len
        new_slice = buf[:, buf_start : buf_start + write_len].to(torch.bfloat16)
        if is_ds:
            cs[conv_slot, :, :write_len].copy_(new_slice)
        else:
            cs[conv_slot, :write_len, :].copy_(new_slice.transpose(0, 1))

        for step in range(qlen):
            win = buf[:, step : step + 4]  # [D, 4]
            y = (win * cw).sum(dim=1)
            if cb is not None:
                y = y + cb
            if apply_silu:
                y = F.silu(y)
            dst_slot = int(state_indices[r, step].item()) if state_indices.ndim == 2 else conv_slot

            q_t = y[: hk * 128].view(hk, 128)
            k_t = y[hk * 128 : 2 * hk * 128].view(hk, 128)
            v_t = y[2 * hk * 128 :].view(hv, 128)
            q_t = q_t / (q_t.pow(2).sum(dim=-1, keepdim=True) + 1e-6).sqrt() * scale
            k_t = k_t / (k_t.pow(2).sum(dim=-1, keepdim=True) + 1e-6).sqrt()

            a_t = a[s_start + step].float()
            if dt_bias is not None:
                a_t = a_t + dt_bias.float()
            g_t = -torch.exp(a_log.float()) * F.softplus(a_t)
            beta_t = torch.sigmoid(b[s_start + step].float())

            q_rep = q_t.repeat_interleave(ratio, dim=0)
            k_rep = k_t.repeat_interleave(ratio, dim=0)
            h_state = h_state * torch.exp(g_t)[:, None, None]
            v_pred = torch.einsum("hvk,hk->hv", h_state, k_rep)
            delta = (v_t - v_pred) * beta_t[:, None]
            h_state = h_state + torch.einsum("hv,hk->hvk", delta, k_rep)
            o_t = torch.einsum("hvk,hk->hv", h_state, q_rep)

            if 0 < dst_slot < num_ssm_slots:
                ss[dst_slot].copy_(h_state)

            g_out = output_gate[s_start + step].view(hv, 128).float()
            rms = torch.rsqrt(o_t.pow(2).mean(dim=-1, keepdim=True) + norm_eps)
            gate_val = torch.sigmoid(g_out) if use_sigmoid_gate else F.silu(g_out)
            o_norm = o_t * rms * norm_weight.float().view(1, 128) * gate_val
            out[s_start + step] = o_norm

    return out.to(torch.bfloat16), cs, ss.to(ssm_state.dtype)


def test_fused_gdn_conv_ssm_mtp_accuracy_and_graph():
    torch.manual_seed(42)
    dev = torch.device("cuda")
    hk, hv, mql = 16, 32, 4
    num_reqs = 4
    L = num_reqs * mql
    D = (2 * hk + hv) * 128
    num_slots = 24

    conv_state_len = 3 + mql - 1  # vLLM MTP conv_state: d_conv-1 + num_spec_tokens
    for is_ds in (True, False):
        raw_qkv = torch.randn((L, D), dtype=torch.bfloat16, device=dev) * 0.25
        cs_shape = (num_slots, D, conv_state_len) if is_ds else (num_slots, conv_state_len, D)
        conv_state = torch.randn(cs_shape, dtype=torch.bfloat16, device=dev) * 0.25
        conv_state[0].fill_(7.0)  # NULL slot 0 guard
        conv_weight = torch.randn((D, 4), dtype=torch.bfloat16, device=dev) * 0.25
        conv_bias = torch.randn((D,), dtype=torch.bfloat16, device=dev) * 0.1
        a = torch.randn((L, hv), dtype=torch.bfloat16, device=dev) * 0.25
        b = torch.randn((L, hv), dtype=torch.bfloat16, device=dev) * 0.25
        a_log = torch.randn((hv,), dtype=torch.float32, device=dev) * 0.2
        dt_bias = torch.randn((hv,), dtype=torch.float32, device=dev) * 0.1
        state_indices = torch.arange(1, 1 + num_reqs * mql, dtype=torch.int32, device=dev).view(num_reqs, mql)
        cu_seqlens = torch.arange(0, L + 1, mql, dtype=torch.int32, device=dev)
        num_accepted = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device=dev)
        ssm_state = torch.randn((num_slots, hv, 128, 128), dtype=torch.float32, device=dev) * 0.05
        ssm_state[0].fill_(99.0)  # NULL slot 0 guard
        output_gate = torch.randn((L, hv * 128), dtype=torch.bfloat16, device=dev) * 0.5
        norm_weight = torch.ones((128,), dtype=torch.float32, device=dev)

        ref_out, ref_cs, ref_ss = _ref_fused_gdn_conv_ssm_mtp(
            raw_qkv, conv_state, conv_weight, conv_bias, a, b, a_log, dt_bias,
            state_indices, cu_seqlens, num_accepted, ssm_state, output_gate, norm_weight,
            hk, hv,
        )

        cs_hip = conv_state.clone()
        ss_hip = ssm_state.clone()
        out_hip = aiter.fused_gdn_conv_ssm_mtp_decode(
            raw_qkv, cs_hip, conv_weight, conv_bias, a, b, a_log, dt_bias,
            state_indices, cu_seqlens, num_accepted, ss_hip, output_gate, norm_weight,
            num_k_heads=hk, num_v_heads=hv, max_query_len=mql,
        )
        torch.cuda.synchronize()

        cos = F.cosine_similarity(out_hip.float().flatten(), ref_out.float().flatten(), dim=0).item()
        ss_err = (ss_hip - ref_ss).abs().max().item()
        assert cos > 0.9999, f"is_ds={is_ds}: cos={cos}"
        assert ss_err < 1e-3, f"is_ds={is_ds}: ss_err={ss_err}"
        assert torch.equal(cs_hip, ref_cs), f"is_ds={is_ds}: conv_state mismatch!"
        assert torch.equal(cs_hip[0], conv_state[0]), "NULL conv slot 0 modified!"
        assert torch.equal(ss_hip[0], ssm_state[0]), "NULL ssm slot 0 modified!"
        print(f"[PASS] is_ds={is_ds} | cos_sim={cos:.7f} | ssm_max_abs={ss_err:.6f} | cs+slot0 exact")

    # 50x HIP Graph replay bit-exact check
    cs_g0 = conv_state.clone()
    ss_g0 = ssm_state.clone()
    out_eager = torch.empty((L, hv, 128), dtype=torch.bfloat16, device=dev)
    wsq = torch.empty((L, hk, 128), dtype=torch.float32, device=dev)
    wsk = torch.empty((L, hk, 128), dtype=torch.float32, device=dev)
    aiter.fused_gdn_conv_ssm_mtp_decode(
        raw_qkv, cs_g0, conv_weight, conv_bias, a, b, a_log, dt_bias,
        state_indices, cu_seqlens, num_accepted, ss_g0, output_gate, norm_weight,
        num_k_heads=hk, num_v_heads=hv, max_query_len=mql,
        out=out_eager, ws_q_norm=wsq, ws_k_norm=wsk,
    )
    torch.cuda.synchronize()

    cs_g = conv_state.clone()
    ss_g = ssm_state.clone()
    out_g = torch.empty_like(out_eager)
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        aiter.fused_gdn_conv_ssm_mtp_decode(
            raw_qkv, cs_g, conv_weight, conv_bias, a, b, a_log, dt_bias,
            state_indices, cu_seqlens, num_accepted, ss_g, output_gate, norm_weight,
            num_k_heads=hk, num_v_heads=hv, max_query_len=mql,
            out=out_g, ws_q_norm=wsq, ws_k_norm=wsk,
        )
    for _ in range(50):
        cs_g.copy_(conv_state)
        ss_g.copy_(ssm_state)
        cg.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_eager, out_g)
    assert torch.equal(cs_g0, cs_g)
    assert torch.equal(ss_g0, ss_g)
    print("[PASS] 50x HIP Graph replay: 100% bit-exact (out, conv_state, ssm_state)")


def test_fused_gdn_1d_state_indices_and_none_optional_args():
    """Covers P1 fixes: num_accepted_tokens=None, 1D state_indices with qlen>1,
    conv_state_len=3 (W-1), conv_bias=None, dt_bias=None, 3D output_gate, bf16 ssm_state."""
    torch.manual_seed(123)
    dev = torch.device("cuda")
    hk, hv = 4, 8
    D = (2 * hk + hv) * 128
    # Variable query lengths [2, 3, 1] across 3 requests, with 1D state_indices=[1, 2, 0]
    cu_seqlens = torch.tensor([0, 2, 5, 6], dtype=torch.int32, device=dev)
    L = int(cu_seqlens[-1].item())
    num_slots = 4
    state_indices = torch.tensor([1, 2, 0], dtype=torch.int32, device=dev)  # req 2 is NULL slot 0

    raw_qkv = torch.randn((L, D), dtype=torch.bfloat16, device=dev) * 0.25
    conv_state = torch.randn((num_slots, 3, D), dtype=torch.bfloat16, device=dev) * 0.25  # SD, W-1=3
    conv_state[0].fill_(5.5)
    conv_state[3].fill_(-3.5)  # sentinel slot to catch any cross-slot / OOB write
    conv_weight = torch.randn((D, 4), dtype=torch.bfloat16, device=dev) * 0.25
    a = torch.randn((L, hv), dtype=torch.bfloat16, device=dev) * 0.25
    b = torch.randn((L, hv), dtype=torch.bfloat16, device=dev) * 0.25
    a_log = torch.randn((hv,), dtype=torch.float32, device=dev) * 0.2
    ssm_state = torch.randn((num_slots, hv, 128, 128), dtype=torch.bfloat16, device=dev) * 0.05
    ssm_state[0].fill_(42.0)
    ssm_state[3].fill_(-17.0)
    output_gate = torch.randn((L, hv, 128), dtype=torch.bfloat16, device=dev) * 0.5  # 3D
    norm_weight = torch.ones((128,), dtype=torch.bfloat16, device=dev) * 0.9

    ref_out, ref_cs, ref_ss = _ref_fused_gdn_conv_ssm_mtp(
        raw_qkv, conv_state, conv_weight, None, a, b, a_log, None,
        state_indices, cu_seqlens, None, ssm_state, output_gate, norm_weight,
        hk, hv, apply_silu=False, use_sigmoid_gate=True,
    )

    cs_hip = conv_state.clone()
    ss_hip = ssm_state.clone()
    out_hip = aiter.fused_gdn_conv_ssm_mtp_decode(
        raw_qkv, cs_hip, conv_weight, None, a, b, a_log, None,
        state_indices, cu_seqlens, None, ss_hip, output_gate, norm_weight,
        num_k_heads=hk, num_v_heads=hv, max_query_len=4,
        apply_silu=False, use_sigmoid_gate=True,
    )
    torch.cuda.synchronize()

    cos = F.cosine_similarity(out_hip[:5].float().flatten(), ref_out[:5].float().flatten(), dim=0).item()
    ss_err = (ss_hip.float() - ref_ss.float()).abs().max().item()
    assert cos > 0.999, f"1D/None cos={cos}"
    assert ss_err < 1e-2, f"1D/None bf16 ss_err={ss_err}"
    assert torch.equal(out_hip[5], torch.zeros_like(out_hip[5])), "NULL slot request output not zeroed!"
    assert torch.equal(cs_hip, ref_cs), "1D conv_state_len=3 update mismatch!"
    assert torch.equal(cs_hip[0], conv_state[0]) and torch.equal(cs_hip[3], conv_state[3])
    assert torch.equal(ss_hip[0], ssm_state[0]) and torch.equal(ss_hip[3], ssm_state[3])
    print(f"[PASS] 1D state_indices + num_accepted=None + conv_len=3 | cos={cos:.6f}")


def test_fused_gdn_stage1_stage2_null_source_consistency():
    """When conv_slot > 0 but source_slot == 0 (or accepted == 0), neither Q/K nor V
    channels of conv_state may be mutated, and out must be zeroed."""
    torch.manual_seed(77)
    dev = torch.device("cuda")
    hk, hv, mql = 4, 8, 4
    D = (2 * hk + hv) * 128
    num_reqs = 3
    # Variable query lengths: [2, 4, 3]
    cu_seqlens = torch.tensor([0, 2, 6, 9], dtype=torch.int32, device=dev)
    L = int(cu_seqlens[-1].item())
    num_slots = 16
    conv_state_len = 3 + mql - 1

    raw_qkv = torch.randn((L, D), dtype=torch.bfloat16, device=dev) * 0.25
    conv_state = torch.randn((num_slots, D, conv_state_len), dtype=torch.bfloat16, device=dev) * 0.25
    conv_weight = torch.randn((D, 4), dtype=torch.bfloat16, device=dev) * 0.25
    a = torch.randn((L, hv), dtype=torch.bfloat16, device=dev) * 0.25
    b = torch.randn((L, hv), dtype=torch.bfloat16, device=dev) * 0.25
    a_log = torch.randn((hv,), dtype=torch.float32, device=dev) * 0.2
    ssm_state = torch.randn((num_slots, hv, 128, 128), dtype=torch.float32, device=dev) * 0.05
    output_gate = torch.randn((L, hv, 128), dtype=torch.bfloat16, device=dev) * 0.5
    norm_weight = torch.ones((128,), dtype=torch.float32, device=dev)

    # req 0: valid (qlen=2 < mql=4), accepted=1
    # req 1: conv_slot=5 > 0, accepted=2, but state_indices[1, 1] = 0 -> source_slot == 0!
    # req 2: conv_slot=9 > 0, accepted=0 -> source_slot == 0!
    state_indices = torch.tensor(
        [
            [1, 2, 3, 4],
            [5, 0, 6, 7],
            [9, 10, 11, 12],
        ],
        dtype=torch.int32,
        device=dev,
    )
    num_accepted = torch.tensor([1, 2, 0], dtype=torch.int32, device=dev)

    ref_out, ref_cs, ref_ss = _ref_fused_gdn_conv_ssm_mtp(
        raw_qkv, conv_state, conv_weight, None, a, b, a_log, None,
        state_indices, cu_seqlens, num_accepted, ssm_state, output_gate, norm_weight,
        hk, hv,
    )

    cs_hip = conv_state.clone()
    ss_hip = ssm_state.clone()
    out_hip = aiter.fused_gdn_conv_ssm_mtp_decode(
        raw_qkv, cs_hip, conv_weight, None, a, b, a_log, None,
        state_indices, cu_seqlens, num_accepted, ss_hip, output_gate, norm_weight,
        num_k_heads=hk, num_v_heads=hv, max_query_len=mql,
    )
    torch.cuda.synchronize()

    assert torch.equal(cs_hip[5], conv_state[5]), "conv_state half-updated when source_slot==0!"
    assert torch.equal(cs_hip[9], conv_state[9]), "conv_state half-updated when accepted==0!"
    assert torch.equal(cs_hip, ref_cs), "variable qlen / skipped req conv_state mismatch!"
    assert torch.equal(out_hip[2:], torch.zeros_like(out_hip[2:])), "skipped req outputs must be zero!"
    cos = F.cosine_similarity(out_hip[:2].float().flatten(), ref_out[:2].float().flatten(), dim=0).item()
    assert cos > 0.9999
    assert (ss_hip - ref_ss).abs().max().item() < 1e-3
    print(f"[PASS] Stage 1/2 NULL source_slot consistency & variable qlen | cos={cos:.6f}")


def test_fused_gdn_input_validation():
    dev = torch.device("cuda")
    hk, hv, mql = 4, 8, 4
    L = 4
    D = (2 * hk + hv) * 128
    raw_qkv = torch.zeros((L, D), dtype=torch.bfloat16, device=dev)
    conv_state_mtp = torch.zeros((8, D, 6), dtype=torch.bfloat16, device=dev)
    conv_state_short = torch.zeros((8, D, 3), dtype=torch.bfloat16, device=dev)
    conv_weight = torch.zeros((D, 4), dtype=torch.bfloat16, device=dev)
    a = torch.zeros((L, hv), dtype=torch.bfloat16, device=dev)
    b = torch.zeros((L, hv), dtype=torch.bfloat16, device=dev)
    a_log = torch.zeros((hv,), dtype=torch.float32, device=dev)
    state_indices_2d = torch.tensor([[1, 2, 3, 4]], dtype=torch.int32, device=dev)
    cu_seqlens = torch.tensor([0, 4], dtype=torch.int32, device=dev)
    num_accepted = torch.tensor([2], dtype=torch.int32, device=dev)
    ssm_state = torch.zeros((8, hv, 128, 128), dtype=torch.float32, device=dev)
    output_gate = torch.zeros((L, hv, 128), dtype=torch.bfloat16, device=dev)
    norm_weight = torch.ones((128,), dtype=torch.float32, device=dev)

    # 1. MTP conv_state too short (len=3 < 3+4-1=6)
    with pytest.raises(RuntimeError, match="conv_state length"):
        aiter.fused_gdn_conv_ssm_mtp_decode(
            raw_qkv, conv_state_short, conv_weight, None, a, b, a_log, None,
            state_indices_2d, cu_seqlens, num_accepted, ssm_state, output_gate, norm_weight,
            num_k_heads=hk, num_v_heads=hv, max_query_len=mql,
        )

    # 2. Wrong conv_bias dtype (fp32 instead of bf16)
    bad_bias = torch.zeros((D,), dtype=torch.float32, device=dev)
    with pytest.raises(RuntimeError, match="conv_bias"):
        aiter.fused_gdn_conv_ssm_mtp_decode(
            raw_qkv, conv_state_mtp, conv_weight, bad_bias, a, b, a_log, None,
            state_indices_2d, cu_seqlens, num_accepted, ssm_state, output_gate, norm_weight,
            num_k_heads=hk, num_v_heads=hv, max_query_len=mql,
        )

    # 3. Non-divisible HV / HK (would bypass integer ratio check without % check)
    with pytest.raises(RuntimeError, match="divisible"):
        aiter.fused_gdn_conv_ssm_mtp_decode(
            raw_qkv, conv_state_mtp, conv_weight, None, a, b, a_log, None,
            state_indices_2d, cu_seqlens, num_accepted, ssm_state, output_gate, norm_weight,
            num_k_heads=3, num_v_heads=4, max_query_len=mql,
        )

    # 4. max_query_len > 8
    with pytest.raises(RuntimeError, match="max_query_len"):
        aiter.fused_gdn_conv_ssm_mtp_decode(
            raw_qkv, conv_state_mtp, conv_weight, None, a, b, a_log, None,
            state_indices_2d, cu_seqlens, num_accepted, ssm_state, output_gate, norm_weight,
            num_k_heads=hk, num_v_heads=hv, max_query_len=9,
        )

    # 5. Wrong out dtype
    bad_out = torch.zeros((L, hv, 128), dtype=torch.float32, device=dev)
    with pytest.raises(RuntimeError, match="out must be"):
        aiter.fused_gdn_conv_ssm_mtp_decode(
            raw_qkv, conv_state_mtp, conv_weight, None, a, b, a_log, None,
            state_indices_2d, cu_seqlens, num_accepted, ssm_state, output_gate, norm_weight,
            num_k_heads=hk, num_v_heads=hv, max_query_len=mql, out=bad_out,
        )

    print("[PASS] input validation checks")


if __name__ == "__main__":
    test_fused_gdn_conv_ssm_mtp_accuracy_and_graph()
    test_fused_gdn_1d_state_indices_and_none_optional_args()
    test_fused_gdn_stage1_stage2_null_source_consistency()
    test_fused_gdn_input_validation()
    print("ALL PASS: test_gdn_conv_ssm_mtp_decode")
