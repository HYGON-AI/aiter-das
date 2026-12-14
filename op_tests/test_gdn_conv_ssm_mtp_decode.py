# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Accuracy, NULL slot 0 protection, DS/SD conv_state layouts, and 50x HIP Graph
replay tests for `aiter.fused_gdn_conv_ssm_mtp_decode`."""

from __future__ import annotations

import math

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

    for r in range(num_reqs):
        s_start = int(cu_seqlens[r].item())
        s_end = int(cu_seqlens[r + 1].item())
        qlen = s_end - s_start
        acc = int(num_accepted[r].item()) if num_accepted is not None else qlen
        src_col = max(0, acc - 1)
        conv_slot = int(state_indices[r, 0].item()) if state_indices.ndim == 2 else int(state_indices[r].item())
        ssm_src_slot = int(state_indices[r, src_col].item()) if state_indices.ndim == 2 else conv_slot
        if conv_slot <= 0 or ssm_src_slot <= 0:
            continue
        full_cs = (cs[conv_slot] if is_ds else cs[conv_slot].transpose(0, 1)).float()  # [D, conv_state_len]
        hist = full_cs[:, src_col : src_col + 3]  # [D, 3]
        h_state = ss[ssm_src_slot].clone()  # [HV, 128, 128]
        x_seq = raw_qkv[s_start:s_end].float()  # [qlen, D]

        buf = torch.cat([hist, x_seq.transpose(0, 1)], dim=1)  # [D, 3 + qlen]
        # Write shifted conv history back to conv_slot (cols 0..conv_state_len-1)
        new_full = buf[:, 1 : 1 + full_cs.shape[1]].to(torch.bfloat16)
        if is_ds:
            cs[conv_slot].copy_(new_full)
        else:
            cs[conv_slot].copy_(new_full.transpose(0, 1))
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

            if dst_slot > 0:
                ss[dst_slot].copy_(h_state)

            g_out = output_gate[s_start + step].view(hv, 128).float()
            rms = torch.rsqrt(o_t.pow(2).mean(dim=-1, keepdim=True) + norm_eps)
            o_norm = o_t * rms * norm_weight.float().view(1, 128) * F.silu(g_out)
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
        assert torch.equal(cs_hip[0], conv_state[0]), "NULL conv slot 0 modified!"
        assert torch.equal(ss_hip[0], ssm_state[0]), "NULL ssm slot 0 modified!"
        print(f"[PASS] is_ds={is_ds} | cos_sim={cos:.7f} | ssm_max_abs={ss_err:.6f} | slot0 intact")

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


if __name__ == "__main__":
    test_fused_gdn_conv_ssm_mtp_accuracy_and_graph()
    print("ALL PASS: test_gdn_conv_ssm_mtp_decode")
