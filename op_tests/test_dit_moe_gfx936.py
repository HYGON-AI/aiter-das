# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Exercise wave64 fusions through their public AITER entry points."""

import pytest
import torch

from aiter.ops import dit_fusions, sdma_all_to_all, tiled_moe_w8a8


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0] != "gfx936",
    reason="these HIP kernels require gfx936",
)


def equal_bits(a, b):
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def diffusion_case(ops, rows):
    torch.manual_seed(300 + rows)
    bf = torch.bfloat16

    def rand(*shape, dtype=bf):
        return torch.randn(shape, device="cuda", dtype=dtype)

    q, k, v = [rand(rows, h, 128) for h in (32, 8, 8)]
    qo, ko, vo = [torch.empty_like(x) for x in (q, k, v)]
    wq, wk = [rand(3, 128, dtype=torch.float32) for _ in range(2)]
    perm = torch.randperm(rows, device="cuda")
    rope = rand(rows, 64, dtype=torch.float32)
    bounds = (rows // 3, 2 * rows // 3, 1e-6)
    ops.qkv_permute_norm_rope(q, k, v, wq, wk, perm, rope, qo, ko, vo, *bounds)
    equal_bits(vo, v[perm])
    packed = rand(8, rows, 768)
    ops.qkv_permute_norm_rope_cp8_pack(q, k, v, wq, wk, perm, rope, packed, *bounds)
    packed_ref = torch.empty_like(packed)
    ops.cp8_qkv_pack(qo, ko, vo, packed_ref)
    equal_bits(packed, packed_ref)
    kv_packed = torch.empty((8, rows, 256), device="cuda", dtype=bf)
    ops.kv_permute_norm_rope_cp8_pack(k, v, wk, perm, rope, kv_packed, *bounds)
    equal_bits(kv_packed, packed[:, :, 512:])
    q_packed = torch.empty((8, rows, 512), device="cuda", dtype=bf)
    ops.q_permute_norm_rope_cp8_pack(q, wq, perm, rope, q_packed, *bounds)
    equal_bits(q_packed, packed[:, :, :512])

    cp = rand(8, rows, 512)
    cp2 = rand(8, rows, 512)
    restored = rand(2 * rows, 4096)
    ops.cp8_attn_output_restore(cp, cp2, restored, 2 * rows, rows)
    single = torch.empty_like(restored[:rows])
    ops.cp8_attn_slice_restore(cp, single, rows)
    equal_bits(single, cp.transpose(0, 1).reshape(rows, 4096))
    equal_bits(restored[rows:], cp2.transpose(0, 1).reshape(rows, 4096))

    inverse = rand(4096, dtype=torch.float32)
    g = rand(rows, 32, 1, dtype=torch.float32)
    out = torch.empty((rows, 4096), device="cuda", dtype=torch.int8)
    scale = rand(rows, dtype=torch.float32)
    mixed = perm * 2
    ops.attn_permute_gate_quant(restored.view(-1, 32, 128), mixed, g, inverse, out, scale)
    qcp, scp = torch.empty_like(out), torch.empty_like(scale)
    ops.attn_permute_gate_quant_cp8(cp, cp2, mixed, g, inverse, qcp, scp, 2 * rows, rows)
    equal_bits(qcp, out)
    equal_bits(scp, scale)
    residual = torch.empty_like(single)
    norm = torch.empty_like(single)
    ops.residual_rmsnorm_smoothquant(single, restored[rows:], residual, inverse, inverse,
                          out, scale, norm, 1e-6, True, True, True, True)
    equal_bits(residual, single + restored[rows:])

    key, value = rand(rows, 1, 128), rand(rows, 1, 128)
    key_out, value_out = torch.empty_like(key), torch.empty_like(value)
    ops.gather_kv_rows(key, value, perm, key_out, value_out)
    equal_bits(key_out, key[perm])
    equal_bits(value_out, value[perm])
    a, b = rand(rows, 4, 128), rand(rows, 4, 128)
    lse = rand(rows, 4, dtype=torch.float32)
    other = rand(4, rows, dtype=torch.float32)
    merged, stat = torch.empty_like(a), torch.empty_like(lse)
    ops.attention_partition_merge(a, lse, b, other, merged, stat)
    split = torch.empty_like(a)
    ops.splitkv_lse_merge(a, lse.T.contiguous(), split, 1, rows)
    equal_bits(a, split)
    return qo, ko, packed, kv_packed, q_packed, restored, qcp, scp, residual, norm, out, scale, merged, stat, split


def moe_case(ops, rows):
    torch.manual_seed(500 + rows)
    device = "cuda"
    n = (rows + 63) // 64
    padded = n * 64
    offsets = torch.tensor([0, rows], device=device, dtype=torch.int32)
    experts, starts, ends = ops.route_tiles(offsets, rows, 1, 64)
    assert torch.equal(starts[:n], torch.arange(n, device=device) * 64)
    assert torch.all(ends[:n] == rows) and torch.all(experts[:n] == 0)
    ids = torch.arange(rows, device=device, dtype=torch.int32)
    x = torch.randn(rows, 256, device=device, dtype=torch.bfloat16)
    q = torch.zeros(padded, 256, device=device, dtype=torch.int8)
    sx = torch.zeros(padded, device=device)
    inv = torch.ones(1, 256, device=device)
    ops.quantize_dynamic_in_tiles(x, q, sx, ids, experts, starts, ends, inv, 0, n, 1, 1, 64)
    equal_bits(sx[:rows], (x.float().abs().amax(1).double() / 127).float())
    weights = [torch.randint(-3, 4, (1, 256, 2560), device=device, dtype=torch.int8) for _ in range(3)]
    sg, su = [torch.rand(1, 2560, device=device) * 0.1 for _ in range(2)]
    gate_args = (q, sx, weights[0], sg, weights[1], su)
    hidden = torch.zeros(padded, 2560, dtype=torch.bfloat16, device=device)
    meta = (experts, starts, ends, 0, n)
    ops.gate_up(*gate_args, hidden, *meta, True, False, -1)
    qh = torch.zeros_like(hidden, dtype=torch.int8)
    sh = torch.zeros_like(sx)
    invd = torch.ones_like(sg)
    ops.quantize_dynamic_down_tiles(hidden, qh, sh, experts, starts, ends, invd, 0, n, 64, 0)
    fused, sf = torch.zeros_like(qh), torch.zeros_like(sh)
    ops.fused_gate_up_quant_down(*gate_args, invd, fused, sf, *meta, True, False, -1)
    equal_bits(sh[:rows], sf[:rows])
    equal_bits(qh[:rows], fused[:rows])
    routed = torch.zeros(rows, 256, device=device, dtype=torch.bfloat16)
    ops.down_project_scatter(qh, sh, weights[2], inv, routed, sx[:rows], ids, *meta, True, -1)
    repeated = routed.repeat_interleave(6, dim=0)
    reduced = torch.empty_like(routed).view(rows, 1, 256)
    ops.top6_route_reduce(repeated, reduced, rows, 1)
    equal_bits(reduced[:, 0], (routed.float() * 6).bfloat16())
    return q, sx, hidden[:rows], qh[:rows], sh[:rows], fused[:rows], sf[:rows], routed, reduced


@pytest.mark.parametrize("rows", [1, 5, 9, 17, 65])
def test_diffusion(rows):
    diffusion_case(dit_fusions, rows)


@pytest.mark.parametrize("rows", [1, 5, 9, 17, 65])
def test_moe(rows):
    moe_case(tiled_moe_w8a8, rows)


def test_reject_short_cp8_tail():
    src = torch.zeros(8, 1, 512, dtype=torch.bfloat16, device="cuda")
    out = torch.empty(3, 4096, dtype=src.dtype, device=src.device)
    with pytest.raises(RuntimeError, match="source lengths"):
        dit_fusions.cp8_attn_output_restore(src, src, out, 3, 1)


def test_reject_short_route_offsets():
    offsets = torch.zeros(2, device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="route offsets"):
        tiled_moe_w8a8.route_tiles(offsets, 64, 2, 64)


def test_sdma_slot_bounds():
    arena = sdma_all_to_all.DEFAULT_ARENA_BYTES
    qkv = sdma_all_to_all._slot_bounds(sdma_all_to_all.SLOT_QKV, arena)
    kv = sdma_all_to_all._slot_bounds(sdma_all_to_all.SLOT_KV, arena)
    q = sdma_all_to_all._slot_bounds(sdma_all_to_all.SLOT_Q, arena)
    video = sdma_all_to_all._slot_bounds(sdma_all_to_all.SLOT_VIDEO, arena)
    tail = sdma_all_to_all._slot_bounds(sdma_all_to_all.SLOT_TAIL, arena)
    assert kv[0] + kv[1] <= q[0]
    assert qkv[0] + qkv[1] <= video[0]
    assert q[0] + q[1] <= video[0]
    assert video[0] + video[1] <= tail[0]
    assert tail[0] + tail[1] == arena
    with pytest.raises(ValueError, match="invalid SDMA slot"):
        sdma_all_to_all._slot_bounds(99, arena)
    with pytest.raises(ValueError, match="exceeds initialized arena_bytes"):
        sdma_all_to_all._slot_bounds(sdma_all_to_all.SLOT_TAIL, arena - 1)
