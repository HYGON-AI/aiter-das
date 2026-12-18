# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Correctness, contract, and fusion tests for dsv4_gather_upconvert_compact_k_cache_paged."""

import json
import math
import os
import struct
import sys

import torch

try:
    import pytest
except ImportError:
    pytest = None

import aiter
from aiter.jit.core import get_module

_SRC_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if not hasattr(aiter, "dsv4_gather_upconvert_compact_k_cache_paged"):
    raise RuntimeError(
        f"`import aiter` resolved to {getattr(aiter, '__file__', '???')!r} "
        "without dsv4_gather_upconvert_compact_k_cache_paged. "
        f"Run with PYTHONPATH={_SRC_PARENT}."
    )

op_fn = aiter.dsv4_gather_upconvert_compact_k_cache_paged

SWA_PAGE_SIZE = 256
DIM_NOPE = 448
DIM_ROPE = 64
DIM_HEAD = 512
TOKEN_DATA_BYTES = 576
SCALE_BYTES = 8
TOKEN_BYTES = TOKEN_DATA_BYTES + SCALE_BYTES
FP32_MIN_NORMAL = math.ldexp(1.0, -126)


def _arch_name() -> str:
    return getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")


def _is_gfx938() -> bool:
    arch = _arch_name()
    return arch == "gfx938" or arch.startswith("gfx938:")


def _fp8_e4m3fn_to_fp32_u32(val: int) -> int:
    sign = (val & 0x80) << 24
    mag = val & 0x7F
    exp = mag >> 3
    man = mag & 0x7
    if exp == 0:
        if man == 0:
            return sign
        f = math.ldexp(float(man), -9)
        return struct.unpack("<I", struct.pack("<f", f))[0] | sign
    if mag == 0x7F:
        return 0x7FC00000 | sign
    return sign | ((exp + 120) << 23) | (man << 20)


def _u32_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def _f32_to_u32(val: float) -> int:
    try:
        return struct.unpack("<I", struct.pack("<f", val))[0]
    except OverflowError:
        return 0xFF800000 if math.copysign(1.0, val) < 0 else 0x7F800000


def _f32_to_bf16_rne_u16(bits: int) -> int:
    if (~bits & 0x7F800000) == 0:
        return (bits >> 16) & 0xFFFF
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFFFFFF
    return (bits >> 16) & 0xFFFF


def _build_lut_u16(ftz: bool = True, gfx938_nan: bool = False) -> torch.Tensor:
    """Build [256 scale_u8, 256 fp8_u8] uint16 BF16 reference lookup table."""
    lut = torch.empty((256, 256), dtype=torch.int32)
    fp8_vals = [_u32_to_f32(_fp8_e4m3fn_to_fp32_u32(f)) for f in range(256)]
    for s in range(256):
        scale = _u32_to_f32(s << 23)
        for f in range(256):
            mag = f & 0x7F
            sign16 = (f & 0x80) << 8
            if mag == 0x7F:
                lut[s, f] = (0x7FF0 if gfx938_nan else 0x7FC0) | sign16
                continue
            prod = fp8_vals[f] * scale
            if math.isnan(prod):
                lut[s, f] = 0x7FC0
                continue
            if ftz and s != 0 and s != 255 and mag != 0 and abs(prod) < FP32_MIN_NORMAL:
                lut[s, f] = sign16
                continue
            if prod == 0.0:
                lut[s, f] = sign16
                continue
            lut[s, f] = _f32_to_bf16_rne_u16(_f32_to_u32(prod))
    return lut.to(torch.uint16)


_LUT_FTZ = None
_LUT_NO_FTZ = None


def _get_luts():
    global _LUT_FTZ, _LUT_NO_FTZ
    if _LUT_FTZ is None:
        _LUT_FTZ = _build_lut_u16(ftz=True, gfx938_nan=False)
        _LUT_NO_FTZ = _build_lut_u16(ftz=False, gfx938_nan=False)
    return _LUT_FTZ, _LUT_NO_FTZ


def _make_cache(pages: int, page_size: int, pad_stride: bool, gen: torch.Generator):
    page_bytes = page_size * TOKEN_BYTES
    stride0 = page_bytes + (64 if pad_stride else 0)
    raw = torch.randint(
        0, 256, (pages, stride0), dtype=torch.uint8, generator=gen
    )
    # Keep scales mostly normal (10..240) to exercise normal FP8/BF16 values
    # and include occasional 0, subnormal-inducing 1..9, and 255.
    scale_off = page_size * TOKEN_DATA_BYTES
    scales = raw[:, scale_off : scale_off + page_size * SCALE_BYTES].view(
        pages, page_size, SCALE_BYTES
    )
    scales[:, :, :7] = torch.randint(
        0, 256, (pages, page_size, 7), dtype=torch.uint8, generator=gen
    )
    raw_gpu = raw.cuda()
    view_gpu = torch.as_strided(
        raw_gpu,
        (pages, page_size, 1, TOKEN_BYTES),
        (stride0, TOKEN_BYTES, TOKEN_BYTES, 1),
    )
    return raw, view_gpu


def _decode_row_cpu(raw: torch.Tensor, page_size: int, loc: int, lut: torch.Tensor):
    page = loc // page_size
    in_page = loc % page_size
    base = raw[page]
    data_off = in_page * TOKEN_DATA_BYTES
    scale_off = page_size * TOKEN_DATA_BYTES + in_page * SCALE_BYTES
    nope_bytes = base[data_off : data_off + DIM_NOPE].view(7, 64).to(torch.int64)
    scale_bytes = base[scale_off : scale_off + 7].to(torch.int64).unsqueeze(1)
    nope_u16 = lut[scale_bytes, nope_bytes].reshape(DIM_NOPE)
    rope_u16 = base[data_off + DIM_NOPE : data_off + TOKEN_DATA_BYTES].contiguous().view(
        torch.uint16
    )
    return torch.cat([nope_u16, rope_u16], dim=0)


def _reference_compact_cpu(
    raw_a: torch.Tensor,
    ai: torch.Tensor,
    al: torch.Tensor,
    raw_b: torch.Tensor,
    bi: torch.Tensor,
    bl: torch.Tensor,
    extra_page_size: int,
    reuse_group: int,
):
    lut_ftz, _ = _get_luts()
    q, ak = ai.shape
    bk = bi.shape[1]
    k = ak + bk
    total_a = raw_a.shape[0] * SWA_PAGE_SIZE
    total_b = raw_b.shape[0] * extra_page_size
    out = torch.zeros((q, k, 1, DIM_HEAD), dtype=torch.uint16)
    compact = torch.zeros((q, 1, k), dtype=torch.int32)
    reused = torch.zeros((q, k), dtype=torch.bool)
    for qi in range(q):
        alq = min(max(0, int(al[qi])), ak)
        blq = min(max(0, int(bl[qi])), bk)
        member = qi % reuse_group
        leader = qi - member
        lead_al = min(max(0, int(al[leader])), ak) if member != 0 else 0
        for col in range(k):
            out_off = qi * k + col
            if col < alq:
                loc = int(ai[qi, col])
                if member != 0:
                    lead_col = col if reuse_group == 5 else (col + member) % ak
                    if (
                        lead_col < lead_al
                        and 0 <= loc < total_a
                        and int(ai[leader, lead_col]) == loc
                    ):
                        compact[qi, 0, col] = leader * k + lead_col
                        reused[qi, col] = True
                        continue
                if 0 <= loc < total_a:
                    out[qi, col, 0] = _decode_row_cpu(raw_a, SWA_PAGE_SIZE, loc, lut_ftz)
                compact[qi, 0, col] = out_off
            elif col < alq + blq:
                loc = int(bi[qi, col - alq])
                if 0 <= loc < total_b:
                    out[qi, col, 0] = _decode_row_cpu(
                        raw_b, extra_page_size, loc, lut_ftz
                    )
                compact[qi, 0, col] = out_off
            else:
                compact[qi, 0, col] = 0
    return out, compact, reused


def _assert_bf16_u16_match(got_u16: torch.Tensor, ref_u16: torch.Tensor, msg: str):
    got_i = got_u16.to(torch.int32)
    ref_i = ref_u16.to(torch.int32)
    got_nan = (got_i & 0x7FFF) > 0x7F80
    ref_nan = (ref_i & 0x7FFF) > 0x7F80
    # NaNs must agree on NaN-ness; non-NaNs must be bit-exact (including signed zero).
    assert torch.equal(got_nan, ref_nan), f"{msg}: NaN mask mismatch"
    diff = (got_u16 != ref_u16) & ~ref_nan
    if diff.any():
        idx = diff.nonzero(as_tuple=False)[0].tolist()
        raise AssertionError(
            f"{msg}: {int(diff.sum())} mismatches, first at {idx}: "
            f"got=0x{int(got_u16[tuple(idx)]):04x} ref=0x{int(ref_u16[tuple(idx)]):04x}"
        )


def _expect_raises(exc_type, fn, *args, **kwargs):
    if pytest is not None:
        with pytest.raises(exc_type):
            fn(*args, **kwargs)
        return
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} from {fn}")


def test_torch_compile_schema():
    op = torch.ops.aiter.dsv4_gather_upconvert_compact_k_cache_paged.default
    writable = {
        arg.name
        for arg in op._schema.arguments
        if arg.alias_info is not None and arg.alias_info.is_write
    }
    assert writable == {"out", "compact_indices", "out_lengths"}


def test_exports_and_config():
    assert aiter.ops.dsv4_gather_upconvert.dsv4_gather_upconvert_compact_k_cache_paged is op_fn
    assert hasattr(torch.ops.aiter, "dsv4_gather_upconvert_compact_k_cache_paged")
    cfg_path = os.path.join(
        os.path.dirname(os.path.abspath(aiter.__file__)),
        "jit",
        "optCompilerConfig.json",
    )
    with open(cfg_path, "r") as f:
        cfg = json.load(f)
    entry = cfg["module_dsv4_gather_upconvert"]
    assert "require_aicc" not in entry
    assert len(entry["srcs"]) == 2

    # Trigger build/load via a minimal q=0 call.
    empty_a = torch.empty((0, 256, 1, TOKEN_BYTES), dtype=torch.uint8, device="cuda")
    empty_i = torch.empty((0, 0), dtype=torch.int32, device="cuda")
    empty_l = torch.empty((0,), dtype=torch.int32, device="cuda")
    empty_o = torch.empty((0, 0, 1, DIM_HEAD), dtype=torch.bfloat16, device="cuda")
    empty_c = torch.empty((0, 1, 0), dtype=torch.int32, device="cuda")
    op_fn(empty_a, empty_i, empty_l, empty_a, empty_i, empty_l, empty_o, empty_c, 256)

    md = get_module("module_dsv4_gather_upconvert")
    assert hasattr(md, "dsv4_gather_upconvert_compact_k_cache_paged")
    assert not hasattr(md, "dsv4_gather_upconvert_combined_k_cache_paged")
    assert not hasattr(md, "dsv4_gather_upconvert_query_reuse_k_cache_paged")


def test_torch_compile_inference_cache():
    # AOTAutograd must not copy back to inference tensors outside inference mode.
    with torch.inference_mode():
        a = torch.zeros((1, SWA_PAGE_SIZE, 1, TOKEN_BYTES), dtype=torch.uint8, device="cuda")
        b = torch.zeros((1, 2, 1, TOKEN_BYTES), dtype=torch.uint8, device="cuda")
        ai = torch.zeros((1, 1), dtype=torch.int32, device="cuda")
        bi = torch.zeros_like(ai)
        al = torch.ones((1,), dtype=torch.int32, device="cuda")
        bl = torch.ones_like(al)

    compiled = torch.compile(op_fn, backend="aot_eager", fullgraph=True)
    for with_lengths in (False, True):
        out = torch.full((2, DIM_HEAD), -1, dtype=torch.bfloat16, device="cuda")
        ids = torch.full((2,), -1, dtype=torch.int32, device="cuda")
        ol = torch.zeros_like(al) if with_lengths else None
        compiled(a, ai, al, b, bi, bl, out, ids, 2, out_lengths=ol)
        assert torch.equal(out, torch.zeros_like(out))
        assert ids.tolist() == [0, 1]
        if with_lengths:
            assert ol.item() == 2


def test_exhaustive_fp8_ue8m0():
    lut_ftz, lut_no_ftz = _get_luts()
    s_grid = torch.arange(256).unsqueeze(1)
    f_grid = torch.arange(256).unsqueeze(0)
    is_fp8_nan = ((f_grid & 0x7F) == 0x7F).expand(256, 256)
    is_zero_x_inf = (s_grid == 255) & ((f_grid & 0x7F) == 0)
    ftz_diff_mask = lut_ftz != lut_no_ftz

    for use_fallback in (False, True):
        # Populate all 7 scale tiles (448 NoPE bytes) with repeating 0..255
        # and distinct BF16 RoPE patterns so every lane 0..63 is exercised.
        raw = torch.zeros((1, 256 * TOKEN_BYTES), dtype=torch.uint8, device="cuda")
        data = torch.zeros((256, TOKEN_DATA_BYTES), dtype=torch.uint8, device="cuda")
        nope_pat = (torch.arange(DIM_NOPE, dtype=torch.int32, device="cuda") & 0xFF).to(
            torch.uint8
        )
        data[:, :DIM_NOPE] = nope_pat.unsqueeze(0)
        rope_pat = torch.arange(
            256 * DIM_ROPE, dtype=torch.int32, device="cuda"
        ).view(256, DIM_ROPE).to(torch.uint16)
        data[:, DIM_NOPE:TOKEN_DATA_BYTES] = rope_pat.view(torch.uint8)
        raw[0, : 256 * TOKEN_DATA_BYTES] = data.reshape(-1)
        scales = torch.zeros((256, SCALE_BYTES), dtype=torch.uint8, device="cuda")
        for tile in range(7):
            scales[:, tile] = (
                (torch.arange(256, dtype=torch.int32, device="cuda") + tile * 37) & 0xFF
            ).to(torch.uint8)
        raw[0, 256 * TOKEN_DATA_BYTES :] = scales.reshape(-1)
        view = torch.as_strided(
            raw, (1, 256, 1, TOKEN_BYTES), (256 * TOKEN_BYTES, TOKEN_BYTES, TOKEN_BYTES, 1)
        )
        if use_fallback:
            ai = torch.full((1, 512), -1, dtype=torch.int32, device="cuda")
            ai[0, 0::2] = torch.arange(256, dtype=torch.int32, device="cuda")
            k = 512
        else:
            ai = torch.arange(256, dtype=torch.int32, device="cuda").unsqueeze(0)
            k = 256
        al = torch.tensor([k], dtype=torch.int32, device="cuda")
        bi = torch.empty((1, 0), dtype=torch.int32, device="cuda")
        bl = torch.zeros((1,), dtype=torch.int32, device="cuda")
        out = torch.full((1, k, 1, DIM_HEAD), 1.5, dtype=torch.bfloat16, device="cuda")
        ids = torch.full((1, 1, k), -9, dtype=torch.int32, device="cuda")
        op_fn(view, ai, al, view, bi, bl, out, ids, 256, reuse_group=1)
        torch.cuda.synchronize()

        got_all = (out[0, 0::2, 0] if use_fallback else out[0, :, 0]).view(torch.uint16).cpu()
        assert torch.equal(got_all[:, DIM_NOPE:], rope_pat.cpu())
        # Check all 7 scale tiles against lut_ftz.
        ref_all = _reference_compact_cpu(
            raw.cpu(), ai.cpu(), al.cpu(), raw.cpu(), bi.cpu(), bl.cpu(), 256, 1
        )[0][0]
        ref_valid = ref_all[0::2, 0] if use_fallback else ref_all[:, 0]
        _assert_bf16_u16_match(got_all, ref_valid, f"all_tiles fallback={use_fallback}")

        # Tile 0 has identity scale s = row, and columns 0..255 have fp8 = col
        # with scale shifted by tile * 37, so check the full 256x256 grid cleanly
        # by placing scale=row on tiles 0..3 as well.
        scales[:, :4] = torch.arange(256, dtype=torch.uint8, device="cuda").unsqueeze(1)
        raw[0, 256 * TOKEN_DATA_BYTES :] = scales.reshape(-1)
        op_fn(view, ai, al, view, bi, bl, out, ids, 256, reuse_group=1)
        torch.cuda.synchronize()
        got = (out[0, 0::2, 0, :256] if use_fallback else out[0, :, 0, :256]).view(
            torch.uint16
        ).cpu()

        # Non-NaN pairs must match FTZ reference bit-for-bit.
        non_nan = ~is_fp8_nan & ~is_zero_x_inf
        diff_ftz = (got != lut_ftz) & non_nan
        if diff_ftz.any():
            bad = diff_ftz.nonzero(as_tuple=False)[:8].tolist()
            samples = [
                (s, f, hex(int(got[s, f])), hex(int(lut_ftz[s, f])), hex(int(lut_no_ftz[s, f])))
                for s, f in bad
            ]
            raise AssertionError(
                f"fallback={use_fallback} FTZ mismatch count={int(diff_ftz.sum())} samples={samples}"
            )
        # Verify FTZ actually flushed expected subnormals (default aiter flag).
        assert torch.equal(got[ftz_diff_mask], lut_ftz[ftz_diff_mask])
        assert int(ftz_diff_mask.sum()) > 0
        # Verify NaN payloads for FP8 NaNs (0x7f, 0xff) and 0 * inf.
        expected_nan = (
            (0x7FF0 if _is_gfx938() else 0x7FC0) | ((f_grid & 0x80) << 8)
        ).expand(256, 256)
        assert torch.equal(
            got[is_fp8_nan].to(torch.int32), expected_nan[is_fp8_nan]
        ), f"fallback={use_fallback} fp8 NaN payload mismatch: got_uniq={sorted({hex(int(x)) for x in got[is_fp8_nan]})}"
        got_zi = got[is_zero_x_inf].to(torch.int32)
        assert torch.all((got_zi & 0x7FFF) > 0x7F80), "0 * inf must produce NaN"


def test_group5_same_column_reuse():
    # Only the leader's first two slots are valid. The last column is outside
    # its prefix, and a matching negative slot must still produce a zero row.
    gen = torch.Generator().manual_seed(5)
    _, a = _make_cache(1, SWA_PAGE_SIZE, False, gen)
    _, b = _make_cache(1, 2, False, gen)
    ai = torch.tensor(
        [[10, 20, -1, 30], [10, 20, -1, 30], [20, 10, 10, 30],
         [10, 20, -1, 30], [10, 21, 10, 30]],
        dtype=torch.int32, device="cuda",
    )
    al = torch.tensor([3, 4, 4, 1, 4], dtype=torch.int32, device="cuda")
    bi = torch.ones((5, 1), dtype=torch.int32, device="cuda")
    bl = torch.ones_like(al)
    out = torch.full((5, 5, 1, DIM_HEAD), -7.0, dtype=torch.bfloat16, device="cuda")
    ids = torch.full((5, 1, 5), -1, dtype=torch.int32, device="cuda")
    op_fn(a, ai, al, b, bi, bl, out, ids, 2, reuse_group=5)

    assert ids[:, 0].tolist() == [
        [0, 1, 2, 3, 0],       # Extra starts at the leader's actual SWA length.
        [0, 1, 7, 8, 9],       # Same slots, but only columns 0 and 1 can share.
        [10, 11, 12, 13, 14],  # Matching slots in other columns cannot share.
        [0, 16, 0, 0, 0],      # Short follower, identical extra slot stays local.
        [0, 21, 22, 23, 24],
    ]
    assert (out.view(-1, DIM_HEAD)[[5, 6, 15, 20]] == -7.0).all()
    assert (out[1, 2] == 0).all()


def test_group5_swa_only_paths():
    # Exercises reuse_group=5 with bk=0: both-hit, both-miss, mixed hit/miss
    # pairs, OOB/negative slots, odd ak / odd alq / alq==0, padded stride,
    # non-zero bl in out_lengths, and CUDAGraph replay.
    gen = torch.Generator().manual_seed(20261218)
    raw_a, a_gpu = _make_cache(1, SWA_PAGE_SIZE, True, gen)
    _, b_gpu = _make_cache(1, 256, False, gen)

    # q=10 (2 groups), ak=9 (odd -> hits 2-row path on pairs 0..3 and tail on col 8)
    q, ak = 10, 9
    ai = torch.tensor(
        [
            [10, 11, 12, 13, 14, 15, -1, 256, 18],  # leader 0 (valid len 9)
            [10, 11, 12, 99, 98, 15, -1, 256, 18],  # m=1: (H,H), (H,M), (M,H), (OOB,OOB), tail H
            [90, 91, 92, 93, 14, 15, 16, 17, 99],   # m=2: (M,M), (M,M), (H,H), (M,M), tail M
            [10, 11, 12, 13, 14, 15, 16, 17, 18],   # m=3: odd alq=5 -> pairs (H,H),(H,H), tail H, pad
            [10, 11, 12, 13, 14, 15, 16, 17, 18],   # m=4: alq=0 -> all padded
            [20, 21, 22, 23, 24, 25, 26, 27, 28],   # leader 1 (short alq=3)
            [20, 21, 22, 23, 24, 25, 26, 27, 28],   # m=1: alq=7 > lead_al=3 -> (H,H),(H,M),(M,M),tail M
            [20, 80, 81, 23, 24, 25, 26, 27, 28],   # m=2: alq=4 -> (H,M),(M,M), pad
            [80, 21, 22, 23, 24, 25, 26, 27, 28],   # m=3: alq=2 -> (M,H), pad
            [20, 21, 22, 23, 24, 25, 26, 27, 28],   # m=4: alq=-4 -> clamped to 0, raw in out_lengths
        ],
        dtype=torch.int32,
    )
    al = torch.tensor([9, 9, 9, 5, 0, 3, 7, 4, 2, -4], dtype=torch.int32)
    bi = torch.empty((q, 0), dtype=torch.int32)
    bl = torch.tensor([10, -3, 0, 7, 0x7FFFFFFF, 1, 2, 3, 4, 5], dtype=torch.int32)

    ai_g, al_g, bi_g, bl_g = ai.cuda(), al.cuda(), bi.cuda(), bl.cuda()
    for with_ol in (False, True):
        out_g = torch.full((q, ak, 1, DIM_HEAD), -7.0, dtype=torch.bfloat16, device="cuda")
        ids_g = torch.full((q, 1, ak), -123, dtype=torch.int32, device="cuda")
        ol_g = torch.full((q,), -55, dtype=torch.int32, device="cuda") if with_ol else None
        op_fn(
            a_gpu, ai_g, al_g, b_gpu, bi_g, bl_g, out_g, ids_g, 256,
            reuse_group=5, out_lengths=ol_g,
        )
        torch.cuda.synchronize()
        ref_out, ref_ids, reused = _reference_compact_cpu(
            raw_a, ai, al, torch.zeros((1, 256 * TOKEN_BYTES), dtype=torch.uint8),
            bi, bl, 256, 5,
        )
        assert reused.any()
        assert torch.equal(ids_g.cpu(), ref_ids)
        got_out = out_g.view(torch.uint16).cpu()
        assert (got_out.view(torch.bfloat16)[reused] == -7.0).all()
        _assert_bf16_u16_match(got_out[~reused], ref_out[~reused], f"g5_swa_only with_ol={with_ol}")
        if with_ol:
            exp_ol = ((al.to(torch.int64) + bl.to(torch.int64)) & 0xFFFFFFFF).to(torch.int32)
            assert torch.equal(ol_g.cpu(), exp_ol)

    # CUDAGraph replay on G5 SWA-only path
    out_g = torch.empty((q, ak, 1, DIM_HEAD), dtype=torch.bfloat16, device="cuda")
    ids_g = torch.empty((q, 1, ak), dtype=torch.int32, device="cuda")
    ol_g = torch.empty((q,), dtype=torch.int32, device="cuda")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        op_fn(a_gpu, ai_g, al_g, b_gpu, bi_g, bl_g, out_g, ids_g, 256, reuse_group=5, out_lengths=ol_g)
    stream.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        op_fn(a_gpu, ai_g, al_g, b_gpu, bi_g, bl_g, out_g, ids_g, 256, reuse_group=5, out_lengths=ol_g)
    stream.synchronize()
    for step in range(5):
        al_g.fill_(step % (ak + 1))
        bl_g.fill_(step + 2)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(ol_g, al_g + bl_g)


def test_shapes_reuse_and_stride():
    gen = torch.Generator().manual_seed(20261217)
    cases = [
        (1, 0, 1, 2, 1, False),
        (1, 1, 0, 256, 1, True),
        (3, 13, 17, 64, 1, False),
        (7, 16, 19, 128, 1, True),
        (6, 5, 0, 2, 6, False),
        (6, 5, 7, 64, 6, True),
        (12, 16, 20, 128, 6, False),
        (18, 33, 35, 256, 6, True),
        (12, 128, 64, 128, 6, False),
        (12, 64, 128, 256, 1, True),
        (5, 3, 2, 2, 5, False),
        (10, 4, 3, 64, 5, True),
        (10, 17, 15, 128, 5, False),
        (5, 192, 0, 256, 5, True),
    ]
    total_reused_seen = 0
    for q, ak, bk, extra_page, group, pad_stride in cases:
        k = ak + bk
        pages_a = 2
        pages_b = max(2, (512 + extra_page - 1) // extra_page)
        total_a = pages_a * SWA_PAGE_SIZE
        total_b = pages_b * extra_page
        raw_a, a_gpu = _make_cache(pages_a, SWA_PAGE_SIZE, pad_stride, gen)
        raw_b, b_gpu = _make_cache(pages_b, extra_page, pad_stride, gen)

        ai = torch.randint(-4, total_a + 4, (q, ak), dtype=torch.int32, generator=gen)
        bi = torch.randint(-4, total_b + 4, (q, bk), dtype=torch.int32, generator=gen)
        al = torch.randint(0, ak + 1, (q,), dtype=torch.int32, generator=gen)
        bl = torch.randint(0, bk + 1, (q,), dtype=torch.int32, generator=gen)
        if q >= 2 and ak > 0:
            al[1] = -3  # negative length must clamp to 0 for gather, stay raw in sum
        if group > 1:
            for g0 in range(0, q, group):
                al[g0 : g0 + group] = ak
                base = torch.randint(0, total_a, (ak,), dtype=torch.int32, generator=gen)
                ai[g0] = base
                for m in range(1, group):
                    ai[g0 + m] = base if group == 5 else base.roll(-m)
                    # Break reuse on one column to verify both hit and miss paths.
                    ai[g0 + m, 0] = -1 if m == 1 else (int(ai[g0 + m, 0]) + 1) % total_a

        ai_g, al_g = ai.cuda(), al.cuda()
        bi_g, bl_g = bi.cuda(), bl.cuda()
        out_g = torch.full((q, k, 1, DIM_HEAD), -7.0, dtype=torch.bfloat16, device="cuda")
        ids_g = torch.full((q, 1, k), -123, dtype=torch.int32, device="cuda")
        ol_g = torch.full((q,), -55, dtype=torch.int32, device="cuda")

        op_fn(
            a_gpu, ai_g, al_g, b_gpu, bi_g, bl_g, out_g, ids_g,
            extra_page, reuse_group=group, out_lengths=ol_g,
        )
        torch.cuda.synchronize()

        ref_out, ref_ids, reused = _reference_compact_cpu(
            raw_a, ai, al, raw_b, bi, bl, extra_page, group
        )
        if group > 1:
            assert reused.any(), f"reuse did not trigger for case {(q, ak, bk, extra_page)}"
            total_reused_seen += int(reused.sum())
        assert torch.equal(ids_g.cpu(), ref_ids), f"compact mismatch for {(q, ak, bk, extra_page, group)}"
        got_out = out_g.view(torch.uint16).cpu()
        keep = ~reused
        _assert_bf16_u16_match(
            got_out[keep], ref_out[keep], f"out mismatch for {(q, ak, bk, extra_page, group, pad_stride)}"
        )
        # Reused follower entries must point to rows matching the leader's output.
        if reused.any():
            assert (got_out.view(torch.bfloat16)[reused] == -7.0).all(), "reused rows were overwritten"
            flat_got = got_out.view(q * k, DIM_HEAD)
            flat_ref = ref_out.view(q * k, DIM_HEAD)
            for qi in range(q):
                for col in range(k):
                    if reused[qi, col]:
                        idx = int(ref_ids[qi, 0, col])
                        _assert_bf16_u16_match(flat_got[idx], flat_ref[idx], "reused target")

        exp_ol = ((al.to(torch.int64) + bl.to(torch.int64)) & 0xFFFFFFFF).to(torch.int32)
        assert torch.equal(ol_g.cpu(), exp_ol), f"out_lengths mismatch for {(q, ak, bk)}"
    assert total_reused_seen > 0


def test_lengths_exceeding_k_clamped():
    gen = torch.Generator().manual_seed(202612171)
    cases = [
        (2, 1, 0, 2, 1),     # odd combined=1, SWA-only, bk=0
        (2, 0, 3, 64, 1),    # odd combined=3, extra-only, ak=0
        (3, 3, 2, 128, 1),   # odd combined=5, 2-row fast paths at col0=combined-1
        (6, 5, 0, 2, 6),     # group=6 boundary ak=5, member=5, odd combined=5
        (6, 5, 2, 256, 6),   # group=6 boundary ak=5, odd combined=7
        (6, 6, 5, 128, 6),   # group=6, odd combined=11
        (5, 0, 3, 64, 5),    # group=5, extra only
        (5, 1, 2, 256, 5),   # group=5, single SWA column
        (5, 1, 0, 256, 5),   # group=5 SWA-only, odd ak=1
        (5, 5, 0, 128, 5),   # group=5 SWA-only, odd ak=5
        (10, 6, 0, 2, 5),    # group=5 SWA-only, even ak=6, 2 groups
    ]
    raw_a, a_gpu = _make_cache(1, SWA_PAGE_SIZE, False, gen)
    canary_rows = 2
    for q, ak, bk, extra_page, group in cases:
        k = ak + bk
        raw_b, b_gpu = _make_cache(1, extra_page, False, gen)
        ai = torch.randint(0, SWA_PAGE_SIZE, (q, ak), dtype=torch.int32, generator=gen)
        bi = torch.randint(0, extra_page, (q, bk), dtype=torch.int32, generator=gen)
        if group > 1:
            for g0 in range(0, q, group):
                for m in range(1, group):
                    ai[g0 + m] = ai[g0] if group == 5 else ai[g0].roll(-m)

        al_vals = [ak + 1, 0x7FFFFFFF, -2147483648, 0, ak, ak + 9]
        bl_vals = [bk + 1, 0x7FFFFFFF, bk + 50, -7, 0x7FFFFFFF, bk + 3]
        al = torch.tensor([al_vals[i % len(al_vals)] for i in range(q)], dtype=torch.int32)
        bl = torch.tensor([bl_vals[i % len(bl_vals)] for i in range(q)], dtype=torch.int32)

        # Attach trailing canary rows to detect 1-row OOB writes when combined is odd.
        out_pad = torch.full(
            (q * k + canary_rows, DIM_HEAD), 3.25, dtype=torch.bfloat16, device="cuda"
        )
        ids_pad = torch.full(
            (q * k + canary_rows,), 0x5A5A5A5A, dtype=torch.int32, device="cuda"
        )
        out_g = out_pad[: q * k].view(q, k, 1, DIM_HEAD)
        ids_g = ids_pad[: q * k].view(q, 1, k)
        ol_g = torch.empty((q,), dtype=torch.int32, device="cuda")

        op_fn(
            a_gpu, ai.cuda(), al.cuda(), b_gpu, bi.cuda(), bl.cuda(),
            out_g, ids_g, extra_page, reuse_group=group, out_lengths=ol_g,
        )
        torch.cuda.synchronize()

        # Trailing canary rows must remain untouched.
        assert torch.all(out_pad[q * k :].view(torch.uint16) == torch.tensor(3.25, dtype=torch.bfloat16, device="cuda").view(torch.uint16))
        assert torch.all(ids_pad[q * k :] == 0x5A5A5A5A)

        ref_out, ref_ids, reused = _reference_compact_cpu(
            raw_a, ai, al, raw_b, bi, bl, extra_page, group
        )
        assert torch.equal(ids_g.cpu(), ref_ids), f"compact mismatch for {(q, ak, bk, group)}"
        got_out = out_g.view(torch.uint16).cpu()
        keep = ~reused
        _assert_bf16_u16_match(got_out[keep], ref_out[keep], f"clamp out {(q, ak, bk, group)}")

        # out_lengths stays the raw unclamped two's-complement int32 sum.
        exp_ol = ((al.to(torch.int64) + bl.to(torch.int64)) & 0xFFFFFFFF).to(torch.int32)
        assert torch.equal(ol_g.cpu(), exp_ol), f"out_lengths mismatch for {(q, ak, bk, group)}"


def test_out_lengths_variants_and_cudagraph():
    gen = torch.Generator().manual_seed(42)
    q, ak, bk, page = 12, 16, 16, 128
    k = ak + bk
    _, a_g = _make_cache(1, 256, False, gen)
    _, b_g = _make_cache(2, page, False, gen)
    ai_g = torch.randint(0, 256, (q, ak), dtype=torch.int32, generator=gen).cuda()
    bi_g = torch.randint(0, 256, (q, bk), dtype=torch.int32, generator=gen).cuda()
    buf = torch.empty((3 * q + 2,), dtype=torch.int32, device="cuda")
    al_g = buf[:q]
    bl_g = buf[q : 2 * q]
    ol_disjoint = buf[2 * q : 3 * q]
    al_g.copy_(torch.arange(q, dtype=torch.int32) % (ak + 1))
    bl_g.copy_((torch.arange(q, dtype=torch.int32) * 3) % (bk + 1))

    out1 = torch.empty((q, k, 1, DIM_HEAD), dtype=torch.bfloat16, device="cuda")
    ids1 = torch.empty((q, 1, k), dtype=torch.int32, device="cuda")
    # Omitted out_lengths
    op_fn(a_g, ai_g, al_g, b_g, bi_g, bl_g, out1, ids1, page, reuse_group=6)
    # Explicit None
    out2 = torch.empty_like(out1)
    ids2 = torch.empty_like(ids1)
    op_fn(a_g, ai_g, al_g, b_g, bi_g, bl_g, out2, ids2, page, reuse_group=6, out_lengths=None)
    assert torch.equal(ids1, ids2)
    # Positional + disjoint slice of same backing storage
    out3 = torch.empty_like(out1)
    ids3 = torch.empty_like(ids1)
    op_fn(a_g, ai_g, al_g, b_g, bi_g, bl_g, out3, ids3, page, 6, ol_disjoint)
    assert torch.equal(ol_disjoint, al_g + bl_g)
    assert torch.equal(ids1, ids3)

    # q > 0, k == 0 path (including group=6 and int32 wraparound)
    ai0 = torch.empty((q, 0), dtype=torch.int32, device="cuda")
    bi0 = torch.empty((q, 0), dtype=torch.int32, device="cuda")
    out0 = torch.empty((q, 0, 1, DIM_HEAD), dtype=torch.bfloat16, device="cuda")
    ids0 = torch.empty((q, 1, 0), dtype=torch.int32, device="cuda")
    al_wrap = torch.tensor([0x7FFFFFFF, -5] + [1] * (q - 2), dtype=torch.int32, device="cuda")
    bl_wrap = torch.tensor([1, 2] + [3] * (q - 2), dtype=torch.int32, device="cuda")
    ol0 = torch.empty((q,), dtype=torch.int32, device="cuda")
    op_fn(a_g, ai0, al_wrap, b_g, bi0, bl_wrap, out0, ids0, page, reuse_group=6, out_lengths=ol0)
    exp_wrap = ((al_wrap.to(torch.int64) + bl_wrap.to(torch.int64)) & 0xFFFFFFFF).to(torch.int32)
    assert torch.equal(ol0, exp_wrap)
    op_fn(a_g, ai0, al_wrap, b_g, bi0, bl_wrap, out0, ids0, page, reuse_group=6)

    # q == 0 with non-None empty out_lengths
    e_i = torch.empty((0, 0), dtype=torch.int32, device="cuda")
    e_l = torch.empty((0,), dtype=torch.int32, device="cuda")
    e_o = torch.empty((0, 0, 1, DIM_HEAD), dtype=torch.bfloat16, device="cuda")
    e_c = torch.empty((0, 1, 0), dtype=torch.int32, device="cuda")
    op_fn(a_g, e_i, e_l, b_g, e_i, e_l, e_o, e_c, page, reuse_group=6, out_lengths=e_l)

    # CUDAGraph capture & 10x replay
    ol_g = torch.zeros((q,), dtype=torch.int32, device="cuda")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        op_fn(a_g, ai_g, al_g, b_g, bi_g, bl_g, out1, ids1, page, reuse_group=6, out_lengths=ol_g)
    stream.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        op_fn(a_g, ai_g, al_g, b_g, bi_g, bl_g, out1, ids1, page, reuse_group=6, out_lengths=ol_g)
    stream.synchronize()
    for step in range(10):
        al_g.fill_(step % (ak + 1))
        bl_g.fill_((step * 2 + 1) % (bk + 1))
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(ol_g, al_g + bl_g)


def test_contract_errors():
    q, ak, bk, page = 6, 8, 8, 128
    k = ak + bk
    a = torch.zeros((1, 256, 1, TOKEN_BYTES), dtype=torch.uint8, device="cuda")
    b = torch.zeros((1, page, 1, TOKEN_BYTES), dtype=torch.uint8, device="cuda")
    ai = torch.zeros((q, ak), dtype=torch.int32, device="cuda")
    bi = torch.zeros((q, bk), dtype=torch.int32, device="cuda")
    buf = torch.zeros((3 * q,), dtype=torch.int32, device="cuda")
    al = buf[:q]
    bl = buf[q : 2 * q]
    out = torch.zeros((q, k, 1, DIM_HEAD), dtype=torch.bfloat16, device="cuda")
    ids = torch.zeros((q, 1, k), dtype=torch.int32, device="cuda")

    for bad_g in (0, 2, 4, -1, 7):
        _expect_raises(RuntimeError, op_fn, a, ai, al, b, bi, bl, out, ids, page, reuse_group=bad_g)
    # Invalid reuse_group rejected even when q == 0 or k == 0
    ei = torch.empty((0, 0), dtype=torch.int32, device="cuda")
    el = torch.empty((0,), dtype=torch.int32, device="cuda")
    eo = torch.empty((0, 0, 1, DIM_HEAD), dtype=torch.bfloat16, device="cuda")
    ec = torch.empty((0, 1, 0), dtype=torch.int32, device="cuda")
    _expect_raises(RuntimeError, op_fn, a, ei, el, b, ei, el, eo, ec, page, reuse_group=4)
    op_fn(a, ei, el, b, ei, el, eo, ec, page, reuse_group=5)
    ai0 = torch.empty((q, 0), dtype=torch.int32, device="cuda")
    eo0 = torch.empty((q, 0, 1, DIM_HEAD), dtype=torch.bfloat16, device="cuda")
    ec0 = torch.empty((q, 1, 0), dtype=torch.int32, device="cuda")
    _expect_raises(RuntimeError, op_fn, a, ai0, al, b, ai0, bl, eo0, ec0, page, reuse_group=4)
    op_fn(a, ai0, al, b, ai0, bl, eo0, ec0, page, reuse_group=5)

    for bad_p in (1, 4, 16, 32, 512):
        _expect_raises(RuntimeError, op_fn, a, ai, al, b, bi, bl, out, ids, bad_p)

    # Incomplete groups for reuse_group=5 and 6
    _expect_raises(RuntimeError, op_fn, a, ai, al, b, bi, bl, out, ids, page, reuse_group=5)
    ai7 = torch.zeros((7, ak), dtype=torch.int32, device="cuda")
    bi7 = torch.zeros((7, bk), dtype=torch.int32, device="cuda")
    l7 = torch.zeros((7,), dtype=torch.int32, device="cuda")
    o7 = torch.zeros((7, k, 1, DIM_HEAD), dtype=torch.bfloat16, device="cuda")
    c7 = torch.zeros((7, 1, k), dtype=torch.int32, device="cuda")
    _expect_raises(RuntimeError, op_fn, a, ai7, l7, b, bi7, l7, o7, c7, page, reuse_group=6)

    # group=6 with ak < 5 (and k > 0)
    ai4 = torch.zeros((6, 4), dtype=torch.int32, device="cuda")
    o4 = torch.zeros((6, 4 + bk, 1, DIM_HEAD), dtype=torch.bfloat16, device="cuda")
    c4 = torch.zeros((6, 1, 4 + bk), dtype=torch.int32, device="cuda")
    _expect_raises(RuntimeError, op_fn, a, ai4, al, b, bi, bl, o4, c4, page, reuse_group=6)

    # out_lengths overlap / dtype / shape / contiguity / device
    _expect_raises(RuntimeError, op_fn, a, ai, al, b, bi, bl, out, ids, page, out_lengths=al)
    _expect_raises(RuntimeError, op_fn, a, ai, al, b, bi, bl, out, ids, page, out_lengths=bl)
    _expect_raises(RuntimeError, op_fn, a, ai, al, b, bi, bl, out, ids, page, out_lengths=buf[1 : q + 1])
    _expect_raises(RuntimeError, op_fn, a, ai, al, b, bi, bl, out, ids, page, out_lengths=buf[q - 1 : 2 * q - 1])
    _expect_raises(RuntimeError, op_fn, a, ai, al, b, bi, bl, out, ids, page, out_lengths=torch.zeros((q,), dtype=torch.int64, device="cuda"))
    _expect_raises(RuntimeError, op_fn, a, ai, al, b, bi, bl, out, ids, page, out_lengths=torch.zeros((q + 1,), dtype=torch.int32, device="cuda"))
    _expect_raises(RuntimeError, op_fn, a, ai, al, b, bi, bl, out, ids, page, out_lengths=buf[::2][:q])
    _expect_raises(RuntimeError, op_fn, a, ai, al, b, bi, bl, out, ids, page, out_lengths=torch.zeros((q,), dtype=torch.int32))

    # Bad cache / tensor contracts
    _expect_raises(RuntimeError, op_fn, a.cpu(), ai, al, b, bi, bl, out, ids, page)
    _expect_raises(RuntimeError, op_fn, a, ai.view(-1), al, b, bi, bl, out, ids, page)
    _expect_raises(RuntimeError, op_fn, a, ai, al.to(torch.int64), b, bi, bl, out, ids, page)
    _expect_raises(RuntimeError, op_fn, a, ai, al, b, bi, bl, out.to(torch.float16), ids, page)
    _expect_raises(RuntimeError, op_fn, a, ai, al, b, bi, bl, out, ids.view(-1)[:-1], page)

    # 16-byte alignment contracts for cache pointers, cache page strides, and out pointer
    raw_b2_bad_stride = torch.zeros((2, 2 * TOKEN_BYTES + 1), dtype=torch.uint8, device="cuda")
    b2_bad_stride = torch.as_strided(
        raw_b2_bad_stride, (2, 2, 1, TOKEN_BYTES),
        (2 * TOKEN_BYTES + 1, TOKEN_BYTES, TOKEN_BYTES, 1),
    )
    _expect_raises(RuntimeError, op_fn, a, ai, al, b2_bad_stride, bi, bl, out, ids, 2)

    raw_a_bad_stride = torch.zeros((2, SWA_PAGE_SIZE * TOKEN_BYTES + 8), dtype=torch.uint8, device="cuda")
    a_bad_stride = torch.as_strided(
        raw_a_bad_stride, (2, SWA_PAGE_SIZE, 1, TOKEN_BYTES),
        (SWA_PAGE_SIZE * TOKEN_BYTES + 8, TOKEN_BYTES, TOKEN_BYTES, 1),
    )
    _expect_raises(RuntimeError, op_fn, a_bad_stride, ai, al, b, bi, bl, out, ids, page)

    raw_a_unaligned = torch.zeros((SWA_PAGE_SIZE * TOKEN_BYTES + 16,), dtype=torch.uint8, device="cuda")
    a_unaligned = raw_a_unaligned[1 : 1 + SWA_PAGE_SIZE * TOKEN_BYTES].view(1, SWA_PAGE_SIZE, 1, TOKEN_BYTES)
    _expect_raises(RuntimeError, op_fn, a_unaligned, ai, al, b, bi, bl, out, ids, page)

    raw_b_unaligned = torch.zeros((2 * TOKEN_BYTES + 16,), dtype=torch.uint8, device="cuda")
    b_unaligned = raw_b_unaligned[8 : 8 + 2 * TOKEN_BYTES].view(1, 2, 1, TOKEN_BYTES)
    _expect_raises(RuntimeError, op_fn, a, ai, al, b_unaligned, bi, bl, out, ids, 2)

    raw_out_buf = torch.zeros((q * k * DIM_HEAD + 8,), dtype=torch.bfloat16, device="cuda")
    out_unaligned = raw_out_buf[1 : 1 + q * k * DIM_HEAD].view(q, k, 1, DIM_HEAD)
    _expect_raises(RuntimeError, op_fn, a, ai, al, b, bi, bl, out_unaligned, ids, page)

    # 16-byte aligned non-zero offsets and 16-byte padded page strides remain accepted
    raw_b2_ok_stride = torch.zeros((2, 2 * TOKEN_BYTES + 16), dtype=torch.uint8, device="cuda")
    b2_ok_stride = torch.as_strided(
        raw_b2_ok_stride, (2, 2, 1, TOKEN_BYTES),
        (2 * TOKEN_BYTES + 16, TOKEN_BYTES, TOKEN_BYTES, 1),
    )
    out_aligned_offset = raw_out_buf[8 : 8 + q * k * DIM_HEAD].view(q, k, 1, DIM_HEAD)
    op_fn(a, ai, al, b2_ok_stride, bi, bl, out_aligned_offset, ids, 2)


if __name__ == "__main__":
    tests = [
        test_torch_compile_schema,
        test_exports_and_config,
        test_torch_compile_inference_cache,
        test_exhaustive_fp8_ue8m0,
        test_group5_same_column_reuse,
        test_group5_swa_only_paths,
        test_shapes_reuse_and_stride,
        test_lengths_exceeding_k_clamped,
        test_out_lengths_variants_and_cudagraph,
        test_contract_errors,
    ]
    lut_ftz, lut_no_ftz = _get_luts()
    print(f"arch={_arch_name()} ftz_subnormal_pairs={int((lut_ftz != lut_no_ftz).sum())}/65536")
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print("ALL_TESTS_PASSED")
