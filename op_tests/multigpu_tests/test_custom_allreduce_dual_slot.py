# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Unit and TP2 multi-GPU tests for dual-slot fused AllReduce + RMSNorm."""

import argparse
import datetime
import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist

from aiter.dist.device_communicators import custom_all_reduce as car


def _expect_error(fn, exc_type, match: str = ""):
    try:
        fn()
    except exc_type as exc:
        if match and match not in str(exc):
            raise AssertionError(f"Expected {match!r} in {exc!r}") from exc
        return
    raise AssertionError(f"Expected {exc_type.__name__}({match!r}) to be raised")


def test_grid_config_and_occupancy_cap():
    cfg, digest = car.load_dual_slot_grid_config()
    assert len(digest) == 64

    expected_5120 = {
        1: 1,
        16: 16,
        64: 64,
        65: 65,
        80: 80,
        96: 96,
        97: 64,
        128: 64,
        129: 80,
        160: 80,
        161: 64,
        193: 72,
        216: 72,
        217: 64,
        256: 64,
        257: 96,
        272: 96,
        273: 64,
        512: 64,
        4096: 64,
    }
    for rows, want in expected_5120.items():
        got = car.select_dual_slot_grid(cfg, "gfx936", 5120, rows, epoch_width=128, occupancy_cap=240)
        assert got == want, f"rows={rows}: expected {want}, got {got}"

    # Occupancy and epoch_width act as hard ceilings over the tuned table.
    assert car.select_dual_slot_grid(cfg, "gfx936", 5120, 80, epoch_width=128, occupancy_cap=72) == 72
    assert car.select_dual_slot_grid(cfg, "gfx936", 5120, 80, epoch_width=64, occupancy_cap=240) == 64
    assert car.select_dual_slot_grid(cfg, "gfx938", 4096, 128, epoch_width=128, occupancy_cap=160) == 64

    # Custom external JSON config override.
    custom_cfg = {
        "default_grid": 32,
        "architectures": {
            "gfx938": {
                "default_grid": 48,
                "widths": {
                    "4096": {"default_grid": 48, "windows": [[10, 20, 16]]}
                },
            }
        },
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "custom_grid.json"
        path.write_text(json.dumps(custom_cfg), encoding="utf-8")
        loaded, custom_digest = car.load_dual_slot_grid_config(path)
        assert custom_digest != digest
        assert car.select_dual_slot_grid(loaded, "gfx938", 4096, 18, 128, 200) == 16
        assert car.select_dual_slot_grid(loaded, "gfx938", 4096, 15, 128, 200) == 15
        assert car.select_dual_slot_grid(loaded, "gfx938", 4096, 64, 128, 200) == 48
        assert car.select_dual_slot_grid(loaded, "gfx936", 5120, 64, 128, 200) == 32

        bad_path = Path(tmp) / "bad.json"
        bad_path.write_text(json.dumps({"default_grid": 256}), encoding="utf-8")
        _expect_error(lambda: car.load_dual_slot_grid_config(bad_path), ValueError)


def test_staging_budget_accounting():
    default_pool = 128 * 1024 * 1024
    slot_bytes = car.dual_slot_slot_bytes(default_pool)
    assert slot_bytes == 64 * 1024 * 1024
    assert 2 * slot_bytes <= default_pool

    # Strict < 64 MiB BF16 row admission ceilings for representative widths.
    for width, max_rows in ((4096, 8191), (5120, 6553), (7168, 4681), (8192, 4095)):
        assert max_rows * width * 2 < slot_bytes
        assert (max_rows + 1) * width * 2 >= slot_bytes

    assert car.dual_slot_slot_bytes(16) == 0
    assert car.dual_slot_slot_bytes(64 * 1024 * 1024) == 32 * 1024 * 1024


def test_pointer_aliasing_rules():
    inp = torch.empty((4, 64), dtype=torch.bfloat16)
    res_inp = torch.empty((4, 64), dtype=torch.bfloat16)
    res_out = torch.empty((4, 64), dtype=torch.bfloat16)
    out = torch.empty((4, 64), dtype=torch.bfloat16)
    w = torch.empty((64,), dtype=torch.bfloat16)
    scale = torch.empty((4, 1), dtype=torch.float32)

    # Disjoint buffers and exact in-place residual are allowed.
    car._validate_fused_aliasing(inp, res_inp, res_out, out, w, scale_out=scale)
    car._validate_fused_aliasing(inp, res_inp, res_inp, out, w, scale_out=scale)

    # Disallowed overlaps are rejected.
    _expect_error(lambda: car._validate_fused_aliasing(inp, res_inp, res_out, inp, w), ValueError, "overlap input")
    _expect_error(lambda: car._validate_fused_aliasing(inp, res_inp, res_out, res_out, w), ValueError, "must not overlap")
    _expect_error(lambda: car._validate_fused_aliasing(inp, res_inp, res_out, res_inp, w), ValueError, "overlap residual")
    _expect_error(lambda: car._validate_fused_aliasing(inp, res_inp, inp, out, w), ValueError, "overlap input")

    # Partial overlap between residual input and residual output is rejected.
    backing = torch.empty((8, 64), dtype=torch.bfloat16)
    _expect_error(
        lambda: car._validate_fused_aliasing(inp, backing[:4], backing[2:6], out, w),
        ValueError,
        "identical bounds",
    )


def test_precapture_invariants_and_failure_flag():
    cfg, digest = car.load_dual_slot_grid_config()

    def make_stub():
        ca = object.__new__(car.CustomAllreduce)
        ca.disabled = False
        ca._ptr = 1
        ca.group = None
        ca.world_size = 2
        ca.dual_slot_enabled = True
        ca.dual_slot_epoch_width = 128
        ca.dual_slot_arch = "gfx936"
        ca.dual_slot_cu_count = 80
        ca.dual_slot_slot_bytes = 64 * 1024 * 1024
        ca._dual_slot_grid_config = cfg
        ca._dual_slot_grid_digest = digest
        ca._dual_slot_call_seq = 5
        ca._dual_slot_capture_allowed = True
        ca._dual_slot_last_refusal_reason = ""
        ca._dual_slot_captured_specs = []
        ca._dual_slot_grid_limit_cache = {(torch.bfloat16, False, True, 640): 240}
        ca._dual_slot_failed = False
        return ca

    def check_with_peer(ca, peer_state, local_flag=0):
        def fake_all_gather(out_list, local_obj, group=None):
            out_list[0] = local_obj
            out_list[1] = peer_state

        with patch.object(dist, "all_gather_object", side_effect=fake_all_gather), \
             patch.object(car.ops, "dual_slot_check_failure", return_value=local_flag), \
             patch.object(torch.cuda, "is_available", return_value=False):
            return ca._check_dual_slot_capture_invariants()

    # Happy path passes all pre-capture invariants.
    ca = make_stub()
    matching_peer = (True, 128, digest, 5, "gfx936", 80, False)
    assert check_with_peer(ca, matching_peer) is True
    assert ca._dual_slot_last_refusal_reason == ""

    # 1. Epoch width mismatch across ranks.
    ca = make_stub()
    assert check_with_peer(ca, (True, 64, digest, 5, "gfx936", 80, False)) is False
    assert ca._dual_slot_last_refusal_reason == "epoch_width_mismatch"

    # 2. Call order sequence mismatch across ranks.
    ca = make_stub()
    assert check_with_peer(ca, (True, 128, digest, 6, "gfx936", 80, False)) is False
    assert ca._dual_slot_last_refusal_reason == "call_sequence_mismatch"

    # 3. Grid bound / config digest mismatch across ranks.
    ca = make_stub()
    assert check_with_peer(ca, (True, 128, "0" * 64, 5, "gfx936", 80, False)) is False
    assert ca._dual_slot_last_refusal_reason == "grid_bound_mismatch"

    # 4. Replay shape mismatch against captured spec.
    ca = make_stub()
    ca._dual_slot_captured_specs = [((64, 5120), torch.bfloat16, None, True, 64)]
    ca.validate_dual_slot_replay(torch.empty((64, 5120), dtype=torch.bfloat16), gemma_norm=True)
    _expect_error(
        lambda: ca.validate_dual_slot_replay(
            torch.empty((65, 5120), dtype=torch.bfloat16), gemma_norm=True
        ),
        ValueError,
        "replay spec mismatch",
    )
    assert ca._dual_slot_last_refusal_reason == "replay_shape_mismatch"

    # 5. Grid width exceeding captured width.
    ca = make_stub()
    ca._dual_slot_captured_specs = [((80, 5120), torch.bfloat16, None, True, 64)]
    _expect_error(
        lambda: ca.validate_dual_slot_replay(
            torch.empty((80, 5120), dtype=torch.bfloat16), gemma_norm=True
        ),
        ValueError,
        "exceeds captured width",
    )
    assert ca._dual_slot_last_refusal_reason == "grid_width_exceeded"

    # 6. Host-readable failure flag latches permanently and blocks reuse without fallback.
    ca = make_stub()
    with patch.object(car.ops, "dual_slot_check_failure", return_value=1), \
         patch.object(torch.cuda, "is_available", return_value=False):
        _expect_error(ca.check_dual_slot_status, RuntimeError, "timed out")
        assert ca._dual_slot_failed is True
    # Subsequent status checks continue raising even if mocked flag is 0.
    with patch.object(car.ops, "dual_slot_check_failure", return_value=0) as check_mock, \
         patch.object(torch.cuda, "is_available", return_value=False):
        _expect_error(ca.check_dual_slot_status, RuntimeError, "previously timed out")
        assert check_mock.call_count == 0

    x = torch.empty((4, 5120), dtype=torch.bfloat16)
    r = torch.empty_like(x)
    w = torch.empty((5120,), dtype=torch.bfloat16)
    ca._dual_slot_captured_specs = [((4, 5120), torch.bfloat16, None, True, 4)]
    _expect_error(
        lambda: ca._select_dual_slot_grid_for_call(
            x, 5120, 5120, registered=False, post_per_token_quant=False,
            quant_dtype=torch.int8, gemma_norm=True,
        ),
        RuntimeError,
        "previously timed out",
    )
    _expect_error(lambda: ca.fused_ar_rms(x, r, w=w, eps=1e-6), RuntimeError, "previously timed out")
    _expect_error(
        lambda: ca.custom_fused_ar_rms(x, r, w, 1e-6), RuntimeError, "previously timed out"
    )
    _expect_error(
        lambda: ca.custom_fused_ar_rms_quant(x, r, w, 1e-6, quant_dtype=torch.int8),
        RuntimeError,
        "previously timed out",
    )
    _expect_error(lambda: ca.all_reduce(x), RuntimeError, "previously timed out")
    _expect_error(lambda: ca.custom_all_reduce(x), RuntimeError, "previously timed out")
    _expect_error(
        lambda: ca.validate_dual_slot_replay(x, gemma_norm=True),
        RuntimeError,
        "previously timed out",
    )

    # 7. Peer-only or local-only timeout propagates collectively before capture.
    ca_peer_fail = make_stub()
    _expect_error(
        lambda: check_with_peer(ca_peer_fail, (True, 128, digest, 5, "gfx936", 80, True), local_flag=0),
        RuntimeError,
        "timed out on one or more ranks",
    )
    assert ca_peer_fail._dual_slot_failed is True

    ca_local_fail = make_stub()
    gathered = []
    def record_all_gather(out_list, local_obj, group=None):
        gathered.append(local_obj)
        out_list[0] = local_obj
        out_list[1] = matching_peer
    with patch.object(dist, "all_gather_object", side_effect=record_all_gather), \
         patch.object(car.ops, "dual_slot_check_failure", return_value=1), \
         patch.object(torch.cuda, "is_available", return_value=False):
        _expect_error(
            ca_local_fail._check_dual_slot_capture_invariants,
            RuntimeError,
            "timed out on one or more ranks",
        )
    assert len(gathered) == 1 and gathered[0][6] is True
    assert ca_local_fail._dual_slot_failed is True

    # 8. Normal grid selection does not issue a synchronous D2H failure check.
    ca_ok = make_stub()
    with patch.object(car.ops, "dual_slot_check_failure") as check_mock, \
         patch.object(torch.cuda, "is_available", return_value=False):
        grid = ca_ok._select_dual_slot_grid_for_call(
            x, 5120, 5120, registered=False, post_per_token_quant=False,
            quant_dtype=torch.int8, gemma_norm=True,
        )
        assert grid == 4
        assert check_mock.call_count == 0

    # 9. Failed communicator still cleans up on close().
    ca_close = make_stub()
    ca_close.device = torch.device("cpu")
    ca_close._dual_slot_failed = True
    ca_close._pool = None
    with patch.object(torch.cuda, "synchronize", side_effect=RuntimeError("device fault")), \
         patch.object(car.ops, "dual_slot_check_failure", return_value=1), \
         patch.object(car.ops, "dispose") as dispose_mock:
        ca_close.close()
        assert dispose_mock.call_count == 1
        assert ca_close._ptr == 0 and ca_close.disabled is True


    # 10. Timeout policy env parsing validation.
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("AITER_AR_DUAL_SLOT_TIMEOUT_POLICY", None)
        assert car._requested_dual_slot_timeout_policy() == "trap"
    with patch.dict(os.environ, {"AITER_AR_DUAL_SLOT_TIMEOUT_POLICY": "flag"}):
        assert car._requested_dual_slot_timeout_policy() == "flag"
    with patch.dict(os.environ, {"AITER_AR_DUAL_SLOT_TIMEOUT_POLICY": "invalid"}):
        _expect_error(
            car._requested_dual_slot_timeout_policy,
            ValueError,
            "AITER_AR_DUAL_SLOT_TIMEOUT_POLICY",
        )


def run_unit_suite():
    test_grid_config_and_occupancy_cap()
    test_staging_budget_accounting()
    test_pointer_aliasing_rules()
    test_precapture_invariants_and_failure_flag()
    print("PASS dual-slot unit suite", flush=True)


def _rmsnorm_ref(summed: torch.Tensor, res: torch.Tensor, w: torch.Tensor, eps: float, gemma: bool):
    z = summed.to(res.dtype).float() + res.float()
    norm = z * torch.rsqrt(z.square().mean(dim=-1, keepdim=True) + eps)
    norm = norm * (w.float() + (1.0 if gemma else 0.0))
    return norm, z.to(res.dtype)


def run_gpu_suite():
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if world != 2:
        raise RuntimeError("dual-slot GPU suite requires WORLD_SIZE=2")
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=240))
    try:
        # Shared struct ABI invariance check.
        assert car.ops.meta_size() == 25984, f"unexpected Signal size {car.ops.meta_size()}"
        assert car.ops.dual_slot_scratch_size(2) > 0
        assert car.ops.dual_slot_scratch_size(4) == 0
        assert car.ops.dual_slot_scratch_size(8) == 0

        # Verify AITER_AR_DUAL_SLOT=off disables dual-slot cleanly.
        prev_env = os.environ.get("AITER_AR_DUAL_SLOT")
        os.environ["AITER_AR_DUAL_SLOT"] = "off"
        ca_off = car.CustomAllreduce(dist.group.WORLD, device)
        try:
            assert not ca_off.disabled and not ca_off.dual_slot_enabled
            x0 = torch.randn((4, 5120), dtype=torch.bfloat16, device=device)
            r0 = torch.randn_like(x0)
            w0 = torch.randn((5120,), dtype=torch.bfloat16, device=device)
            assert ca_off.should_custom_ar(x0)
            ca_off.fused_ar_rms(x0, r0, w=w0, eps=1e-6, gemma_norm=True)
            assert ca_off.last_fused_path == "standard"
        finally:
            ca_off.close()
            if prev_env is None:
                os.environ.pop("AITER_AR_DUAL_SLOT", None)
            else:
                os.environ["AITER_AR_DUAL_SLOT"] = prev_env

        # Default 128 MiB pool with dual-slot active.
        os.environ["AITER_AR_DUAL_SLOT"] = "auto"
        ca = car.CustomAllreduce(dist.group.WORLD, device)
        try:
            assert not ca.disabled and ca.dual_slot_enabled
            assert ca.dual_slot_slot_bytes == 64 * 1024 * 1024
            assert car.ops.dual_slot_check_failure(ca._ptr) == 0

            # 5056 and 5120 both launch 640 threads, but only 5120 is specialized.
            widths = (4096, 5056, 5120, 7168, 8192)
            rows_list = (1, 3, 64, 65, 96, 97, 128, 129, 160, 161, 256, 257, 272, 512)
            for dtype in (torch.bfloat16, torch.float16):
                for width in widths:
                    w = ((torch.arange(width, device=device) % 11).float() * 0.05 + 0.25).to(dtype)
                    for rows in rows_list:
                        if width != 5120 and rows not in (1, 64, 65, 129, 257, 512):
                            continue
                        base = (
                            (torch.arange(rows * width, device=device).reshape(rows, width) % 19 - 9).float()
                            / 16.0
                        )
                        inp = (base + rank * 0.125).to(dtype)
                        res = ((base * 0.5) + 0.0625).to(dtype)
                        assert ca.should_custom_ar(inp), f"admission failed at {(rows, width, dtype)}"
                        summed = sum((base + r * 0.125).to(dtype).float() for r in range(2))
                        for gemma in (False, True):
                            ref_norm, ref_res = _rmsnorm_ref(summed, res, w, 1e-6, gemma)
                            # Unquantized eager
                            out, res_out = ca.fused_ar_rms(
                                inp, res, w=w, eps=1e-6, gemma_norm=gemma
                            )
                            assert ca.last_fused_path == "dual_slot"
                            tol = dict(rtol=2e-2, atol=2e-2) if dtype == torch.bfloat16 else dict(rtol=5e-3, atol=5e-3)
                            torch.testing.assert_close(res_out, ref_res, **tol)
                            torch.testing.assert_close(out, ref_norm.to(dtype), **tol)

                            # INT8 eager
                            q, res_q, scale = ca.fused_ar_rms(
                                inp, res, w=w, eps=1e-6, post_per_token_quant=True,
                                gemma_norm=gemma, quant_dtype=torch.int8,
                            )
                            assert ca.last_fused_path == "dual_slot"
                            assert q.dtype == torch.int8 and tuple(scale.shape) == (rows, 1)
                            torch.testing.assert_close(res_q, ref_res, **tol)
                            deq = q.float() * scale
                            max_step = ((deq - ref_norm).abs() / scale.clamp_min(1e-12)).max().item()
                            assert max_step <= 2.5, f"INT8 step diff {max_step} at {(rows, width, dtype, gemma)}"

            # NaN weights do not necessarily make amax nonfinite. Keep a finite
            # row maximum, with clean elements in both the same and another pack.
            x_special = torch.zeros((2, 5120), dtype=torch.bfloat16, device=device)
            r_special = torch.ones_like(x_special)
            r_special[1].zero_()
            w_special = torch.full_like(x_special[0], -1)
            w_special[0] = float('nan')
            w_special[1] = -2
            w_special[8] = 0
            q, residual_out, scales, mirror = ca.fused_ar_rms(
                x_special, r_special, w=w_special, eps=1e-6, gemma_norm=True,
                post_per_token_quant=True, quant_dtype=torch.int8, emit_bf16=True,
            )
            assert ca.last_fused_path == "dual_slot"
            expected = torch.zeros_like(q)
            expected[0, 1] = -127
            expected[0, 8] = 127
            assert torch.equal(q, expected)
            assert torch.equal(residual_out, r_special)
            assert torch.isnan(mirror[:, 0]).all().item()
            assert 0 < scales[0, 0].item() < 1 and scales[1, 0].item() == 1

            # Repeated HIP graph replay with changing inputs and same-address reuse.
            for quant in (False, True):
                rows, width = 80, 5120
                inp = torch.empty((rows, width), dtype=torch.bfloat16, device=device)
                res = torch.empty_like(inp)
                w = ((torch.arange(width, device=device) % 7).float() * 0.1).to(torch.bfloat16)
                base = ((torch.arange(rows * width, device=device).reshape(rows, width) % 13 - 6).float() / 8.0)

                def _launch():
                    if quant:
                        return ca.custom_fused_ar_rms_quant(
                            inp, res, w, 1e-6, gemma_norm=True, quant_dtype=torch.int8
                        )
                    return ca.custom_fused_ar_rms(inp, res, w, 1e-6, gemma_norm=True)

                with ca.capture():
                    _launch()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        captured = _launch()
                assert ca.last_fused_path == "dual_slot"

                first_snapshot = None
                for it in range(6):
                    delta = 0.0 if it in (0, 1) else (it * 0.125)
                    inp.copy_((base + rank * 0.25 + delta).to(torch.bfloat16))
                    res.copy_((base * 0.25 + 0.125).to(torch.bfloat16))
                    ca.validate_dual_slot_replay(
                        inp, gemma_norm=True, quant_dtype=torch.int8 if quant else None
                    )
                    graph.replay()
                    torch.cuda.synchronize(device)
                    summed = sum((base + r * 0.25 + delta).to(torch.bfloat16).float() for r in range(2))
                    ref_norm, ref_res = _rmsnorm_ref(summed, res, w, 1e-6, True)
                    if quant:
                        q, r_out, s_out = captured
                        torch.testing.assert_close(r_out, ref_res, rtol=2e-2, atol=2e-2)
                        cur = (q.clone(), s_out.clone(), r_out.clone())
                        if it == 0:
                            first_snapshot = cur
                        elif it == 1:
                            for a_t, b_t in zip(cur, first_snapshot):
                                assert torch.equal(a_t, b_t), "same-address reuse mismatch"
                    else:
                        y_out, r_out = captured
                        torch.testing.assert_close(r_out, ref_res, rtol=2e-2, atol=2e-2)
                        torch.testing.assert_close(y_out, ref_norm.to(torch.bfloat16), rtol=2e-2, atol=2e-2)
                        cur = (y_out.clone(), r_out.clone())
                        if it == 0:
                            first_snapshot = cur
                        elif it == 1:
                            for a_t, b_t in zip(cur, first_snapshot):
                                assert torch.equal(a_t, b_t), "same-address reuse mismatch"
                del graph, captured

            # Collective pre-capture invariant violation (call sequence mismatch) falls back safely.
            if rank == 0:
                ca._dual_slot_call_seq += 1
            x_fb = torch.randn((4, 5120), dtype=torch.bfloat16, device=device)
            r_fb = torch.randn_like(x_fb)
            w_fb = torch.randn((5120,), dtype=torch.bfloat16, device=device)
            with ca.capture():
                assert ca._dual_slot_capture_allowed is False
                assert ca._dual_slot_last_refusal_reason == "call_sequence_mismatch"
                graph_fb = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph_fb):
                    ca.custom_fused_ar_rms(x_fb, r_fb, w_fb, 1e-6, gemma_norm=True)
            assert ca.last_fused_path == "standard"
            del graph_fb
            ca.check_dual_slot_status()
        finally:
            ca.close()

        # Non-fatal timeout policy ("flag"): bounded timeout sets fail_flag, blocks reuse
        # locally, and propagates failure collectively across ranks before capture.
        prev_policy = os.environ.get("AITER_AR_DUAL_SLOT_TIMEOUT_POLICY")
        os.environ["AITER_AR_DUAL_SLOT_TIMEOUT_POLICY"] = "flag"
        ca_to = car.CustomAllreduce(dist.group.WORLD, device, max_size=8 * 1024 * 1024)
        try:
            assert ca_to.dual_slot_enabled and ca_to.dual_slot_timeout_policy == "flag"
            if rank == 0:
                car.ops.dual_slot_set_poll_limit(ca_to._ptr, 1024)
                xt = torch.ones((2, 512), dtype=torch.bfloat16, device=device)
                rt = torch.zeros_like(xt)
                wt = torch.ones((512,), dtype=torch.bfloat16, device=device)
                ca_to.fused_ar_rms(xt, rt, w=wt, eps=1e-6, gemma_norm=True)
                torch.cuda.synchronize(device)
                _expect_error(ca_to.check_dual_slot_status, RuntimeError, "timed out")
                _expect_error(
                    lambda: ca_to.fused_ar_rms(xt, rt, w=wt, eps=1e-6, gemma_norm=True),
                    RuntimeError,
                    "previously timed out",
                )
                _expect_error(
                    lambda: ca_to.all_reduce(xt),
                    RuntimeError,
                    "previously timed out",
                )
            dist.barrier()
            # Both ranks enter capture(): failure on rank 0 must raise uniformly on both ranks.
            def _enter_capture():
                with ca_to.capture():
                    pass
            _expect_error(_enter_capture, RuntimeError, "timed out on one or more ranks")
            assert ca_to._dual_slot_failed is True
            dist.barrier()
        finally:
            ca_to.close()
            if prev_policy is None:
                os.environ.pop("AITER_AR_DUAL_SLOT_TIMEOUT_POLICY", None)
            else:
                os.environ["AITER_AR_DUAL_SLOT_TIMEOUT_POLICY"] = prev_policy

        if rank == 0:
            print("PASS dual-slot GPU suite", flush=True)
    finally:
        dist.destroy_process_group()


def run_trap_probe(mode: str):
    """Isolated probe verifying default trap timeout policy aborts instead of returning silently."""
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if world != 2:
        raise RuntimeError("dual-slot trap probe requires WORLD_SIZE=2")
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=60))
    os.environ["AITER_AR_DUAL_SLOT"] = "auto"
    os.environ["AITER_AR_DUAL_SLOT_TIMEOUT_POLICY"] = "trap"
    ca = car.CustomAllreduce(dist.group.WORLD, device, max_size=8 * 1024 * 1024)
    try:
        assert ca.dual_slot_enabled and ca.dual_slot_timeout_policy == "trap"
        car.ops.dual_slot_set_poll_limit(ca._ptr, 1024)
        xt = torch.ones((4, 5120), dtype=torch.bfloat16, device=device)
        rt = torch.zeros_like(xt)
        wt = torch.ones((5120,), dtype=torch.bfloat16, device=device)
        if mode == "trap-eager":
            dist.barrier()
            if rank == 0:
                ca.fused_ar_rms(xt, rt, w=wt, eps=1e-6, gemma_norm=True)
                torch.cuda.synchronize(device)
                raise AssertionError("trap-eager returned normally without surfacing a device fault")
        elif mode == "trap-graph":
            with ca.capture():
                ca.custom_fused_ar_rms(xt, rt, wt, 1e-6, gemma_norm=True)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out, res_out = ca.custom_fused_ar_rms(xt, rt, wt, 1e-6, gemma_norm=True)
                    marker = res_out.sum()
            # One normal replay first to confirm captured graph works cleanly.
            graph.replay()
            torch.cuda.synchronize(device)
            dist.barrier()
            # Only rank 0 replays -> must trap instead of letting marker complete cleanly.
            if rank == 0:
                graph.replay()
                _ = float(marker.item())
                torch.cuda.synchronize(device)
                raise AssertionError("trap-graph returned normally without surfacing a device fault")
        dist.barrier()
    finally:
        ca.close()
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        choices=("unit", "gpu", "trap-eager", "trap-graph"),
        default="unit",
    )
    args = parser.parse_args()
    if args.suite == "unit":
        run_unit_suite()
    elif args.suite == "gpu":
        run_gpu_suite()
    else:
        run_trap_probe(args.suite)


if __name__ == "__main__":
    main()
