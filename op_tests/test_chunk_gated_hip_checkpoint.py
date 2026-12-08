# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Accuracy and contract tests for FP32 internal checkpoints in HIP
``chunk_gated_delta_rule_fwd_vllm_hip_blockdim64``.

Run from the repository root:

    PYTHONPATH=. pytest -q op_tests/test_chunk_gated_hip_checkpoint.py
"""

from __future__ import annotations

import inspect

import pytest
import torch

import aiter
from aiter.ops.fla import (
    _ensure_varlen_meta,
    chunk_gated_delta_rule_fwd,
    chunk_gated_delta_rule_fwd_vllm_hip_blockdim64,
)
from aiter.ops.triton.fla.vllm.chunk_delta_h import (
    chunk_gated_delta_rule_fwd_h as triton_chunk_gated_delta_rule_fwd_h,
)


def _require_hip() -> None:
    if not torch.cuda.is_available():
        pytest.skip("ROCm/HIP CUDA-compatible device required")


@pytest.fixture(autouse=True)
def _clear_force_bv_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AITER_FLA_FORCE_BV", raising=False)


def _auto_baseline_uses_same_bv(p: int) -> bool:
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if not getattr(props, "gcnArchName", "").startswith("gfx938"):
        return True
    cp_bv = 16 if p < 12 else 32
    if props.multi_processor_count == 72:
        if p <= 9:
            base_bv = 16
        elif p <= 18:
            base_bv = 32
        elif p <= 36:
            base_bv = 64
        else:
            base_bv = 128
    else:
        base_bv = 64 if 2 * p >= 128 else cp_bv
    return base_bv == cp_bv


def _exact(actual: torch.Tensor, expected: torch.Tensor) -> None:
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _make_inputs(
    lengths: tuple[int, ...] = (193, 129, 71),
    heads: int = 3,
    key_heads: int = 1,
    dtype: torch.dtype = torch.bfloat16,
    index_dtype: torch.dtype = torch.int32,
    seed: int = 20261119,
) -> dict[str, object]:
    torch.manual_seed(seed)
    device = torch.device("cuda")
    total = sum(lengths)
    k = torch.randn(1, total, key_heads, 128, device=device, dtype=dtype) * 0.03
    w = torch.randn(1, total, heads, 128, device=device, dtype=dtype) * 0.03
    u = torch.randn_like(w) * 0.03
    g = torch.empty(1, total, heads, device=device, dtype=torch.float32)
    start = 0
    for length in lengths:
        for chunk in range(0, length, 64):
            count = min(64, length - chunk)
            g[:, start + chunk : start + chunk + count] = (
                -torch.rand(1, count, heads, device=device) * 0.01
            ).cumsum(1)
        start += length
    starts = torch.tensor(
        [0, *torch.tensor(lengths).cumsum(0).tolist()],
        device=device,
        dtype=index_dtype,
    )
    initial_state = (
        torch.randn(len(lengths), heads, 128, 128, device=device, dtype=torch.float32)
        * 0.01
    )
    return dict(
        k=k,
        w=w,
        u=u,
        g=g,
        cu_seqlens=starts,
        initial_state=initial_state,
    )


def _run_prefix_final(
    arguments: dict[str, object], row: int, start: int, offset: int
) -> torch.Tensor:
    prefix_args = dict(
        arguments,
        cu_seqlens=None,
        chunk_indices=None,
        chunk_offsets=None,
        output_final_state=True,
        initial_state=(
            arguments["initial_state"][row : row + 1].contiguous()
            if arguments.get("initial_state") is not None
            else None
        ),
    )
    for name in ("k", "w", "u", "g", "gk"):
        if prefix_args.get(name) is not None:
            prefix_args[name] = prefix_args[name][:, start : start + offset].contiguous()
    return chunk_gated_delta_rule_fwd_vllm_hip_blockdim64(**prefix_args)[2]


def _torch_reference_single_seq(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    use_exp2: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent FP32 PyTorch recurrence reference for a single sequence."""
    assert k.ndim == 4 and k.shape[0] == 1
    heads, width = u.shape[-2:]
    group = torch.arange(heads, device=k.device) // (heads // k.shape[-2])
    state = (
        torch.zeros(heads, width, k.shape[-1], device=k.device, dtype=torch.float32)
        if initial_state is None
        else initial_state[0].float().clone()
    )
    exp_fn = torch.exp2 if use_exp2 else torch.exp
    hidden, values = [], []
    for start in range(0, k.shape[1], 64):
        end = min(start + 64, k.shape[1])
        hidden.append(state.to(k.dtype))
        key = k[0, start:end][:, group].permute(1, 0, 2).float()
        weights = w[0, start:end].permute(1, 0, 2).float()
        value = u[0, start:end].permute(1, 0, 2).float()
        residual = value - torch.bmm(weights, state.to(k.dtype).float().transpose(1, 2))
        values.append(residual.to(u.dtype).permute(1, 0, 2))

        if g is not None:
            gate = g[0, start:end].T
            row_scale = exp_fn(gate[:, -1, None] - gate)[:, :, None]
            state = state * exp_fn(gate[:, -1])[:, None, None]
            scaled_res = (residual * row_scale).to(u.dtype).float()
        else:
            scaled_res = residual.to(u.dtype).float()

        if gk is not None:
            gate_k = gk[0, start:end].permute(1, 0, 2)
            key = (key * exp_fn(gate_k[:, -1:, :] - gate_k)).to(k.dtype).float()
            state = state * exp_fn(gate_k[:, -1, :])[:, None, :]

        state = state + torch.bmm(scaled_res.transpose(1, 2), key)
    return torch.stack(hidden)[None], torch.cat(values, dim=0)[None], state[None]


def test_public_signature_and_alias() -> None:
    expected_params = (
        "k",
        "w",
        "u",
        "g",
        "gk",
        "initial_state",
        "initial_state_indices",
        "output_final_state",
        "chunk_size",
        "save_new_value",
        "cu_seqlens",
        "chunk_indices",
        "chunk_offsets",
        "use_exp2",
        "transpose_state_layout",
        "kernel_cfg",
        "checkpoint_state",
        "checkpoint_offsets",
        "checkpoint_state_indices",
        "null_state_index",
    )
    expected_defaults = {
        "g": None,
        "gk": None,
        "initial_state": None,
        "initial_state_indices": None,
        "output_final_state": True,
        "chunk_size": 64,
        "save_new_value": True,
        "cu_seqlens": None,
        "chunk_indices": None,
        "chunk_offsets": None,
        "use_exp2": False,
        "transpose_state_layout": True,
        "kernel_cfg": None,
        "checkpoint_state": None,
        "checkpoint_offsets": None,
        "checkpoint_state_indices": None,
        "null_state_index": -1,
    }
    for fn in (
        aiter.chunk_gated_delta_rule_fwd_vllm_hip_blockdim64,
        aiter.chunk_gated_delta_rule_fwd,
    ):
        sig = inspect.signature(fn)
        assert tuple(sig.parameters.keys()) == expected_params
        for name, default in expected_defaults.items():
            assert sig.parameters[name].default == default


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("bv", ["16", "32"])
def test_exact_full_output_checkpoint_and_resume(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, bv: str
) -> None:
    _require_hip()
    monkeypatch.setenv("AITER_FLA_FORCE_BV", bv)

    arguments = _make_inputs(dtype=dtype)
    state = torch.full_like(arguments["initial_state"], 7.0)
    offsets = torch.tensor([128, 64, 0], device="cuda", dtype=torch.int32)

    actual = chunk_gated_delta_rule_fwd_vllm_hip_blockdim64(
        **arguments,
        checkpoint_state=state,
        checkpoint_offsets=offsets,
    )
    expected = chunk_gated_delta_rule_fwd_vllm_hip_blockdim64(**arguments)

    for x, y in zip(actual, expected):
        _exact(x, y)

    for row, start, offset in [(0, 0, 128), (1, 193, 64)]:
        _exact(state[row], _run_prefix_final(arguments, row, start, offset)[0])
        tail = dict(arguments, cu_seqlens=None, initial_state=state[row : row + 1])
        length = (193, 129, 71)[row]
        for name in ("k", "w", "u", "g"):
            tail[name] = tail[name][:, start + offset : start + length].contiguous()
        continued = chunk_gated_delta_rule_fwd_vllm_hip_blockdim64(**tail)
        # Continuing from the exported FP32 checkpoint must match the baseline
        # continuation bit-for-bit and closely match the full-sequence final state.
        if dtype == torch.bfloat16:
            _exact(continued[2][0], expected[2][row])
        else:
            torch.testing.assert_close(
                continued[2][0], expected[2][row], rtol=1e-4, atol=1e-5
            )

    assert (state[2] == 7.0).all()


@pytest.mark.parametrize("offset", [-64, 0, 63, 193, 256, 2**32 + 128])
def test_invalid_offset_is_not_exported(offset: int) -> None:
    _require_hip()
    arguments = _make_inputs(lengths=(193,))
    state = torch.full_like(arguments["initial_state"], 9.0)
    chunk_gated_delta_rule_fwd_vllm_hip_blockdim64(
        **arguments,
        checkpoint_state=state,
        checkpoint_offsets=torch.tensor([offset], device="cuda", dtype=torch.int64),
    )
    assert (state == 9.0).all()


@pytest.mark.parametrize("row_pad", [0, 37])
@pytest.mark.parametrize("null_index", [-1, 0])
@pytest.mark.parametrize("bv", ["16", "32"])
def test_direct_strided_cache_indices_and_nulls(
    monkeypatch: pytest.MonkeyPatch, row_pad: int, null_index: int, bv: str
) -> None:
    """Cover aligned and odd-padded row strides."""
    _require_hip()
    monkeypatch.setenv("AITER_FLA_FORCE_BV", bv)

    arguments = _make_inputs()
    row_size = arguments["initial_state"][0].numel()
    stride = row_size + row_pad
    storage = torch.full((6 * stride,), 11.0, device="cuda", dtype=torch.float32)
    state = storage.as_strided((6, 3, 128, 128), (stride, 128 * 128, 128, 1))

    chunk_gated_delta_rule_fwd_vllm_hip_blockdim64(
        **arguments,
        checkpoint_state=state,
        null_state_index=null_index,
        checkpoint_offsets=torch.tensor([128, 64, 64], device="cuda", dtype=torch.int64),
        checkpoint_state_indices=torch.tensor(
            [4, null_index, 9], device="cuda", dtype=torch.int64
        ),
    )
    _exact(state[4], _run_prefix_final(arguments, 0, 0, 128)[0])
    assert (state[[0, 1, 2, 3, 5]] == 11.0).all()
    if row_pad > 0:
        assert (storage[row_size:stride] == 11.0).all()


@pytest.mark.parametrize(
    "kind", ["no_g", "gk", "exp2", "no_initial", "no_final", "no_values"]
)
@pytest.mark.parametrize("bv", ["16", "32"])
def test_optional_specializations_match_baseline_and_oracles(
    monkeypatch: pytest.MonkeyPatch, kind: str, bv: str
) -> None:
    _require_hip()
    monkeypatch.setenv("AITER_FLA_FORCE_BV", bv)

    arguments = _make_inputs(lengths=(193,))
    if kind == "no_g":
        arguments["g"] = None
    elif kind == "gk":
        arguments["gk"] = (
            -torch.rand_like(arguments["w"], dtype=torch.float32) * 0.02
        )
    elif kind == "exp2":
        arguments["use_exp2"] = True
    elif kind == "no_initial":
        arguments["initial_state"] = None
    elif kind == "no_final":
        arguments["output_final_state"] = False
    elif kind == "no_values":
        arguments["save_new_value"] = False

    state = torch.empty(1, 3, 128, 128, device="cuda", dtype=torch.float32)
    actual = chunk_gated_delta_rule_fwd_vllm_hip_blockdim64(
        **arguments,
        checkpoint_state=state,
        checkpoint_offsets=torch.tensor([128], device="cuda", dtype=torch.int32),
    )
    baseline = chunk_gated_delta_rule_fwd_vllm_hip_blockdim64(**arguments)

    for x, y in zip(actual, baseline):
        if x is None:
            assert y is None
        else:
            _exact(x, y)

    _exact(state[0], _run_prefix_final(arguments, 0, 0, 128)[0])

    # Independently validate numerical accuracy against pure PyTorch recurrence.
    ref_full = _torch_reference_single_seq(
        k=arguments["k"],
        w=arguments["w"],
        u=arguments["u"],
        g=arguments.get("g"),
        gk=arguments.get("gk"),
        initial_state=arguments.get("initial_state"),
        use_exp2=bool(arguments.get("use_exp2", False)),
    )
    torch.testing.assert_close(actual[0], ref_full[0], atol=2e-3, rtol=2e-2)
    if actual[1] is not None:
        torch.testing.assert_close(actual[1], ref_full[1], atol=2e-3, rtol=2e-2)
    if actual[2] is not None:
        torch.testing.assert_close(actual[2], ref_full[2], atol=2e-3, rtol=2e-2)

    ref_prefix = _torch_reference_single_seq(
        k=arguments["k"][:, :128],
        w=arguments["w"][:, :128],
        u=arguments["u"][:, :128],
        g=arguments["g"][:, :128] if arguments.get("g") is not None else None,
        gk=arguments["gk"][:, :128] if arguments.get("gk") is not None else None,
        initial_state=arguments.get("initial_state"),
        use_exp2=bool(arguments.get("use_exp2", False)),
    )[2]
    torch.testing.assert_close(state, ref_prefix, atol=2e-3, rtol=2e-2)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_checkpoint_matches_triton_vllm_reference(dtype: torch.dtype) -> None:
    _require_hip()
    arguments = _make_inputs(lengths=(193, 129), heads=6, key_heads=2, dtype=dtype)
    state = torch.empty_like(arguments["initial_state"])
    offsets = torch.tensor([128, 64], device="cuda", dtype=torch.int32)

    h_hip, v_hip, ht_hip = chunk_gated_delta_rule_fwd_vllm_hip_blockdim64(
        **arguments,
        checkpoint_state=state,
        checkpoint_offsets=offsets,
    )
    h_tri, v_tri, ht_tri = triton_chunk_gated_delta_rule_fwd_h(
        k=arguments["k"],
        w=arguments["w"],
        u=arguments["u"],
        g=arguments["g"],
        initial_state=arguments["initial_state"].clone(),
        output_final_state=True,
        chunk_size=64,
        save_new_value=True,
        cu_seqlens=arguments["cu_seqlens"],
        transpose_state_layout=True,
    )
    atol = 2e-3 if dtype == torch.bfloat16 else 1e-3
    rtol = 2e-2 if dtype == torch.bfloat16 else 1e-2
    torch.testing.assert_close(h_hip, h_tri, atol=atol, rtol=rtol)
    torch.testing.assert_close(v_hip, v_tri, atol=atol, rtol=rtol)
    torch.testing.assert_close(ht_hip, ht_tri, atol=atol, rtol=rtol)

    for row, start, offset in [(0, 0, 128), (1, 193, 64)]:
        _, _, prefix_tri = triton_chunk_gated_delta_rule_fwd_h(
            k=arguments["k"][:, start : start + offset].contiguous(),
            w=arguments["w"][:, start : start + offset].contiguous(),
            u=arguments["u"][:, start : start + offset].contiguous(),
            g=arguments["g"][:, start : start + offset].contiguous(),
            initial_state=arguments["initial_state"][row : row + 1].contiguous(),
            output_final_state=True,
            chunk_size=64,
            save_new_value=True,
            transpose_state_layout=True,
        )
        torch.testing.assert_close(state[row], prefix_tri[0], atol=atol, rtol=rtol)


def test_graph_capture_uniform_batch_and_dense_row_zero() -> None:
    _require_hip()
    arguments = _make_inputs(lengths=(256,), index_dtype=torch.int64)
    arguments["cu_seqlens"] = None
    for name in ("k", "w", "u", "g"):
        arguments[name] = (
            arguments[name].expand(2, *arguments[name].shape[1:]).contiguous()
        )
    arguments["initial_state"] = (
        arguments["initial_state"].expand(2, 3, 128, 128).contiguous()
    )
    state = torch.empty_like(arguments["initial_state"])
    offsets = torch.tensor([128, 64], device="cuda", dtype=torch.int32)

    # Warmup before capture (also ensures JIT build is complete).
    chunk_gated_delta_rule_fwd_vllm_hip_blockdim64(
        **arguments,
        checkpoint_state=state,
        checkpoint_offsets=offsets,
        null_state_index=0,
    )
    state.fill_(-5.0)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = chunk_gated_delta_rule_fwd_vllm_hip_blockdim64(
            **arguments,
            checkpoint_state=state,
            checkpoint_offsets=offsets,
            null_state_index=0,
        )
    state.fill_(-9.0)
    graph.replay()
    torch.cuda.synchronize()

    baseline = chunk_gated_delta_rule_fwd_vllm_hip_blockdim64(**arguments)
    for x, y in zip(out, baseline):
        _exact(x, y)
    for row, offset in enumerate((128, 64)):
        prefix_args = {
            name: tensor[row : row + 1, :offset].contiguous()
            for name, tensor in arguments.items()
            if name in ("k", "w", "u", "g")
        }
        expected_cp = chunk_gated_delta_rule_fwd_vllm_hip_blockdim64(
            **prefix_args,
            initial_state=arguments["initial_state"][row : row + 1].contiguous(),
        )[2]
        _exact(state[row], expected_cp[0])


def test_int64_varlen_empty_sequence_and_terminal_boundary() -> None:
    _require_hip()
    arguments = _make_inputs(lengths=(0, 256, 193), index_dtype=torch.int64)
    state = torch.full_like(arguments["initial_state"], 13.0)
    chunk_gated_delta_rule_fwd_vllm_hip_blockdim64(
        **arguments,
        checkpoint_state=state,
        checkpoint_offsets=torch.tensor(
            [64, 256, 128], device="cuda", dtype=torch.int64
        ),
    )
    assert (state[:2] == 13.0).all()
    _exact(state[2], _run_prefix_final(arguments, 2, 256, 128)[0])


@pytest.mark.parametrize("lengths", [(193,), (193, 129, 71), (0, 256, 193)])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_varlen_chunk_offsets_with_terminal_total(
    lengths: tuple[int, ...], index_dtype: torch.dtype
) -> None:
    _require_hip()
    arguments = _make_inputs(lengths=lengths, index_dtype=index_dtype)
    _, indices, starts = _ensure_varlen_meta(arguments["cu_seqlens"], 64, None, None)
    terminal = torch.tensor([len(indices)], device="cuda", dtype=torch.int64)
    offsets_with_total = torch.cat((starts, terminal))
    checkpoint_offsets = torch.tensor(
        [128 if length > 128 else 0 for length in lengths],
        device="cuda",
        dtype=torch.int32,
    )

    state = torch.full_like(arguments["initial_state"], 13.0)
    expected_state = state.clone()
    expected = chunk_gated_delta_rule_fwd_vllm_hip_blockdim64(
        **arguments,
        chunk_indices=indices,
        chunk_offsets=starts,
        checkpoint_state=expected_state,
        checkpoint_offsets=checkpoint_offsets,
    )
    actual = chunk_gated_delta_rule_fwd_vllm_hip_blockdim64(
        **arguments,
        chunk_indices=indices,
        chunk_offsets=offsets_with_total,
        checkpoint_state=state,
        checkpoint_offsets=checkpoint_offsets,
    )
    for x, y in zip(actual, expected):
        _exact(x, y)
    _exact(state, expected_state)
    # Caller metadata, including the trailing total count, remains untouched.
    _exact(offsets_with_total, torch.cat((starts, terminal)))


def test_large_stride_uses_64_bit_cache_address() -> None:
    _require_hip()
    arguments = _make_inputs(lengths=(193,), heads=1, key_heads=1)
    stride = 2**30 + 128  # > 4 GiB in bytes per row
    try:
        storage = torch.empty(2 * stride + 128 * 128, device="cuda", dtype=torch.float32)
    except torch.OutOfMemoryError:
        pytest.skip("Insufficient free VRAM for >8 GiB 64-bit stride allocation")
    state = storage.as_strided((3, 1, 128, 128), (stride, 128 * 128, 128, 1))
    state[0].fill_(17.0)
    chunk_gated_delta_rule_fwd_vllm_hip_blockdim64(
        **arguments,
        checkpoint_state=state,
        checkpoint_offsets=torch.tensor([128], device="cuda", dtype=torch.int32),
        checkpoint_state_indices=torch.tensor([2], device="cuda", dtype=torch.int32),
    )
    _exact(state[2], _run_prefix_final(arguments, 0, 0, 128)[0])
    assert (state[0] == 17.0).all()


@pytest.mark.parametrize("use_exp2", [False, True])
def test_nonzero_key_gate_checkpoint(
    monkeypatch: pytest.MonkeyPatch, use_exp2: bool
) -> None:
    _require_hip()
    monkeypatch.setenv("AITER_FLA_FORCE_BV", "32")
    arguments = _make_inputs(lengths=(193,))
    arguments.update(
        gk=-torch.rand_like(arguments["w"], dtype=torch.float32) * 0.02,
        use_exp2=use_exp2,
    )
    state = torch.empty_like(arguments["initial_state"])
    actual = chunk_gated_delta_rule_fwd(
        **arguments,
        checkpoint_state=state,
        checkpoint_offsets=torch.tensor([128], device="cuda", dtype=torch.int64),
    )
    baseline = chunk_gated_delta_rule_fwd(**arguments)
    for x, y in zip(actual, baseline):
        _exact(x, y)
    _exact(state[0], _run_prefix_final(arguments, 0, 0, 128)[0])


def test_packed_inputs_and_mapped_initial_state_pool() -> None:
    _require_hip()
    arguments = _make_inputs(lengths=(193, 129))
    pool = torch.randn(5, 3, 128, 128, device="cuda", dtype=torch.float32) * 0.01
    arguments.update(
        initial_state=pool,
        initial_state_indices=torch.tensor([4, 1], device="cuda", dtype=torch.int32),
    )
    for name in ("k", "w", "u", "g"):
        arguments[name] = arguments[name][0]

    state = torch.full((4, 3, 128, 128), 23.0, device="cuda", dtype=torch.float32)
    offsets = torch.tensor([128, 64], device="cuda", dtype=torch.int64)
    actual = chunk_gated_delta_rule_fwd_vllm_hip_blockdim64(
        **arguments,
        checkpoint_state=state,
        checkpoint_offsets=offsets,
        checkpoint_state_indices=torch.tensor([3, 0], device="cuda", dtype=torch.int32),
    )
    expected = chunk_gated_delta_rule_fwd_vllm_hip_blockdim64(**arguments)
    _exact(actual[0][0], expected[0][0])
    _exact(actual[1], expected[1])
    _exact(actual[2][[4, 1]], expected[2][[4, 1]])

    for row, start, count, slot in ((4, 0, 128, 3), (1, 193, 64, 0)):
        stopped = {
            name: arguments[name][start : start + count].unsqueeze(0).contiguous()
            for name in ("k", "w", "u", "g")
        }
        stopped["initial_state"] = pool[row : row + 1].contiguous()
        _exact(state[slot], chunk_gated_delta_rule_fwd_vllm_hip_blockdim64(**stopped)[2][0])
    assert (state[[1, 2]] == 23.0).all()


@pytest.mark.parametrize("bv", ["16", "32"])
@pytest.mark.parametrize(
    "lengths,offsets",
    [
        ((64,), (64,)),
        ((71, 128, 193), (64, 64, 192)),
    ],
)
def test_terminal_interior_and_single_chunk_boundaries(
    monkeypatch: pytest.MonkeyPatch,
    bv: str,
    lengths: tuple[int, ...],
    offsets: tuple[int, ...],
) -> None:
    """Cover nt=1 (no interior boundary) and nt>=2 last_chunk full/tail boundaries."""
    _require_hip()
    monkeypatch.setenv("AITER_FLA_FORCE_BV", bv)

    arguments = _make_inputs(lengths=lengths)
    state = torch.full_like(arguments["initial_state"], 19.0)
    cp_offsets = torch.tensor(offsets, device="cuda", dtype=torch.int32)

    actual = chunk_gated_delta_rule_fwd_vllm_hip_blockdim64(
        **arguments,
        checkpoint_state=state,
        checkpoint_offsets=cp_offsets,
    )
    baseline = chunk_gated_delta_rule_fwd_vllm_hip_blockdim64(**arguments)
    for x, y in zip(actual, baseline):
        _exact(x, y)

    start = 0
    for row, (length, offset) in enumerate(zip(lengths, offsets)):
        if 0 < offset < length and offset % 64 == 0:
            _exact(state[row], _run_prefix_final(arguments, row, start, offset)[0])
        else:
            assert (state[row] == 19.0).all()
        start += length


@pytest.mark.parametrize("heads", [12, 24, 48])
def test_production_heads_repeated_internal_offsets(heads: int) -> None:
    _require_hip()
    arguments = _make_inputs(lengths=(2048,), heads=heads, key_heads=heads // 3)
    state = torch.empty_like(arguments["initial_state"])
    offsets = torch.tensor([64], device="cuda", dtype=torch.int32)
    baseline = chunk_gated_delta_rule_fwd_vllm_hip_blockdim64(**arguments)
    same_bv = _auto_baseline_uses_same_bv(heads)
    for offset in (64, 1024, 1984):
        offsets.fill_(offset)
        actual = chunk_gated_delta_rule_fwd_vllm_hip_blockdim64(
            **arguments,
            checkpoint_state=state,
            checkpoint_offsets=offsets,
        )
        prefix_final = _run_prefix_final(arguments, 0, 0, offset)[0]
        if same_bv:
            for x, y in zip(actual, baseline):
                _exact(x, y)
            _exact(state[0], prefix_final)
        else:
            for x, y in zip(actual, baseline):
                torch.testing.assert_close(x, y, atol=2e-3, rtol=2e-2)
            torch.testing.assert_close(state[0], prefix_final, atol=2e-3, rtol=2e-2)


@pytest.mark.parametrize(
    "invalid",
    [
        "missing_state",
        "missing_offsets",
        "indices_without_state",
        "bad_null_index",
        "dtype",
        "offset_dtype",
        "offset_shape",
        "index_dtype",
        "state_stride",
        "unindexed_rows",
        "layout",
        "chunk",
        "force_bv_64",
        "force_bv_128",
    ],
)
def test_validation(monkeypatch: pytest.MonkeyPatch, invalid: str) -> None:
    _require_hip()
    arguments = _make_inputs(lengths=(193,))
    arguments.update(
        checkpoint_state=torch.empty_like(arguments["initial_state"]),
        checkpoint_offsets=torch.tensor([128], device="cuda", dtype=torch.int32),
    )
    if invalid == "missing_state":
        arguments.pop("checkpoint_state")
    elif invalid == "missing_offsets":
        arguments.pop("checkpoint_offsets")
    elif invalid == "indices_without_state":
        arguments.pop("checkpoint_state")
        arguments.pop("checkpoint_offsets")
        arguments["checkpoint_state_indices"] = torch.tensor(
            [0], device="cuda", dtype=torch.int32
        )
    elif invalid == "bad_null_index":
        arguments["null_state_index"] = 1
    elif invalid == "dtype":
        arguments["checkpoint_state"] = arguments["checkpoint_state"].bfloat16()
    elif invalid == "offset_dtype":
        arguments["checkpoint_offsets"] = arguments["checkpoint_offsets"].float()
    elif invalid == "offset_shape":
        arguments["checkpoint_offsets"] = torch.zeros(2, device="cuda", dtype=torch.int32)
    elif invalid == "index_dtype":
        arguments["checkpoint_state_indices"] = torch.zeros(
            1, device="cuda", dtype=torch.float32
        )
    elif invalid == "state_stride":
        arguments["checkpoint_state"] = arguments["checkpoint_state"].transpose(2, 3)
    elif invalid == "unindexed_rows":
        arguments["checkpoint_state"] = torch.empty(
            2, 3, 128, 128, device="cuda", dtype=torch.float32
        )
    elif invalid == "layout":
        arguments["transpose_state_layout"] = False
    elif invalid == "chunk":
        arguments["chunk_size"] = 32
    elif invalid == "force_bv_64":
        monkeypatch.setenv("AITER_FLA_FORCE_BV", "64")
    elif invalid == "force_bv_128":
        monkeypatch.setenv("AITER_FLA_FORCE_BV", "128")

    with pytest.raises((RuntimeError, ValueError, TypeError)):
        chunk_gated_delta_rule_fwd_vllm_hip_blockdim64(**arguments)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
