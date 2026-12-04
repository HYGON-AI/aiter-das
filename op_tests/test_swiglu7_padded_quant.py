# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

import pytest
import torch

import aiter


def reference(x, inverse, valid):
    gate = x[:, : 2 * valid : 2].float().clamp(max=7)
    value = x[:, 1 : 2 * valid : 2].float().clamp(-7, 7)
    gate = gate * (1 + torch.exp(-1.702 * gate)).reciprocal()
    z = (gate * (value + 1)).bfloat16().float() * inverse[:valid]
    maximum = torch.where(z.isnan(), 0.0, z.abs()).amax(dim=1)
    factor = torch.where(maximum > 0, 127.0 / maximum.double(), 0.0).float()
    rounded = (z * factor[:, None]).round()
    q = torch.where(rounded.isnan(), -128.0, rounded.clamp(-127, 127)).to(torch.int8)
    return torch.nn.functional.pad(q, (0, inverse.numel() - valid)), (maximum.double() / 127).float()


def buffers(x, inverse):
    q = torch.full((x.shape[0], inverse.numel()), 42, dtype=torch.int8, device=x.device)
    return q, torch.full((x.shape[0],), -1.0, device=x.device)


def check(x, inverse, valid):
    q, scale = buffers(x, inverse)
    aiter.swiglu7_padded_quant(x, inverse, q, scale, valid, inverse.numel())
    expected_q, expected_scale = reference(x, inverse, valid)
    assert torch.equal(scale.view(torch.int32), expected_scale.view(torch.int32))
    assert torch.equal(q, expected_q)


@pytest.mark.parametrize("rows,valid,width,pitch", [
    (0, 4, 8, 16), (1, 4, 4, 8), (7, 124, 128, 256),
    (15, 8188, 8192, 16384), (16, 8192, 8196, 16384),
    (17, 10920, 11008, 21888), (33, 12288, 12288, 24576),
])
def test_bitwise(rows, valid, width, pitch):
    gen = torch.Generator(device="cuda").manual_seed(12345)
    x = torch.randn((rows, pitch), device="cuda", dtype=torch.bfloat16, generator=gen)
    inverse = torch.randn(width, device="cuda", generator=gen)
    check(x, inverse, valid)


def test_encodings_and_special_rows():
    # Exercise every gate bit pattern, including cold LUT entries.
    gate = torch.arange(65536, device="cuda", dtype=torch.int32).short().view(torch.bfloat16)
    gate = gate.reshape(64, 1024)
    x = torch.stack((gate, torch.zeros_like(gate)), dim=-1).flatten(1)
    inverse = torch.ones(1024, device="cuda")
    check(x, inverse, 1024)
    x[0].zero_()
    x[1].fill_(float("nan"))
    inverse[30] = float("inf")
    check(x, inverse, 1024)


def test_wave_max_and_padding():
    # Make each of the 64 lanes the sole contributor to one row's scale.
    x = torch.zeros((64, 520), device="cuda", dtype=torch.bfloat16)
    lane = torch.arange(64, device=x.device)
    x[lane, 8 * lane] = 3
    x[:, 512:] = float("nan")
    inverse = torch.ones(260, device=x.device)
    inverse[256:] = float("nan")
    check(x, inverse, 256)


def test_graph_replay():
    x = torch.ones((7, 256), device="cuda", dtype=torch.bfloat16)
    inverse = torch.ones(128, device=x.device)
    q, scale = buffers(x, inverse)
    aiter.swiglu7_padded_quant(x, inverse, q, scale, 128, 128)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        aiter.swiglu7_padded_quant(x, inverse, q, scale, 128, 128)
    x.fill_(3)
    graph.replay()
    ref_q, ref_scale = reference(x, inverse, 128)
    assert torch.equal(q, ref_q)
    assert torch.equal(scale.view(torch.int32), ref_scale.view(torch.int32))


def test_reject_invalid_layouts():
    x = torch.zeros((2, 256), device="cuda", dtype=torch.bfloat16)
    inv = torch.ones(128, device=x.device)
    q, scale = buffers(x, inv)
    with pytest.raises(RuntimeError, match="col alignment"):
        aiter.swiglu7_padded_quant(x, inv, q, scale, 127, 128)
    with pytest.raises(RuntimeError, match="shape mismatch"):
        aiter.swiglu7_padded_quant(x, inv, q[:1], scale, 128, 128)
    with pytest.raises(RuntimeError, match="overlap|single memory location"):
        aiter.swiglu7_padded_quant(x, inv, q, inv[:2], 128, 128)
