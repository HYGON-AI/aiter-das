# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""W16A16 expert-parallel correctness through aiter_moe."""

import pytest
import torch

from aiter.moe import (
    MoeQuantType,
    MoeSolutionType,
    aiter_moe,
    aiter_moe_shfl_weight,
    get_aiter_moe_config,
)
from op_tests.utility.moe_ep import (
    ExpertWeight,
    assert_ep_close,
    check_expert_parallel,
    ep_device,
    fp_weight,
    reference_shard,
)


@pytest.mark.parametrize(
    "tokens,topk,dtype,inplace",
    [(7, 1, torch.float16, False), (65, 4, torch.bfloat16, True)],
    ids=["decode-fp16-top1", "prefill-bf16-top4-inplace"],
)
def test_aiter_moe_w16a16_ep(ep_device, tokens, topk, dtype, inplace):
    experts, k, n = 16, 256, 128
    x = torch.randn((tokens, k), dtype=dtype, device=ep_device)
    w1 = fp_weight(experts, 2 * n, k, dtype, ep_device)
    w2 = fp_weight(experts, k, n, dtype, ep_device)
    check_expert_parallel(
        x, ExpertWeight(w1, w1), ExpertWeight(w2, w2), topk,
        MoeQuantType.W16A16, MoeSolutionType.TRITON,
        rms_rtol=0.015, routed_scaling=0.75, inplace=inplace,
    )


@pytest.mark.parametrize("ep_size", [2, 4])
@pytest.mark.parametrize("tokens", [8, 513])
def test_aiter_moe_w16a16_qwen4_moe_c_ep(ep_device, ep_size, tokens):
    if torch.cuda.get_device_properties(ep_device).gcnArchName.split(":")[0] != "gfx936":
        pytest.skip("Qwen4 W16A16 MoE-C EP configs require gfx936")

    experts, k, n, topk = 256, 2048, 512, 8
    local_experts = experts // ep_size
    dtype = torch.bfloat16
    x = torch.randn((tokens, k), dtype=dtype, device=ep_device)
    w1 = fp_weight(experts, 2 * n, k, dtype, ep_device)
    w2 = fp_weight(experts, k, n, dtype, ep_device)
    ids = torch.rand((tokens, experts), device=ep_device).topk(topk).indices.to(torch.int32)
    for rank in range(ep_size):
        ids[rank] = rank * local_experts + torch.arange(topk, device=ep_device)
    weights = torch.rand_like(ids, dtype=torch.float32)
    weights /= weights.sum(dim=-1, keepdim=True)
    ok, config = get_aiter_moe_config(
        M=tokens, E=local_experts, N1=2 * n, N2=n, K=k, top_k=topk,
        block_size=0, dtype=dtype, quant_type=MoeQuantType.W16A16,
        spec_sol_type=MoeSolutionType.MOE_C,
    )
    assert ok and config.solution_type == MoeSolutionType.MOE_C
    partials = []
    for rank in range(ep_size):
        start, end = rank * local_experts, (rank + 1) * local_experts
        expert_map = torch.full((experts,), -1, dtype=torch.int32, device=ep_device)
        expert_map[start:end] = torch.arange(local_experts, dtype=torch.int32, device=ep_device)
        packed_w1, packed_w2 = aiter_moe_shfl_weight(w1[start:end], w2[start:end], config)
        actual = aiter_moe(
            x, packed_w1, packed_w2, weights, ids, config,
            global_num_experts=experts, expert_map=expert_map, use_weight_shuffle=True,
        )
        assert torch.count_nonzero(actual[~((ids >= start) & (ids < end)).any(dim=1)]) == 0
        expected = reference_shard(x, w1, w2, ids, weights, range(start, end), 1.0, False)
        assert_ep_close(actual, expected, 0.015)
        partials.append(actual.float())

    expected = reference_shard(x, w1, w2, ids, weights, range(experts), 1.0, False)
    assert_ep_close(torch.stack(partials).sum(dim=0), expected, 0.015)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
