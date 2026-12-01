# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Correctness tests for the AITER SubBlock sparse attention stack.

Three groups, selected with ``-k``:

  * ``native``  -- the BSA operator alone (``bsa_attn_blk64_fwd``).
  * ``router``  -- the Triton routing half (``SubBlockRouter``).
  * ``sbsa``    -- the per-call and object entry points, routing + operator.

Run:
    python -m pytest op_tests/test_subblock_sparse_attn.py -k native -v

The key check is the first one. At ``sparsity == 0`` every key block is inside
the budget, so the block-sparse result must reproduce dense attention up to
bf16 rounding. That single assertion covers the routing indices, the tail block
sizes and the softmax scale together -- none of which an accuracy comparison at
a real sparsity level would pin down.

Sparse cases are checked against an FP32 oracle that masks the score matrix to
the selected blocks and normalizes over exactly that mask.
"""

import math

import pytest
import torch
import torch.nn.functional as F

import aiter
from aiter.ops.subblock_sparse_attn import dense_block_index
from aiter.ops.triton.subblock_sparse import (
    RoutingPlan,
    SubBlockRouter,
    fused_topk,
)
from aiter.ops.triton.subblock_sparse.router import _snap_up_to_8

HEAD_DIM = 128
BLOCK = 64

def dense_reference(q, k, v, scale=None):
    """Dense non-causal attention via SDPA, returned in BSHD."""
    scale = HEAD_DIM**-0.5 if scale is None else scale
    return F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        scale=scale,
    ).transpose(1, 2)

def sparse_reference(q, k, v, index, block_sizes=None, scale=None):
    """FP32 oracle: softmax restricted to the selected key blocks.

    Deliberately slow and loop-based -- it is the thing under suspicion, so it
    shares no code with the kernel. A row whose selection is empty produces
    O=0, matching the operator's documented contract.
    """
    scale = HEAD_DIM**-0.5 if scale is None else scale
    b, sq, h, _ = q.shape
    sk = k.shape[1]
    hkv = k.shape[2]
    gq = (sq + BLOCK - 1) // BLOCK
    rep = h // hkv

    kf = k.float().repeat_interleave(rep, dim=2)
    vf = v.float().repeat_interleave(rep, dim=2)
    out = torch.zeros(q.shape, dtype=torch.float32, device=q.device)

    for bi in range(b):
        for hi in range(h):
            for gi in range(gq):
                lo = gi * BLOCK
                hi_end = min(lo + BLOCK, sq)
                keep = torch.zeros(sk, dtype=torch.bool, device=q.device)
                for blk in index[bi, hi, gi].tolist():
                    start = int(blk) * BLOCK
                    stop = sk
                    if block_sizes is not None:
                        stop = min(sk, start + int(block_sizes[int(blk)]))
                    keep[start:stop] = True
                if not keep.any():
                    continue
                qs = q[bi, lo:hi_end, hi].float()
                scores = qs @ kf[bi, :, hi].T * scale
                scores = scores.masked_fill(~keep[None, :], float("-inf"))
                probs = torch.softmax(scores, dim=-1)
                out[bi, lo:hi_end, hi] = probs @ vf[bi, :, hi]
    return out.to(q.dtype)

def random_sparse_index(b, h, sq, sk, keep, device):
    """Random selection of `keep` key blocks per query block.

    A partial tail block is placed last in every row, as the kernel requires.
    """
    gq = (sq + BLOCK - 1) // BLOCK
    gk = (sk + BLOCK - 1) // BLOCK
    full = gk if sk % BLOCK == 0 else gk - 1
    index = torch.empty((b, h, gq, keep), dtype=torch.int32, device=device)
    for gi in range(gq):
        for bi in range(b):
            for hi in range(h):
                picks = torch.randperm(full, device=device)[: min(keep, full)]
                if sk % BLOCK and keep > full:
                    picks = torch.cat(
                        [picks, torch.tensor([gk - 1], device=device)]
                    )
                index[bi, hi, gi] = picks
    return index

def assert_close(got, want, msg, atol=2e-2, rtol=2e-2):
    got = got.float()
    want = want.float()
    err = (got - want).abs().max().item()
    cos = F.cosine_similarity(got.flatten(), want.flatten(), dim=0).item()
    assert err <= atol, f"{msg}: max abs err {err:.5f} > {atol}"
    assert cos >= 0.999, f"{msg}: cosine {cos:.6f} < 0.999"

@pytest.mark.native
@pytest.mark.parametrize("seqlen", [128, 256, 4096])
@pytest.mark.parametrize("heads", [1, 4])
@pytest.mark.parametrize("batch", [1, 2])
def test_dense_equivalence(seqlen, heads, batch):
    """sparsity=0: all blocks selected must reproduce dense attention."""
    torch.manual_seed(0)
    q = torch.randn(batch, seqlen, heads, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)

    index, num_blocks = dense_block_index(batch, heads, seqlen, seqlen, q.device)
    out = aiter.bsa_attn_blk64_fwd(
        q, k, v, index, num_blocks,
        block_sizes=aiter.block_sizes_for(seqlen, q.device),
    )
    assert out.shape == q.shape and out.dtype == torch.bfloat16
    assert_close(out, dense_reference(q, k, v), "dense-equivalence")
    assert torch.isfinite(out.float()).all()


@pytest.mark.native
@pytest.mark.parametrize(
    "batch,sq,sk,heads,keep,kv_heads,strided,with_sizes",
    [(2, 65536, 16384, 2, 128, 2, False, True),
     (1, 65537, 65557, 2, 129, 1, True, True),
     (1, 70001, 32769, 2, 256, 2, False, True),
     (2, 65599, 32768, 3, 257, 1, True, True),
     (1, 81920, 65557, 2, 513, 2, False, True),
     (1, 65537, 65557, 2, 513, 1, True, False)],
)
def test_gfx936_kv_strides_preserve_order(batch, sq, sk, heads, keep, kv_heads, strided, with_sizes):
    """Direct reads and compatibility copies preserve each Q64's selection."""
    if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx936"):
        pytest.skip("gfx936 KV backend")
    torch.manual_seed(19)
    q = torch.randn(batch, heads, sq, HEAD_DIM, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    k = torch.randn(batch, kv_heads, sk, HEAD_DIM * (2 if strided else 1), device="cuda", dtype=torch.bfloat16)
    if strided:
        k = k[..., 1::2]
    k = k.transpose(1, 2)
    v = torch.randn(batch, kv_heads, sk, HEAD_DIM * 2, device="cuda", dtype=torch.bfloat16)
    v = v[..., 1::2].transpose(1, 2)  # Non-unit D stride and storage offset.
    gq, gk = (sq + 63) // 64, (sk + 63) // 64
    selected = torch.rand(batch, heads, gq, gk - 1, device="cuda").topk(keep - 1, dim=-1).indices
    selected = selected.to(torch.int32)  # Independent, unsorted selections.
    index = torch.cat((selected, torch.full((batch, heads, gq, 1), gk - 1, device="cuda", dtype=torch.int32)), dim=-1)
    if strided:
        storage = torch.empty(batch, heads, gq, keep * 2 + 3, device="cuda", dtype=torch.int32)
        view = storage[..., 1:1 + keep * 2:2]
        view.copy_(index)
        index = view
    sizes = aiter.block_sizes_for(sk, q.device) if with_sizes else None
    # Fixed and explicit per-row counts must agree, including LSE and striding.
    counts = torch.full((batch, heads, gq), keep, device="cuda", dtype=torch.int32)
    want, want_lse = aiter.bsa_attn_blk64_fwd_lse(q, k, v, index, keep, sizes, counts)
    got, got_lse = aiter.bsa_attn_blk64_fwd_lse(q, k, v, index, keep, sizes)
    assert torch.equal(got, want)
    assert torch.equal(got_lse, want_lse)
    assert torch.isfinite(got).all()
    # Caller buffers may alias Q and have a different layout from the temporary.
    aliased = aiter.bsa_attn_blk64_fwd(q, k, v, index, keep, sizes, out=q)
    assert aliased.data_ptr() == q.data_ptr()
    assert torch.equal(aliased, want)


@pytest.mark.native
@pytest.mark.parametrize("batch,sq,sk,heads,kv_heads,capacity", [
    (1, 4097, 8193, 2, 2, 129),
    (2, 81983, 4097, 3, 1, 33),
])
def test_gfx936_variable_counts(batch, sq, sk, heads, kv_heads, capacity):
    """Each batch/head/Q64 keeps its count and ignores inactive index slots."""
    if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx936"):
        pytest.skip("gfx936 KV backend")
    torch.manual_seed(31)
    q = torch.randn(batch, sq, heads, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(batch, sk, kv_heads, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    gq, gk = (sq + 63) // 64, (sk + 63) // 64
    prefix = torch.rand(batch, heads, gq, gk - 1, device="cuda").argsort(dim=-1)[..., :capacity-1].to(torch.int32)
    index = torch.cat((prefix, torch.full((batch, heads, gq, 1), gk-1,
                                        device="cuda", dtype=torch.int32)), dim=-1)
    storage = torch.empty(batch, heads, gq*2+1, device="cuda", dtype=torch.int32)
    nums = storage[..., 1::2]
    choices = torch.tensor([0, 1, 3, 4, 7, 8, capacity-1, capacity], device="cuda", dtype=torch.int32)
    nums.copy_(choices[torch.arange(batch*heads*gq, device="cuda").view(batch, heads, gq) % len(choices)])
    # Put the partial KV block last in each nonempty row; poison inactive slots.
    slots = torch.arange(capacity, device="cuda").view(1, 1, 1, capacity)
    index = torch.where(slots == nums[..., None]-1, gk-1, index)
    index = torch.where(slots < nums[..., None], index, -1000000).to(torch.int32)
    sizes = aiter.block_sizes_for(sk, q.device)
    # Explicit counts override this deliberately unrelated fixed-count argument.
    got, lse = aiter.bsa_attn_blk64_fwd_lse(q, k, v, index, 0, sizes, nums)
    for bi in range(batch):
        for hi in range(heads):
            for qi in sorted({0, 1, 6, 7, gq//2, gq-1}):
                start, stop = qi*64, min((qi+1)*64, sq)
                count = int(nums[bi, hi, qi])
                if count == 0:
                    assert torch.count_nonzero(got[bi, start:stop, hi]) == 0
                    assert torch.isneginf(lse[bi, hi, start:stop]).all()
                    continue
                ids = index[bi, hi, qi, :count].to(torch.int64)
                tokens = (ids[:, None]*64 + torch.arange(64, device="cuda")).flatten()
                tokens = tokens[tokens < sk]
                kh = 0 if kv_heads == 1 else hi
                scores = q[bi, start:stop, hi].float() @ k[bi, tokens, kh].float().T * HEAD_DIM**-0.5
                want = (scores.softmax(-1) @ v[bi, tokens, kh].float()).to(q.dtype)
                assert_close(got[bi, start:stop, hi], want, "variable-count row")
                torch.testing.assert_close(lse[bi, hi, start:stop], scores.logsumexp(-1), atol=2e-3, rtol=2e-3)


@pytest.mark.native
@pytest.mark.parametrize("sq,index_offset,variable", [
    pytest.param(257, offset, variable,
                 id=f"{'variable' if variable else 'fixed'}-offset{offset}")
    for variable in (False, True) for offset in range(4)
] + [pytest.param(49153, 1, False, id="qhead-offset1")])
def test_gfx936_contiguous_index_prefetch(sq, index_offset, variable):
    """Contiguous odd-width rows exercise four-dword prefetch at every alignment.

    Zero logits give a closed-form mean of the selected block values. Distinct
    block codes expose incorrect indices independently of any BSA reference.
    """
    if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx936"):
        pytest.skip("gfx936 scalar index prefetch")
    torch.manual_seed(79)
    batch, heads, keep, kv_blocks = 2, 2, 129, 173
    gq = (sq + BLOCK - 1) // BLOCK
    q = torch.zeros(batch, sq, heads, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    k = torch.zeros(batch, kv_blocks * BLOCK, heads, HEAD_DIM,
                    device=q.device, dtype=q.dtype)
    codes = (torch.randint(0, 2, (batch, heads, kv_blocks, 16), device=q.device) * 2 - 1)
    block_values = codes.repeat(1, 1, 1, HEAD_DIM // 16).to(q.dtype)
    v = block_values.transpose(1, 2).repeat_interleave(BLOCK, dim=1).contiguous()
    selected = torch.rand(batch, heads, gq, kv_blocks, device=q.device).argsort(-1)[..., :keep]
    selected = selected.sort(-1).values
    storage = torch.full((batch * heads * gq * keep + index_offset,), -1000000,
                         device=q.device, dtype=torch.int32)
    index = storage[index_offset:].view(batch, heads, gq, keep)
    index.copy_(selected)
    counts = torch.full((batch, heads, gq), keep, device=q.device, dtype=torch.int32)
    if variable:
        choices = torch.tensor([8, 9, keep - 1, keep], device=q.device, dtype=torch.int32)
        counts.copy_(choices[torch.arange(batch * heads * gq, device=q.device).view_as(counts) % 4])
        active = torch.arange(keep, device=q.device) < counts[..., None]
        index.masked_fill_(~active, -1000000)
    else:
        active = torch.ones_like(index, dtype=torch.bool)
    # Every row has at least eight entries, so it reaches the next-group
    # four-dword prefetch. A 129-entry row advances the address by 516 bytes.
    assert index.is_contiguous() and index.stride(-1) == 1 and index.stride(-2) == keep
    assert index.data_ptr() % 16 == index_offset * index.element_size()
    assert {(index.data_ptr() + row * keep * index.element_size()) % 16
            for row in range(4)} == {0, 4, 8, 12}
    out, lse = aiter.bsa_attn_blk64_fwd_lse(
        q, k, v, index, keep, q2k_block_nums=counts if variable else None)

    chosen = codes[:, :, None].expand(-1, -1, gq, -1, -1).gather(
        3, selected[..., None].expand(-1, -1, -1, -1, codes.shape[-1]))
    means = (chosen * active[..., None]).sum(3).float() / counts[..., None]
    expected = means.repeat(1, 1, 1, HEAD_DIM // codes.shape[-1]).repeat_interleave(
        BLOCK, dim=2)[:, :, :sq].transpose(1, 2).to(q.dtype)
    expected_lse = (counts.float() * BLOCK).log().repeat_interleave(BLOCK, dim=-1)[..., :sq]
    torch.testing.assert_close(out, expected, atol=1e-3, rtol=0)
    torch.testing.assert_close(lse, expected_lse, atol=2e-4, rtol=0)


@pytest.mark.native
@pytest.mark.parametrize("with_sizes", [True, False])
def test_gfx936_variable_layout_graph_replay(with_sizes):
    """A captured call must follow changed counts and K/V data on every replay."""
    if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx936"):
        pytest.skip("gfx936 KV backend")
    torch.manual_seed(37)
    batch, seqlen, heads = 2, 8193, 2
    q, k, v = [torch.randn(batch, seqlen, heads, HEAD_DIM,
                          device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    # K can be read directly while V needs a strided copy in the ordinary
    # layout. Exercise the independent preparation decisions in graph replay.
    v = torch.randn(batch, heads, seqlen, HEAD_DIM * 2,
                    device="cuda", dtype=torch.bfloat16)[..., 1::2].transpose(1, 2)
    blocks = (seqlen + 63) // 64
    index = torch.arange(blocks, device="cuda", dtype=torch.int32).expand(
        batch, heads, blocks, blocks).contiguous()
    counts = torch.full((batch, heads, blocks), blocks, device="cuda", dtype=torch.int32)
    sizes = aiter.block_sizes_for(seqlen, q.device) if with_sizes else None

    def call():
        return aiter.bsa_attn_blk64_fwd_lse(q, k, v, index, 0, sizes, counts)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        call()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output, lse = call()
    for active in [0, 1, blocks, 1, 0, blocks]:
        counts.fill_(active)
        if active == blocks:
            index.copy_(torch.arange(blocks, device="cuda", dtype=torch.int32))
        else:
            index.fill_(-1000000)
            if active:
                index[..., 0] = blocks - 1
        k.neg_()
        v.neg_()
        graph.replay()
        if active == 0:
            assert torch.count_nonzero(output) == 0
            assert torch.isneginf(lse).all()
        elif active == 1:
            # One real token in the final KV64. Without sizes, the other 63
            # padded tokens have zero K/V and still participate in softmax.
            logits = (q.float() * k[:, -1:, :, :].float()).sum(-1) * HEAD_DIM**-0.5
            if with_sizes:
                want = v[:, -1:, :, :].expand_as(q)
                want_lse = logits.transpose(1, 2)
            else:
                normalization = torch.logaddexp(logits, torch.full_like(logits, math.log(63)))
                want = ((logits - normalization).exp()[..., None] * v[:, -1:, :, :].float()).to(q.dtype)
                want_lse = normalization.transpose(1, 2)
            assert_close(output, want, "partial KV64")
            torch.testing.assert_close(lse, want_lse, atol=2e-3, rtol=2e-3)
        else:
            if with_sizes:
                want = dense_reference(q, k, v)
            else:
                padding = torch.zeros(batch, blocks*64-seqlen, heads, HEAD_DIM,
                                      device=q.device, dtype=q.dtype)
                want = dense_reference(q, torch.cat((k, padding), 1), torch.cat((v, padding), 1))
            assert_close(output, want, "full KV")


@pytest.mark.native
@pytest.mark.parametrize("batch,heads", [(1, 8), (2, 8), (1, 16), (1, 32)])
@pytest.mark.parametrize("with_sizes", [True, False])
def test_gfx936_qhead_graph_replay(batch, heads, with_sizes):
    """Fixed-count dispatch follows updated indices on every Graph replay.

    Explicit per-row counts provide an equivalent kernel specialization for
    comparison. Exercise Q/head batches, a partial Q/KV tile, strided indices,
    both KV layouts, batch offsets and LSE through the public API.
    """
    props = torch.cuda.get_device_properties(0)
    if not props.gcnArchName.startswith("gfx936"):
        pytest.skip("gfx936 Q/head dispatch")
    torch.manual_seed(47)
    # Cross two cohorts so balancing creates multiple Q batches. At <=192
    # VGPR this backend targets four resident CTAs per CU.
    sq = 4 * props.multi_processor_count * 4 * BLOCK + 1
    sk, keep = 65535, 128
    q = torch.randn(batch, heads, sq, HEAD_DIM, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    k, v = [torch.randn(batch, sk, heads, HEAD_DIM, device="cuda", dtype=q.dtype)
            for _ in range(2)]
    if not with_sizes:
        k, v = [x.transpose(1, 2).contiguous().transpose(1, 2) for x in (k, v)]
    gq, gk = (sq + BLOCK - 1) // BLOCK, (sk + BLOCK - 1) // BLOCK
    storage = torch.empty(batch, heads, gq, keep * 2 + 1, device="cuda", dtype=torch.int32)
    index = storage[..., 1::2]
    shared = torch.arange(keep, device="cuda", dtype=torch.int32)
    index.copy_(shared)
    counts = torch.full((batch, heads, gq), keep, device="cuda", dtype=torch.int32)
    sizes = aiter.block_sizes_for(sk, q.device) if with_sizes else None

    def call(block_nums=None):
        return aiter.bsa_attn_blk64_fwd_lse(q, k, v, index, keep, sizes, block_nums)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        call()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output, lse = call()

    for pattern in ["shared", "random", "window", "shared", "random"]:
        if pattern == "shared":
            index.copy_(shared)
        elif pattern == "window":
            rows = torch.arange(gq, device="cuda", dtype=torch.int32) % (gk - keep + 1)
            index.copy_(rows[:, None] + shared)
        else:
            picks = torch.rand(batch, heads, gq, gk, device="cuda").topk(keep, dim=-1).indices
            index.copy_(picks.sort(dim=-1).values.to(torch.int32))
        q.neg_()
        k.mul_(0.999)
        graph.replay()
        want, want_lse = call(counts)
        assert torch.equal(output, want), pattern
        assert torch.equal(lse, want_lse), pattern


@pytest.mark.native
@pytest.mark.parametrize(
    'sq,batch,heads,kv_heads,variable,with_sizes',
    [(49151, 2, 2, 2, True, True),
     (49152, 2, 2, 2, True, True),
     (49153, 2, 2, 1, True, True),
     (81921, 2, 3, 3, True, False),
     (81921, 1, 1, 1, False, True),
     (49152, 1, 2, 1, False, False),
     (49153, 1, 3, 3, False, True)],
)
def test_gfx936_qhead_offsets_and_boundary(sq, batch, heads, kv_heads, variable, with_sizes):
    """Check Q, KV, index, count, output and LSE offsets against closed-form softmax.

    The first KV64 contains 64 identical keys/values; the second contains one
    real token. Distinct batch/head vectors and query rows expose misplaced
    slices. Empty rows and one/two-block rows expose count and index offsets.
    """
    if not torch.cuda.get_device_properties(0).gcnArchName.startswith('gfx936'):
        pytest.skip('gfx936 Q/head scheduling')
    torch.manual_seed(71)
    q = torch.randn(batch, heads, sq, 128, device='cuda', dtype=torch.bfloat16).transpose(1, 2)
    d = torch.arange(128, device='cuda', dtype=torch.float32)
    identity = torch.arange(batch * kv_heads, device='cuda', dtype=torch.float32).reshape(batch, 1, kv_heads, 1)
    key0 = ((d - 64) * .0005 + identity * .003).to(q.dtype)
    key1 = (-key0.float() * .75 + .01).to(q.dtype)
    value0 = (d * .0007 + (identity + 1) * .04).to(q.dtype)
    value1 = (-value0.float() * .6 + d * .0002).to(q.dtype)
    k = torch.cat((key0.expand(batch, 64, kv_heads, 128), key1), dim=1)
    v = torch.cat((value0.expand(batch, 64, kv_heads, 128), value1), dim=1)
    blocks = (sq + 63) // 64
    qb = torch.arange(blocks, device='cuda')[None, None, :]
    h = torch.arange(heads, device='cuda')[None, :, None]
    b = torch.arange(batch, device='cuda')[:, None, None]
    counts = ((qb + h + b) % 3).to(torch.int32) if variable else torch.full(
        (batch, heads, blocks), 2, device='cuda', dtype=torch.int32)
    one_tail = ((qb + h) % 2 != 0).expand(batch, heads, blocks)
    storage = torch.full((batch, heads, blocks, 5), -1000000, device='cuda', dtype=torch.int32)
    index = storage[..., 1::2]
    index[..., 0] = torch.where(counts == 1, one_tail.to(torch.int32), 0)
    index[..., 0].masked_fill_(counts == 0, -1000000)
    index[..., 1] = torch.where(counts == 2, 1, -1000000)
    count_storage = torch.empty(batch, heads, blocks * 2 + 1, device='cuda', dtype=torch.int32)
    strided_counts = count_storage[..., 1::2]
    strided_counts.copy_(counts)
    sizes = aiter.block_sizes_for(65, q.device) if with_sizes else None
    out, lse = aiter.bsa_attn_blk64_fwd_lse(
        q, k, v, index, 0 if variable else 2, sizes,
        strided_counts if variable else None)

    row_counts = counts.repeat_interleave(64, -1)[..., :sq].transpose(1, 2)
    row_tail = one_tail.repeat_interleave(64, -1)[..., :sq].transpose(1, 2)
    use0 = (row_counts == 2) | ((row_counts == 1) & ~row_tail)
    use1 = (row_counts == 2) | ((row_counts == 1) & row_tail)
    logits0 = (q.float() * key0.float()).sum(-1) * 128**-.5
    logits1 = (q.float() * key1.float()).sum(-1) * 128**-.5
    mass0 = torch.where(use0, logits0 + math.log(64), -float('inf'))
    mass1 = torch.where(use1, logits1, -float('inf'))
    logz = torch.logaddexp(mass0, mass1)
    if not with_sizes:
        logz = torch.logaddexp(logz, torch.where(use1, math.log(63), -float('inf')))
    w0 = torch.where(use0, (mass0 - logz).exp(), 0)
    w1 = torch.where(use1, (mass1 - logz).exp(), 0)
    expected = (w0[..., None] * value0.float() + w1[..., None] * value1.float()).to(q.dtype)
    torch.testing.assert_close(out, expected, atol=.008, rtol=.025)
    torch.testing.assert_close(lse, logz.transpose(1, 2), atol=.002, rtol=.002)

@pytest.mark.native
@pytest.mark.parametrize("sparsity", [0.5, 0.75])
@pytest.mark.parametrize("seqlen", [512, 1024])
def test_sparse_matches_oracle(sparsity, seqlen):
    """Random sparse indices must match the masked FP32 oracle."""
    torch.manual_seed(1)
    heads, batch = 2, 1
    q = torch.randn(batch, seqlen, heads, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)

    gk = (seqlen + BLOCK - 1) // BLOCK
    keep = max(1, math.ceil((1.0 - sparsity) * gk))
    index = random_sparse_index(batch, heads, seqlen, seqlen, keep, q.device)

    out = aiter.bsa_attn_blk64_fwd(
        q, k, v, index, keep,
        block_sizes=aiter.block_sizes_for(seqlen, q.device),
    )
    ref = sparse_reference(q, k, v, index, aiter.block_sizes_for(seqlen, q.device))
    assert_close(out, ref, f"sparse s={sparsity} S={seqlen}")

@pytest.mark.native
@pytest.mark.parametrize("seqlen", [63, 64, 65, 129, 4097])
def test_partial_tail_block(seqlen):
    """Non-multiple-of-64 sequences exercise block_sizes tail masking."""
    torch.manual_seed(2)
    heads, batch = 2, 1
    q = torch.randn(batch, seqlen, heads, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)

    index, num_blocks = dense_block_index(batch, heads, seqlen, seqlen, q.device)
    sizes = aiter.block_sizes_for(seqlen, q.device)
    out = aiter.bsa_attn_blk64_fwd(q, k, v, index, num_blocks, block_sizes=sizes)

    assert_close(out, dense_reference(q, k, v), f"tail S={seqlen}")
    assert_close(out, sparse_reference(q, k, v, index, sizes), f"tail-oracle S={seqlen}")

@pytest.mark.native
def test_per_row_block_nums():
    """q2k_block_nums with a zero-count row: O=0, LSE=-inf for that row."""
    torch.manual_seed(3)
    batch, seqlen, heads = 1, 512, 2
    q = torch.randn(batch, seqlen, heads, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)

    gk = (seqlen + BLOCK - 1) // BLOCK
    capacity = 4
    index = torch.zeros((batch, heads, (seqlen + BLOCK - 1) // BLOCK, capacity),
                        dtype=torch.int32, device=q.device)
    index[:] = torch.arange(capacity, device=q.device)
    nums = torch.full((batch, heads, (seqlen + BLOCK - 1) // BLOCK), capacity,
                      dtype=torch.int32, device=q.device)
    nums[0, 0, 0] = 0

    sizes = aiter.block_sizes_for(seqlen, q.device)
    out, lse = aiter.bsa_attn_blk64_fwd_lse(
        q, k, v, index, capacity, block_sizes=sizes, q2k_block_nums=nums,
    )

    assert torch.equal(out[0, 0, 0], torch.zeros_like(out[0, 0, 0])), "empty row must be 0"
    assert torch.isinf(lse[0, 0, 0]) and lse[0, 0, 0] < 0, "empty row LSE must be -inf"

    rest = out[0, BLOCK:, :]
    rest_ref = sparse_reference(
        q[:, BLOCK:], k, v, index[:, :, 1:], sizes
    )[0, :, :]
    assert_close(rest, rest_ref, "non-empty rows after zero-count row")

@pytest.mark.native
def test_lse_matches_torch():
    """Returned LSE must equal logsumexp of the selected-block scores."""
    torch.manual_seed(4)
    batch, seqlen, heads = 1, 256, 2
    q = torch.randn(batch, seqlen, heads, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)

    index, num_blocks = dense_block_index(batch, heads, seqlen, seqlen, q.device)
    out, lse = aiter.bsa_attn_blk64_fwd_lse(
        q, k, v, index, num_blocks,
        block_sizes=aiter.block_sizes_for(seqlen, q.device),
    )
    assert lse.shape == (batch, heads, seqlen) and lse.dtype == torch.float32

    scale = HEAD_DIM**-0.5
    kf = k.float().transpose(1, 2)
    qf = q.float().transpose(1, 2)
    want = torch.logsumexp(torch.matmul(qf, kf.transpose(-2, -1)) * scale, dim=-1)
    err = (lse - want).abs().max().item()
    assert err < 5e-2, f"LSE max abs err {err:.5f}"

@pytest.mark.native
def test_mqa_kv_head_broadcast():
    """Hkv=1 must broadcast K/V across the H query heads."""
    torch.manual_seed(5)
    batch, seqlen, heads = 1, 256, 4
    q = torch.randn(batch, seqlen, heads, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(batch, seqlen, 1, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)

    index, num_blocks = dense_block_index(batch, heads, seqlen, seqlen, q.device)
    out = aiter.bsa_attn_blk64_fwd(
        q, k, v, index, num_blocks,
        block_sizes=aiter.block_sizes_for(seqlen, q.device),
    )
    assert_close(out, dense_reference(q, k, v), "MQA")

@pytest.mark.native
def test_caller_out_buffer():
    """The out= buffer is written in place and returned."""
    torch.manual_seed(6)
    batch, seqlen, heads = 1, 128, 2
    q = torch.randn(batch, seqlen, heads, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    buf = torch.empty_like(q)

    index, num_blocks = dense_block_index(batch, heads, seqlen, seqlen, q.device)
    out = aiter.bsa_attn_blk64_fwd(
        q, k, v, index, num_blocks,
        block_sizes=aiter.block_sizes_for(seqlen, q.device), out=buf,
    )
    assert out.data_ptr() == buf.data_ptr(), "out= must be written in place"
    assert_close(out, dense_reference(q, k, v), "out-buffer")

@pytest.mark.parametrize(
    "case",
    ["fp16", "head_dim_64", "mismatched_v", "bad_index_rank"],
)
@pytest.mark.native
def test_rejects_unsupported_inputs(case):
    """Unsupported inputs must fail loudly, never silently fall back."""
    batch, seqlen, heads = 1, 128, 2
    q = torch.randn(batch, seqlen, heads, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    index, num_blocks = dense_block_index(batch, heads, seqlen, seqlen, q.device)

    if case == "fp16":
        q, k, v = q.half(), k.half(), v.half()
    elif case == "head_dim_64":
        q = torch.randn(batch, seqlen, heads, 64, device="cuda", dtype=torch.bfloat16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
    elif case == "mismatched_v":
        v = torch.randn(batch, seqlen + BLOCK, heads, HEAD_DIM,
                        device="cuda", dtype=torch.bfloat16)
    elif case == "bad_index_rank":
        index = index[0]

    with pytest.raises((RuntimeError, ValueError)):
        aiter.bsa_attn_blk64_fwd(q, k, v, index, num_blocks)

@pytest.mark.native
def test_arch_is_supported():
    """The operator must refuse rather than miscompute on an unbuilt arch."""
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    assert arch in ("gfx936", "gfx938"), f"test host is {arch}; expected a BSA target"

def _router_inputs(batch, seqlen, heads, seed):
    torch.manual_seed(seed)
    q = torch.randn(batch, seqlen, heads, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    return q, k

def _brute_force_scores(q, k, n_q, n_k, scale):
    """Unfused reference for ``SubBlockRouter.scores``.

    Pools sub-blocks with torch, builds the full ``[Gq*n_q, Gk*n_k]`` score
    matrix, and log-sum-exp's it in float64. Slow on purpose: it shares no
    code with the Triton path.

    The kernel folds ``scale * log2(e)`` into Q and works in the log2 domain,
    then converts back, so its result is the natural log of the summed
    sub-block mass. Reproducing that means summing in *natural* units -- an
    extra ``ln 2`` on top of ``logsumexp`` would inflate every score by
    ``(1 - ln 2) * ln(n_q * n_k)``.
    """
    b, s, h, d = q.shape
    sk = k.shape[1]
    sub_q, sub_k = BLOCK // n_q, BLOCK // n_k
    gq = (s + BLOCK - 1) // BLOCK
    gk = (sk + BLOCK - 1) // BLOCK
    sq_cells = (s + sub_q - 1) // sub_q
    sk_cells = (sk + sub_k - 1) // sub_k

    out = torch.empty(b, h, gq, gk, dtype=torch.float64, device=q.device)
    for bi in range(b):
        for hi in range(h):
            qf = q[bi, :, hi].to(torch.float64)
            kf = k[bi, :, hi].to(torch.float64)
            qp = torch.zeros(sq_cells, d, dtype=torch.float64, device=q.device)
            kp = torch.zeros(sk_cells, d, dtype=torch.float64, device=q.device)
            for i in range(sq_cells):
                chunk = qf[i * sub_q:(i + 1) * sub_q]
                qp[i] = chunk.sum(0) / chunk.shape[0]
            for j in range(sk_cells):
                chunk = kf[j * sub_k:(j + 1) * sub_k]
                kp[j] = chunk.sum(0) / chunk.shape[0]

            raw = (qp @ kp.T) * scale
            padded = torch.full((gq * n_q, gk * n_k), float("-inf"),
                                dtype=torch.float64, device=q.device)
            padded[:sq_cells, :sk_cells] = raw
            out[bi, hi] = torch.logsumexp(
                padded.view(gq, n_q, gk, n_k).permute(0, 2, 1, 3).reshape(gq, gk, n_q * n_k),
                dim=-1,
            )
    return out

@pytest.mark.router
def test_snap_up_to_8():
    """The budget rounds up to the kernel's 8-block billing granularity, capped."""
    assert _snap_up_to_8(1, 100) == 8
    assert _snap_up_to_8(8, 100) == 8
    assert _snap_up_to_8(9, 100) == 16
    assert _snap_up_to_8(148, 590) == 152
    assert _snap_up_to_8(590, 590) == 590
    assert _snap_up_to_8(0, 10) == 8

@pytest.mark.router
def test_routing_plan_density():
    """density is the retained fraction the plan actually buys."""
    index = torch.zeros(1, 1, 1, 16, dtype=torch.int32)
    plan = RoutingPlan(index=index, topk=16, num_blocks=64)
    assert plan.density == 0.25
    assert plan.index is index

@pytest.mark.router
@pytest.mark.parametrize("seqlen", [1024, 4096])
@pytest.mark.parametrize("n", [1, 4])
def test_router_scores_match_torch(seqlen, n):
    """Fused pool+GEMM+LSE must match an unfused float64 computation."""
    heads, batch = 2, 1
    q, k = _router_inputs(batch, seqlen, heads, seed=11)
    scale = HEAD_DIM**-0.5
    router = SubBlockRouter(n_q=n, n_k=n)

    got = router.scores(q, k, scale)
    want = _brute_force_scores(q, k, n, n, scale)
    err = (got.double() - want).abs().max().item()
    assert err < 0.15, f"score max abs err {err:.5f}"

@pytest.mark.router
@pytest.mark.parametrize("budget", [8, 16, 32])
def test_fused_topk_matches_torch_topk(budget):
    """Selected set must match ``torch.topk`` apart from threshold ties."""
    torch.manual_seed(21)
    rows, G = 64, 512
    scores = torch.randn(rows, G, device="cuda", dtype=torch.float32)
    got = fused_topk(scores, budget)

    assert got.shape == (rows, budget) and got.dtype == torch.int32
    assert (got[:, 1:] >= got[:, :-1]).all(), "index rows must be ascending"

    want = torch.topk(scores, budget, dim=-1).values.min(dim=-1).values
    got_min = scores.gather(1, got.long()).min(dim=-1).values
    assert (got_min >= want - 1e-5).all(), "an unselected block scored above the cut"

@pytest.mark.router
@pytest.mark.parametrize("sparsity", [0.0, 0.5, 0.9])
def test_route_index_shape_and_budget(sparsity):
    """route() honours the budget, the index contract and the tail placement."""
    heads, batch, seqlen = 2, 1, 2048
    q, k = _router_inputs(batch, seqlen, heads, seed=31)
    router = SubBlockRouter(n_q=4, n_k=4)

    plan = router.route(q, k, sparsity=sparsity, softmax_scale=HEAD_DIM**-0.5)
    gk = (seqlen + BLOCK - 1) // BLOCK
    gq = (seqlen + BLOCK - 1) // BLOCK

    assert plan.num_blocks == gk
    assert plan.topk == _snap_up_to_8(max(1, math.ceil((1.0 - sparsity) * gk)), gk)
    assert plan.topk % 8 == 0 or plan.topk == gk
    assert plan.index.shape == (batch, heads, gq, plan.topk)
    assert plan.index.dtype == torch.int32
    assert (plan.index >= 0).all() and (plan.index < gk).all()
    assert (plan.index[:, :, :, 1:] >= plan.index[:, :, :, :-1]).all()

@pytest.mark.router
def test_router_partial_tail_lands_last():
    """A non-multiple-of-64 key length puts the partial block in the last slot."""
    heads, batch, seqlen = 2, 1, 2048 + 37
    q, k = _router_inputs(batch, seqlen, heads, seed=41)
    gk = (seqlen + BLOCK - 1) // BLOCK

    plan = SubBlockRouter().route(q, k, sparsity=0.5, softmax_scale=HEAD_DIM**-0.5)
    rows = plan.index.reshape(-1, plan.topk)
    holds_tail = (rows == gk - 1).any(dim=1)
    assert (rows[holds_tail, -1] == gk - 1).all()

def test_sbsa_rejects_zero_sparsity():
    """sparsity=0 means dense; the operator must refuse rather than run slow.

    A full-block BSA pass is 1.1-1.5x slower than a dense kernel on gfx938, so
    the API rejects it instead of silently taking the expensive path.
    """
    q, k = _router_inputs(1, 1024, 2, seed=51)
    v = torch.randn_like(k)

    with pytest.raises(ValueError) as err:
        aiter.subblock_sparse_attention(q, k, v, sparsity=0.0)
    message = str(err.value)
    assert "dense" in message, f"error must point at dense attention: {message}"
    assert "sparsity" in message

@pytest.mark.parametrize("sparsity", [0.5, 0.75])
def test_sbsa_budget_covers_all_blocks(sparsity):
    """The sharpest end-to-end check: at a small sparsity every kept block
    still covers the sequence, so routing + operator must land on dense.

    S=512 is 8 key blocks, and the budget snaps up to 8 -- so the sparse path
    is exercised with a full selection from a non-trivial index tensor.
    """
    q, k = _router_inputs(1, 512, 2, seed=61)
    v = torch.randn_like(k)

    gk = (q.shape[1] + BLOCK - 1) // BLOCK
    plan = SubBlockRouter().route(q, k, sparsity=sparsity, softmax_scale=HEAD_DIM**-0.5)
    assert plan.topk == gk, "test premise: the budget covers every block"

    out = aiter.subblock_sparse_attention(q, k, v, sparsity=sparsity)
    assert_close(out, dense_reference(q, k, v), f"sbsa full-budget s={sparsity}")

def test_sbsa_sparse_matches_oracle():
    """A real sparsity: the routed output must match the masked FP32 oracle."""
    heads, batch, seqlen = 2, 1, 1024
    q, k = _router_inputs(batch, seqlen, heads, seed=71)
    v = torch.randn_like(k)
    sparsity = 0.5

    plan = SubBlockRouter().route(q, k, sparsity=sparsity, softmax_scale=HEAD_DIM**-0.5)
    out = aiter.subblock_sparse_attention(q, k, v, sparsity=sparsity)
    ref = sparse_reference(
        q, k, v, plan.index, aiter.block_sizes_for(seqlen, q.device)
    )
    assert_close(out, ref, f"sbsa routed s={sparsity}")

def test_sbsa_explicit_scale():
    """A caller-supplied softmax_scale must reach both the router and the kernel."""
    from aiter.ops.triton.subblock_sparse import SubBlockRouter

    heads, seqlen = 2, 1024
    q, k = _router_inputs(1, seqlen, heads, seed=81)
    v = torch.randn_like(k)
    scale = 0.05
    sparsity = 0.5

    plan = SubBlockRouter().route(q, k, sparsity=sparsity, softmax_scale=scale)
    out = aiter.subblock_sparse_attention(q, k, v, sparsity=sparsity, softmax_scale=scale)
    ref = sparse_reference(
        q, k, v, plan.index, aiter.block_sizes_for(seqlen, q.device), scale=scale
    )
    assert_close(out, ref, "sbsa explicit scale")

@pytest.mark.parametrize("lengths", [(0, 300, 512), (256, 64), (100, 100, 100)])
def test_sbsa_varlen(lengths):
    """Each packed document must equal that document run on its own."""
    heads = 2
    cuts = [0]
    for length in lengths:
        cuts.append(cuts[-1] + length)
    total = cuts[-1]

    torch.manual_seed(91)
    q = torch.randn(total, heads, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    cu_seqlens = torch.tensor(cuts, dtype=torch.int32, device=q.device)

    sparsity = 0.5
    out = aiter.subblock_sparse_attention_varlen(
        q, k, v, cu_seqlens, max(lengths), sparsity=sparsity,
        cu_seqlens_host=tuple(cuts),
    )
    assert out.shape == q.shape

    for (start, stop), length in zip(zip(cuts[:-1], cuts[1:]), lengths):
        if length == 0:
            continue
        doc = aiter.subblock_sparse_attention(
            q[start:stop].unsqueeze(0), k[start:stop].unsqueeze(0),
            v[start:stop].unsqueeze(0), sparsity=sparsity,
        )[0]
        assert_close(out[start:stop], doc, f"varlen doc {start}:{stop}")

@pytest.mark.parametrize(
    "case", ["sparsity_one", "sparsity_neg", "bad_n_q", "fp16", "head_dim_64",
             "causal_shape"],
)
def test_sbsa_rejects_bad_options(case):
    """The per-call entry points must fail loudly, never fall back."""
    q, k = _router_inputs(1, 256, 2, seed=101)
    v = torch.randn_like(k)

    kwargs = {"sparsity": 0.5}
    if case == "sparsity_one":
        kwargs["sparsity"] = 1.0
    elif case == "sparsity_neg":
        kwargs["sparsity"] = -0.1
    elif case == "bad_n_q":
        kwargs["n_q"] = 3
    elif case == "fp16":
        q, k, v = q.half(), k.half(), v.half()
    elif case == "head_dim_64":
        q = torch.randn(1, 256, 2, 64, device="cuda", dtype=torch.bfloat16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
    elif case == "causal_shape":
        q = q[:, :128]
        k = torch.randn(1, 256, 3, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        v = torch.randn_like(k)

    with pytest.raises((RuntimeError, ValueError)):
        aiter.subblock_sparse_attention(q, k, v, **kwargs)
