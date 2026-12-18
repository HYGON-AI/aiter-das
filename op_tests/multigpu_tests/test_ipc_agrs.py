# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""2-GPU correctness, HIP Graph replay, and RCCL A/B benchmark for `aiter.ops.ipc_agrs`."""

from __future__ import annotations

import os
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _worker(rank: int, port: int, run_bench: bool):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=2)
    cpu_group = dist.new_group(backend="gloo")

    from aiter.ops.ipc_agrs import IpcAgRs2Gpu

    comm = IpcAgRs2Gpu(rank, cpu_group, region_bytes=4 * 1024 * 1024, nblocks=32)
    dev = torch.device(f"cuda:{rank}")
    H = 2048

    try:
        # 1. Equal & unequal sizes AllGatherv (3 tensors) + ReduceScatterv
        for s0, s1 in [(2, 2), (8, 8), (10, 22), (40, 40), (64, 64)]:
            m_local = s0 if rank == 0 else s1
            m_total = s0 + s1
            torch.manual_seed(100 + rank + s0)
            x = torch.randn((m_local, H), dtype=torch.bfloat16, device=dev)
            tw = torch.randn((m_local, 8), dtype=torch.float32, device=dev)
            ti = torch.randint(0, 256, (m_local, 8), dtype=torch.int32, device=dev)

            # Reference via gloo/cpu concat for arbitrary (s0, s1)
            xs_cpu = [None, None]
            tws_cpu = [None, None]
            tis_cpu = [None, None]
            dist.all_gather_object(xs_cpu, x.cpu(), group=cpu_group)
            dist.all_gather_object(tws_cpu, tw.cpu(), group=cpu_group)
            dist.all_gather_object(tis_cpu, ti.cpu(), group=cpu_group)
            x_ref = torch.cat(xs_cpu, dim=0).to(dev)
            tw_ref = torch.cat(tws_cpu, dim=0).to(dev)
            ti_ref = torch.cat(tis_cpu, dim=0).to(dev)

            x_out = torch.empty((m_total, H), dtype=torch.bfloat16, device=dev)
            tw_out = torch.empty((m_total, 8), dtype=torch.float32, device=dev)
            ti_out = torch.empty((m_total, 8), dtype=torch.int32, device=dev)
            comm.all_gather([x, tw, ti], [x_out, tw_out, ti_out], (s0, s1))
            torch.cuda.synchronize()
            assert torch.equal(x_out, x_ref), f"AG x mismatch for {(s0, s1)}"
            assert torch.equal(tw_out, tw_ref), f"AG tw mismatch for {(s0, s1)}"
            assert torch.equal(ti_out, ti_ref), f"AG ti mismatch for {(s0, s1)}"

            # ReduceScatterv
            rs_in = torch.randn((m_total, H), dtype=torch.bfloat16, device=dev) * 0.5
            rs_ins = [None, None]
            dist.all_gather_object(rs_ins, rs_in.cpu().float(), group=cpu_group)
            rs_sum = (rs_ins[0] + rs_ins[1]).to(torch.bfloat16)
            rs_ref = (rs_sum[:s0] if rank == 0 else rs_sum[s0:]).to(dev)
            rs_out = torch.empty((m_local, H), dtype=torch.bfloat16, device=dev)
            comm.reduce_scatter(rs_in, rs_out, (s0, s1))
            torch.cuda.synchronize()
            err = (rs_out.float() - rs_ref.float()).abs().max().item()
            assert err <= 0.03, f"RS err={err} for {(s0, s1)}"

        # 2. Fused masked_moe_sum + IPC ReduceScatter (with NaN-poisoned remote slots!)
        s0, s1, top_k, E = 16, 24, 8, 256
        m_local = s0 if rank == 0 else s1
        m_total = s0 + s1
        emap = torch.full((E,), -1, dtype=torch.int32, device=dev)
        if rank == 0:
            emap[:128] = torch.arange(128, dtype=torch.int32, device=dev)
        else:
            emap[128:] = torch.arange(128, dtype=torch.int32, device=dev)

        torch.manual_seed(777)  # identical topk_ids on both ranks
        topk_ids = torch.randint(0, E, (m_total, top_k), dtype=torch.int32, device=dev)
        torch.manual_seed(888 + rank)
        sec = torch.randn((m_total, top_k, H), dtype=torch.bfloat16, device=dev) * 0.25
        # Poison remote slots with NaN to verify zero NaN leakage
        is_local = emap[topk_ids] >= 0
        sec_clean = torch.where(is_local.unsqueeze(-1), sec, torch.zeros_like(sec))
        sec_poison = torch.where(
            is_local.unsqueeze(-1),
            sec,
            torch.full_like(sec, float("nan")),
        )
        local_sum = sec_clean.float().sum(dim=1).to(torch.bfloat16)
        sums_cpu = [None, None]
        dist.all_gather_object(sums_cpu, local_sum.cpu().float(), group=cpu_group)
        ref_fused = ((sums_cpu[0] + sums_cpu[1]).to(torch.bfloat16))[
            :s0 if rank == 0 else m_total
        ]
        if rank == 1:
            ref_fused = ref_fused[s0:]
        ref_fused = ref_fused.to(dev)

        out_fused = torch.empty((m_local, H), dtype=torch.bfloat16, device=dev)
        comm.masked_moe_sum_reduce_scatter(
            sec_poison, topk_ids, emap, out_fused, (s0, s1), E
        )
        torch.cuda.synchronize()
        assert not torch.isnan(out_fused).any(), "NaN leaked in masked_moe_sum_reduce_scatter!"
        assert (out_fused.float() - ref_fused.float()).abs().max().item() <= 0.05

        # 3. Fused per_token_quant_int8 + IPC AllGather
        torch.manual_seed(999 + rank)
        in_bf16 = torch.randn((m_local, H), dtype=torch.bfloat16, device=dev) * 0.5
        in_w = torch.randn((m_local, top_k), dtype=torch.float32, device=dev)
        in_ids = torch.randint(0, E, (m_local, top_k), dtype=torch.int32, device=dev)
        out_q = torch.empty((m_total, H), dtype=torch.int8, device=dev)
        out_s = torch.empty((m_total, 1), dtype=torch.float32, device=dev)
        out_w = torch.empty((m_total, top_k), dtype=torch.float32, device=dev)
        out_ids = torch.empty((m_total, top_k), dtype=torch.int32, device=dev)
        comm.quant_all_gather(
            in_bf16, in_w, in_ids, out_q, out_s, out_w, out_ids, (s0, s1)
        )
        torch.cuda.synchronize()

        bfs_cpu = [None, None]
        dist.all_gather_object(bfs_cpu, in_bf16.cpu(), group=cpu_group)
        all_bf = torch.cat(bfs_cpu, dim=0).float()
        ref_s = (all_bf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-12)
        ref_q = torch.clamp(torch.round(all_bf / ref_s), -127, 127).to(torch.int8)
        assert (out_s.cpu() - ref_s).abs().max().item() < 1e-5
        assert (out_q.cpu().int() - ref_q.int()).abs().max().item() <= 1

        # 4. 50x CUDA/HIP Graph replay (43x AG + RS per replay)
        m_g = 40
        gx = torch.randn((m_g, H), dtype=torch.bfloat16, device=dev)
        gtw = torch.randn((m_g, 8), dtype=torch.float32, device=dev)
        gti = torch.randint(0, 256, (m_g, 8), dtype=torch.int32, device=dev)
        gx_o = torch.empty((2 * m_g, H), dtype=torch.bfloat16, device=dev)
        gtw_o = torch.empty((2 * m_g, 8), dtype=torch.float32, device=dev)
        gti_o = torch.empty((2 * m_g, 8), dtype=torch.int32, device=dev)
        grs_in = torch.randn((2 * m_g, H), dtype=torch.bfloat16, device=dev) * 0.5
        grs_o = torch.empty((m_g, H), dtype=torch.bfloat16, device=dev)

        for _ in range(3):
            comm.all_gather([gx, gtw, gti], [gx_o, gtw_o, gti_o], (m_g, m_g))
            comm.reduce_scatter(grs_in, grs_o, (m_g, m_g))
        torch.cuda.synchronize()
        exp_x = gx_o.clone()
        exp_rs = grs_o.clone()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(43):
                comm.all_gather([gx, gtw, gti], [gx_o, gtw_o, gti_o], (m_g, m_g))
                comm.reduce_scatter(grs_in, grs_o, (m_g, m_g))
        torch.cuda.synchronize()
        for _ in range(50):
            gx_o.zero_()
            grs_o.zero_()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(gx_o, exp_x)
            assert torch.equal(grs_o, exp_rs)

        if rank == 0:
            print("[PASS] 2-GPU IPC AG/RS (equal & unequal, masked_moe_sum+RS, quant+AG, 50x43 Graph bit-exact)")

        if run_bench:
            def _bench_graph(fn, reps=43, iters=50):
                for _ in range(3):
                    fn()
                torch.cuda.synchronize()
                dist.barrier(group=cpu_group)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    for _ in range(reps):
                        fn()
                torch.cuda.synchronize()
                for _ in range(5):
                    g.replay()
                torch.cuda.synchronize()
                ts = []
                for _ in range(iters):
                    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s.record()
                    g.replay()
                    e.record()
                    torch.cuda.synchronize()
                    ts.append(s.elapsed_time(e) * 1000.0 / reps)
                ts.sort()
                return ts[len(ts) // 2]

            for m_b in (8, 40):
                bx = torch.randn((m_b, H), dtype=torch.bfloat16, device=dev)
                btw = torch.randn((m_b, 8), dtype=torch.float32, device=dev)
                bti = torch.randint(0, 256, (m_b, 8), dtype=torch.int32, device=dev)
                bx_o = torch.empty((2 * m_b, H), dtype=torch.bfloat16, device=dev)
                btw_o = torch.empty((2 * m_b, 8), dtype=torch.float32, device=dev)
                bti_o = torch.empty((2 * m_b, 8), dtype=torch.int32, device=dev)
                brs_in = torch.randn((2 * m_b, H), dtype=torch.bfloat16, device=dev)
                brs_o = torch.empty((m_b, H), dtype=torch.bfloat16, device=dev)

                t_ipc_ag = _bench_graph(lambda: comm.all_gather([bx, btw, bti], [bx_o, btw_o, bti_o], (m_b, m_b)))
                t_ipc_rs = _bench_graph(lambda: comm.reduce_scatter(brs_in, brs_o, (m_b, m_b)))
                t_nccl_ag = _bench_graph(lambda: (
                    dist.all_gather_into_tensor(bx_o, bx),
                    dist.all_gather_into_tensor(btw_o, btw),
                    dist.all_gather_into_tensor(bti_o, bti),
                ))
                t_nccl_rs = _bench_graph(lambda: dist.reduce_scatter_tensor(brs_o, brs_in))
                if rank == 0:
                    print(
                        f"[BENCH] M_local={m_b:2d}: "
                        f"AG(3T) NCCL={t_nccl_ag:6.2f} us vs IPC={t_ipc_ag:5.2f} us ({t_nccl_ag/t_ipc_ag:.2f}x) | "
                        f"RS NCCL={t_nccl_rs:6.2f} us vs IPC={t_ipc_rs:5.2f} us ({t_nccl_rs/t_ipc_rs:.2f}x)"
                    )
    finally:
        dist.barrier(group=cpu_group)
        comm.close()
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires >= 2 GPUs")
def test_ipc_agrs_2gpu():
    mp.spawn(_worker, args=(29731, False), nprocs=2, join=True)


if __name__ == "__main__":
    mp.spawn(_worker, args=(29732, True), nprocs=2, join=True)
