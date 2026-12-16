<!-- SPDX-License-Identifier: MIT -->
<!-- Copyright (c) 2026 Hygon Information Technology Co., Ltd. -->
# 2-GPU HSW P2P IPC AllGatherv / ReduceScatterv（`module_ipc_agrs`）

`aiter.ops.ipc_agrs` 提供面向机内 2 卡 1-hop HSW 互联（`gfx936`）的纯 HIP P2P IPC 变长通信算子（独立 JIT 模块 `module_ipc_agrs`，`prefer_hipcc: true`），填补了现有 `custom_all_gather` / `custom_reduce_scatter` 不支持变长 `sizes` 与多张量打包、而 `all_gatherv` / `reduce_scatterv` 仅走 RCCL 的空白。

## 1. 核心特性与公开 API

- **双缓冲 + 单次握手**：基于 `hipExtMallocWithFlags(..., hipDeviceMallocUncached)` 分配 uncached IPC 缓冲，使用 per-block 单调调用计数器与双缓冲槽位（`slot = call & 1`），每次调用仅需一次 system-scope release/acquire 信号，100% 兼容 CUDA/HIP Graph 捕获与无限次重放。
- **128-bit `uint4` 合并 P2P 推送**：自动检查 16B 对齐走 `uint4` 快路径，非 16B 对齐回退 4B `uint32`。

| 入口 | 作用 |
|---|---|
| `IpcAgRs2Gpu(rank, cpu_group, region_bytes=4<<20, nblocks=32)` | 自包含 2 卡 IPC 通信器，负责 uncached IPC 缓冲分配、handle 交换与释放 |
| `comm.all_gather(inputs, outputs, sizes=(s0, s1))` | 单次 kernel launch 打包 1..4 个 Tensor 沿 `dim=0` 变长 AllGatherv |
| `comm.reduce_scatter(input, output, sizes=(s0, s1))` | 沿 `dim=0` 的 BF16 变长 ReduceScatterv（`H % 8 == 0`） |
| `comm.masked_moe_sum_reduce_scatter(second, topk_ids, expert_map, output, sizes, global_num_experts)` | 融合 `masked_moe_sum` + 2 卡 IPC BF16 ReduceScatterv（允许 `second` 未清零，零 NaN 泄漏，`H=2048`） |
| `comm.quant_all_gather(in_bf16, in_w, in_ids, out_q, out_scale, out_w, out_ids, sizes)` | 融合 `per_token_quant_int8` + 2 卡 IPC AllGatherv（`H=2048`） |

## 2. 约束与边界

- 仅适用于同机 2 卡且支持 P2P IPC 访问的 GPU 拓扑（`rank ∈ {0, 1}`）；
- `all_gather` 要求每个 Tensor 的每行字节数为 4 的倍数（16 的倍数走 `uint4` 快路径），总字节数不超过 `region_bytes`；
- `reduce_scatter` 要求 BF16、2D contiguous、`H % 8 == 0`；
- `masked_moe_sum_reduce_scatter` 与 `quant_all_gather` 专化于 `H = 2048`（`top_k <= 32`）。

## 3. 实测性能基线（`gfx936`, HCU 4/5 双卡, GPU Graph 43 轮均摊）

| 负载（`H=2048`, `top_k=8`） | `M_local` | RCCL (µs) | **`ipc_agrs` (µs)** | 加速比 |
|---|---:|---:|---:|---:|
| 3-Tensor AllGather（`hidden + topk_w + topk_ids`） | 8 | 33.11 | **10.78** | **3.07×** |
| 3-Tensor AllGather（`hidden + topk_w + topk_ids`） | 40 | 37.16 | **12.90** | **2.88×** |
| BF16 ReduceScatter | 8 | 12.10 | **7.84** | **1.54×** |
| BF16 ReduceScatter | 40 | 16.79 | **10.41** | **1.61×** |

## 4. 验证与代码索引

- 实现：`csrc/kernels/ipc_agrs.h`、`csrc/kernels/ipc_agrs.cu`、`csrc/pybind/ipc_agrs_pybind.cpp`
- 注册与封装：`aiter/jit/optCompilerConfig.json`（`module_ipc_agrs`）、`aiter/ops/ipc_agrs.py`
- 双卡测试与基准：`HIP_VISIBLE_DEVICES=4,5 python3 op_tests/multigpu_tests/test_ipc_agrs.py`（或 `pytest -q op_tests/multigpu_tests/test_ipc_agrs.py`）
