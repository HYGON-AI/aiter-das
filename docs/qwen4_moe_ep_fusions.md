<!-- SPDX-License-Identifier: MIT -->
<!-- Copyright (c) 2026 Hygon Information Technology Co., Ltd. -->
# MoE / EP 五大纯 HIP 融合算子说明

本文档说明面向稀疏 MoE 与 Expert Parallel（EP）推理链路的 5 个纯 HIP 独立 JIT 模块，均完全兼容 CUDA/HIP Graph，覆盖路由、排序、激活量化、共享专家与 Masked 归约五个热路径环节。

## 1. 算子与入口总览

| # | JIT 模块 | Python 入口 | 作用 | 单测文件 |
| :-: | :--- | :--- | :--- | :--- |
| 1 | `module_moe_router_topk` | `aiter.ops.moe_op.fused_bf16_topk_softmax`<br>`aiter.ops.moe_op.fused_moe_router_topk` | Direct-BF16 Wave64 融合路由与 Top-8 Softmax（零 `.float()` 落盘） | `op_tests/test_moe_router_topk.py` |
| 2 | `module_moe_shared_expert_gated` | `aiter.ops.moe_op.fused_silu_mul_bf16`<br>`aiter.ops.moe_op.fused_expert_gate_scale_add`<br>`aiter.ops.moe_op.fused_moe_shared_expert_gated` | Shared Expert 激活 + Sigmoid Gate + Routed-Add 单核融合（支持原地累加） | `op_tests/test_moe_shared_expert_gated.py` |
| 3 | `module_moe_map_sort` | `aiter.ops.moe_sorting.moe_map_and_sort_fwd` | 单 CTA 融合 EP `expert_map` 映射 + 计数器清零 + MoE 排序 | `op_tests/test_moe_map_sort.py` |
| 4 | `module_masked_moe_sum` | `aiter.ops.moe_op.masked_moe_sum` | 跳过远端与无效 EP 路由槽的 Masked MoE Reduce（允许 `torch.empty` 未清零输入） | `op_tests/test_masked_moe_sum.py` |
| 5 | `module_moe_act_quant_int8` | `aiter.ops.activation.fused_silu_mul_per_token_quant_int8` | 16B `uint4` 向量化融合 SwiGLU 激活 + per-token INT8 量化 | `op_tests/test_moe_act_quant_int8.py` |

---

## 2. 各算子契约与实测基线（`gfx936`）

### 2.1 `fused_bf16_topk_softmax` / `fused_moe_router_topk`
- **契约**：`logits_bf16 [T, 256]`（或 `hidden [T, H]` + `weight [256, H]`），`top_k=8`，返回 `(topk_weights[T, K] fp32, topk_ids[T, K] i32)`。
- **核心设计**：64 线程 × `bf16x4` = 256 专家单遍加载，零 LDS、零 FP32 中间张量，寄存器内完成 Top-8 选取与 softmax/renorm。
- **精度与性能**：40 层 × `T=32` 路由差异 `0 / 1280`（100% 一致），50 轮 Graph bit-exact；TopK-Only 提速 **1.13×–1.34×**（`T=32..256`: `9.05–9.09 µs`），Full Router+TopK 提速 **1.09×–1.21×**。

### 2.2 `fused_expert_gate_scale_add` / `fused_silu_mul_bf16` / `fused_moe_shared_expert_gated`
- **契约**：`mlp_out [T, H]`、`x [T, H]`、`w_eg [1, H]`、`routed_out [T, H]`（可选，支持 `out is routed_out` 原地累加），BF16。
- **核心设计**：128-bit `bf16x8` 向量化单核融合 `dot(x, w_eg) -> sigmoid -> mlp * g + routed_out`，消除 4 次 kernel launch 与中间 `[T, H]` 读写。
- **精度与性能**：`cos_sim > 0.9999`，50 轮 Graph bit-exact；W8A8 尾部 `fused_expert_gate_scale_add` 实测 **2.67–3.99 µs**，相对基线提速 **4.31×–5.55×**；完整 BF16 Shared Expert 提速 **1.27×–1.73×**。

### 2.3 `moe_map_and_sort_fwd`
- **契约**：`topk_ids [M, K]`（`int32/int64`）、`topk_weights [M, K]`（`fp32`）、可选 `expert_map [E_global]`（`int32`），`E_global <= 256`、`E_local <= 256`，推荐中小 batch 快路径（EP2 `M <= 192`、TP1 `M <= 64`）。
- **核心设计**：单 CTA（256 线程 / 4 Wave64）在 LDS 内一次完成 `expert_map` 查表、局部专家直方图、`block_m` 对齐前缀和、padding 填充与路由 scatter。
- **精度与性能**：与两步法分桶精确一致（`max_abs = 0.0`），50 轮 Graph 一致；EP2 `M=4..192` 提速 **2.33×–5.33×**（`5.83–12.94 µs`），TP1 `M=4..64` 提速 **1.02×–3.07×**。

### 2.4 `masked_moe_sum`
- **契约**：`second [M, top_k, H]`（BF16/FP16，允许 `torch.empty` 未初始化）、`topk_ids [M, top_k]`（`int32/int64`）、`expert_map [E_global]`（可选）、`out [M, H]`，要求 `H % 8 == 0`。
- **核心设计**：`uint4` 128-bit 向量化访存，跳过远端/非法专家槽位，省去 GEMM2 前的 `torch.zeros` memset 与 EP2 下约 50% 无效 HBM 读。
- **精度与性能**：远端/非法槽全填 `NaN` 仍与 `torch.zeros + moe_sum` **100% 逐位一致**，零 NaN 泄漏；`M=64..512` 相对 `Zero+Sum` 提速 **1.12×–2.49×**（`M=512`: `35.94 → 14.42 µs`）。

### 2.5 `fused_silu_mul_per_token_quant_int8`
- **契约**：`input [rows, 2 * inter]`（BF16，前 `inter` 为 gate，后 `inter` 为 up），输出 `out_q [rows, inter]`（INT8）与 `out_scale [rows, 1]`（FP32，`amax / 127.0`，`amax == 0` 取 `1.0`）。
- **核心设计**：16B `uint4` 单趟读入 + 严格在 BF16 网格取 `amax` + 8B `int64` 写出 INT8；支持 `inter=256/512/1024/2048` 向量化快路径与任意宽度通用兜底。
- **精度与性能**：`scale_diff < 1e-6`、`q_diff <= 1`、反量化误差 `<= 1.0 LSB`，50 轮 Graph bit-exact；`rows=320..25600` 提速 **1.54×–1.78×**（`rows=25600`: `143.02 → 91.77 µs`）。

---

## 3. 一键回归测试

```bash
pytest -q \
  op_tests/test_moe_router_topk.py \
  op_tests/test_moe_shared_expert_gated.py \
  op_tests/test_moe_map_sort.py \
  op_tests/test_masked_moe_sum.py \
  op_tests/test_moe_act_quant_int8.py
```
