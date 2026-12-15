<!-- SPDX-License-Identifier: MIT -->
<!-- Copyright (c) 2026 Hygon Information Technology Co., Ltd. -->
# Skinny BF16 LM Head 与融合 Argmax（`module_skinny_lm_head`）

`aiter.ops.skinny_lm_head` 提供面向大词表、窄 batch（`M = 1..80`，`N = 124160 / 248320`，`K = 2048`）Decode 场景的纯 HIP `BK=128` MMAC BF16 GEMM 及零 logits HBM 写回的融合 Argmax 算子，独立编译为 JIT 模块 `module_skinny_lm_head`（`prefer_hipcc: true`）。

- **`skinny_bf16_gemm`**：单遍权重扫描（`BM ∈ {16, 32, 48, 64, 80}` × `BN ∈ {64, 128}`），消除 `hipBLASLt` 在 `N=248320` 窄 `M`（`M = 20, 40, 48, 64, 80`）处的 2×/3× 权重重读性能断崖。
- **`skinny_bf16_gemm_argmax`**：面向 MTP draft（`get_top_tokens`），在寄存器内持久 strided 归约 `N` 维并按 BF16 舍入语义求最大值，**零 `[M, N]` logits 显存写回**，支持 TP 分片 `valid_n` 与 `vocab_start` 偏移。

## 1. 公开 API

| API | 作用 |
|---|---|
| `skinny_bf16_gemm(x, weight, out=None, variant=0) -> Tensor` | 计算 `out = x @ weight.T`（BF16），`variant=0` 自动按 `(M, N)` 选 tile |
| `skinny_bf16_gemm_argmax(x, weight, valid_n=None, vocab_start=0, variant=0, grid_g=0, ...) -> tuple[Tensor, Tensor]` | 融合计算 `(max_val[M], argmax_idx[M])`（FP32 / INT64），支持外部预分配 workspace 以兼容 HIP Graph |
| `select_skinny_gemm_variant(m, n) -> int` | 返回 `gfx936` 推荐 GEMM tile 编号（`1..10`） |
| `select_skinny_argmax_cfg(m, n) -> tuple[int, int]` | 返回 `gfx936` 推荐 Argmax `(variant, grid_g)` |

## 2. 输入与布局契约

- `x`：CUDA/HIP `bfloat16`，形状 `[..., K]`，要求 `K > 0` 且 `K % 128 == 0`（内部自动 reshape 为 2D contiguous）。
- `weight`：CUDA/HIP `bfloat16`，形状 `[N, K]`（行主序，无转置开销）。
- `valid_n`：`0 < valid_n <= N`，用于词表 padding 截断；`vocab_start`（`int64`）叠加到最终全局 token id。
- `part_vals` / `part_idxs`（可选）：形状 `[M, grid_g]`，`float32` / `int32`，传入预分配张量时 100% 兼容 CUDA/HIP Graph 捕获与回放。
- 架构支持：`gfx936` / `gfx928`（`__builtin_amdgcn_mmac_f32_16x16x16bf16`）与 `gfx938`（`__builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts`）。

## 3. 快速开始

```python
import torch
from aiter.ops.skinny_lm_head import skinny_bf16_gemm, skinny_bf16_gemm_argmax

x = torch.randn(40, 2048, device="cuda", dtype=torch.bfloat16)
w = torch.randn(248320, 2048, device="cuda", dtype=torch.bfloat16)

logits = skinny_bf16_gemm(x, w)                       # [40, 248320] bf16
vals, token_ids = skinny_bf16_gemm_argmax(x, w)       # ([40] fp32, [40] int64)
```

## 4. 实测性能基线（`gfx936`, HCU 4 锁频, GPU Graph 内, `K=2048`）

| 场景 | `N` | `M` | `hipBLASLt` (µs) | **`aiter` (µs)** | 加速比 |
|---|---:|---:|---:|---:|---:|
| GEMM | 124160 | 1 / 16 / 32 / 48 | 590.6 / 599.1 / 606.5 / 610.5 | **423.6 / 439.1 / 458.6 / 487.9** | **1.25×–1.39×** |
| GEMM | 248320 | 20 / 40 / 48 / 64 / 80 | 1648.9 / 1700.4 / 1702.5 / 1705.2 / 2552.5 | **895.7 / 945.2 / 966.2 / 1494.1 / 1748.5** | **1.14×–1.84×** |
| Fused Argmax | 124160 | 8 / 16 / 32 / 48 | 662.9 / 665.6 / 673.3 / 681.7 | **424.4 / 426.0 / 444.0 / 491.2** | **1.39×–1.56×** |
| Fused Argmax | 248320 | 20 / 40 / 48 | 1751.4 / 1853.5 / 1877.1 | **882.6 / 974.8 / 977.2** | **1.90×–1.98×** |

## 5. 测试与代码索引

- 实现：`csrc/kernels/skinny_lm_head.h`、`csrc/kernels/skinny_lm_head.cu`、`csrc/pybind/skinny_lm_head_pybind.cpp`
- 注册与封装：`aiter/jit/optCompilerConfig.json`（`module_skinny_lm_head`）、`aiter/ops/skinny_lm_head.py`
- 单测：`pytest -q op_tests/test_skinny_lm_head.py`（40 项精度与 50 轮 HIP Graph bit-exact 用例，可在 CI 中按需扩充 `(M, N, K)` 参数化维度）
