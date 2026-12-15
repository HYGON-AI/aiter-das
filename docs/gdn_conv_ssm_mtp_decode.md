<!-- SPDX-License-Identifier: MIT -->
<!-- Copyright (c) 2026 Hygon Information Technology Co., Ltd. -->
# 融合 MTP GDN Decode 算子（`fused_gdn_conv_ssm_mtp_decode`）

`aiter.ops.fla.fused_gdn_conv_ssm_mtp_decode` 提供面向线性注意力（GDN）Decode / MTP 阶段的纯 HIP 三阶段融合算子（独立 JIT 模块 `module_gdn_conv_ssm_mtp`），将原先拆分的 `causal_conv1d_update`、`fused_sigmoid_gating_delta_rule_update` 与 `RMSNormGated` 融合为无竞争纯 HIP 流水线，并在 SSM 状态读写上采用 non-temporal `float4` 指令以减少大规模 SSM 状态对 L2 缓存的冲刷。

## 1. 公开 API

```python
from aiter.ops.fla import fused_gdn_conv_ssm_mtp_decode

out = fused_gdn_conv_ssm_mtp_decode(
    raw_qkv,                # [L, D_qkv] bf16，D_qkv = 2 * num_k_heads * 128 + num_v_heads * 128
    conv_state,             # [num_slots, W-1, D_qkv] 或 [num_slots, D_qkv, W-1] bf16（原地更新）
    conv_weight,            # [D_qkv, W] bf16（W=4）
    conv_bias,              # Optional[Tensor] [D_qkv] bf16
    a,                      # [L, num_v_heads] bf16
    b,                      # [L, num_v_heads] bf16
    a_log,                  # [num_v_heads] fp32
    dt_bias,                # Optional[Tensor] [num_v_heads] bf16/fp32
    state_indices,          # [N_req] int32，0 为 NULL 保护槽
    cu_seqlens,             # [N_req + 1] int32
    num_accepted_tokens,    # Optional[Tensor] [N_req] int32（支持 Graph 内动态切换）
    ssm_state,              # [num_slots, num_v_heads, 128, 128] fp32（原地更新）
    output_gate,            # [L, num_v_heads, 128] bf16
    norm_weight,            # [128] fp32
    num_k_heads,            # int（如 16 / 8 / 4）
    num_v_heads,            # int（如 32 / 16 / 8）
    max_query_len=4,        # int（MTP1=2, MTP3=4）
    apply_silu=True,
    use_sigmoid_gate=False,
    scale=0.0,              # 0 表示默认 1 / sqrt(128)
    norm_eps=1e-6,
    out=None,               # Optional[Tensor] [L, num_v_heads, 128] bf16
    ws_q_norm=None,         # Optional[Tensor] [L, num_k_heads, 128] fp32
    ws_k_norm=None,         # Optional[Tensor] [L, num_k_heads, 128] fp32
)
```

## 2. 核心实现与契约

1. **三阶段零竞争融合**：
   - **Stage 1（Q/K Prep）**：单 CTA 独占 1 个 Q/K head（128 通道），零 `conv_state` 写竞争，寄存器内完成 4-tap MTP `causal_conv1d_update + SiLU + 128-lane L2Norm×scale`（Q/K L2Norm 从 8× 降为 1×）。
   - **Stage 2（V Conv1d + NT float4 SSM）**：单 CTA 独占 32 个 V 通道，寄存器内完成 V 的 `conv1d + SiLU` 入 LDS（消除 V 通道 `mixed_qkv` HBM 往返），通过 non-temporal `float4` 读写 `ssm_state` 完成批量递推。
   - **Stage 3（RMSNormGated）**：对 L2 热驻留输出原地执行 128-bit 向量化 `RMSNormGated`。
2. **布局与安全约束**：
   - 自动识别 `conv_state` 的 DS（`[slots, D, W-1]`）与 SD（`[slots, W-1, D]`）布局；
   - `state_indices == 0` 为 NULL 保护槽，零篡改；
   - 传入 `out` / `ws_q_norm` / `ws_k_norm` 时 100% 兼容 CUDA/HIP Graph 捕获与回放，且支持同 Graph 内动态修改 `num_accepted_tokens`。

## 3. 精度与性能基线（`gfx936`）

- **精度**：DS / SD 布局输出 `cos_sim > 0.99999`，`ssm_state` `max_abs < 5e-4`，Slot 0 零篡改，50 轮 HIP Graph 回放 100% bit-exact。
- **GPU Graph 性能（`HK=16, HV=32, K=V=128`）**：
  - 42 组生产成对 A/B 全胜原拆分 `AiterFull`（**1.33×–2.78×**），`MTP3 N_req=64` 单层净省 ~784 µs；
  - 本模块 `aiter` JIT 实测（`HCU 4` 锁频）：`MTP1 N=1/8/64` 为 **9.97 / 13.58 / 51.14 µs**，`MTP3 N=1/8/64` 为 **12.42 / 15.82 / 62.50 µs**。

## 4. 测试与代码索引

- 实现：`csrc/fla/gdn_conv_ssm_mtp_decode.h`、`csrc/fla/gdn_conv_ssm_mtp_decode.cu`、`csrc/pybind/gdn_conv_ssm_mtp_pybind.cpp`
- 注册与封装：`aiter/jit/optCompilerConfig.json`（`module_gdn_conv_ssm_mtp`）、`aiter/ops/fla.py`
- 单测：`pytest -q op_tests/test_gdn_conv_ssm_mtp_decode.py`
