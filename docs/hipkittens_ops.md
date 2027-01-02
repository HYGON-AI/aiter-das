<!--
SPDX-License-Identifier: MIT
Copyright (c) 2027 Hygon Information Technology Co., Ltd.
-->

# HipKittens 算子说明与性能参考

这组 HCU 接口用于大词表交叉熵、分页 MLA 解码和专家混合层。三个扩展按算子族独立 JIT。
**默认关闭**。开关只允许显式调用。`import aiter` 不导出这些入口，原有 MLA、MoE 等派发保持不变，
`all` 预构建也不包含这些扩展。建议按业务所需的输出、精度和调度选择入口，再测端到端时间。

## 启用与运行约定

使用带 HCU 支持的 PyTorch、DTK、aicc 和 Ninja。在 AITER 源码根目录运行以下命令。
`HIP_KITTENS_DAS_DIR` 指向包含 `include/kittens.cuh` 和 `kernels/hcu/bridge/` 的
HipKittens-das 源码根目录（已验证版本 `d468a999`）。按实际路径、架构和版本设置环境。

```bash
export AITER_ENABLE_HIPKITTENS=1
export HIP_KITTENS_DAS_DIR=/path/to/HipKittens-das
export GPU_ARCHS=gfx938                 # gfx936 机器改成 gfx936
export AITER_JIT_DIR="$HOME/.cache/aiter-hk/$GPU_ARCHS/$(git rev-parse --short HEAD)"
mkdir -p "$AITER_JIT_DIR"
export PYTHONPATH="$PWD:$PYTHONPATH"
```

| 显式导入路径 | JIT 模块 | gfx936 | gfx938 |
|---|---|---|---|
| `aiter.ops.hk_cross_entropy` | `module_hk_bridge_ce` | BF16、FP16 前向及反向 | 同左 |
| `aiter.ops.hk_mla` | `module_hk_bridge_mla` | v3.2 半精度 CSR、Work、归并 | 另有 v3.2 OCP FP8、FP8 归并及 v4.0 |
| `aiter.ops.hk_moe` | `module_hk_bridge_moe` | 半精度整层，半精度与 INT8 原语 | 另有 OCP FP8 重排和 B128 GEMM |

- 只有字符串 `1` 放行。`GPU_ARCHS` 可用 `native` 或单个匹配设备的目标。更换架构、头文件或工具链时换用空的可写缓存。
  首次调用会编译整个算子族。加载时检查 `build_arch`。gfx936 拒绝原生 FP8 与 v4.0，不尝试隐式转换。
- 所有函数都返回 `None`，在调用方当前 HIP 流上写入预分配缓冲。示例用 PyTorch 的 `cuda` 设备名。
  除明确说明外，张量须同设备、连续、无负位，写区不得与读区或其他写区重叠。形状和索引须在有符号 INT32 范围内。
- HIP Graph 捕获前先分配输出、元数据和工作区，在目标设备非默认流上预热所需入口。捕获期拒绝冷加载。
  到流完成前保持张量存活。重放时保持地址、形状和步长固定，只更新缓冲内容。并发流各用独立工作区。

**性能口径**　下文是同卡交替实测的选型参考。AITER 对照为 `98df45f6`，设备为 gfx936
（DTK 26.10）和 gfx938（DTK 26.04）。`call` 计公开调用及同步，`graph` 只计预热后的图重放及同步。
配对倍数取同轮对照耗时除以 HK 耗时的中位数。另列的公开比值取两者各自 wall 中位数之比。
大于 1 表示 HK 更快。候选只覆盖实测组合，生产集成前建议在目标环境重新测量。以下每个 Python 示例均可独立运行。

## 1. 交叉熵

### 接口与边界

```text
hk_cross_entropy_fwd(logits, labels, loss, lse, *, ignore_index, label_smoothing, z_loss)
hk_cross_entropy_bwd(grad_loss, logits, labels, lse, dx, *, ignore_index,
                     label_smoothing, z_loss, allow_inplace=False)
```

| 参数 | 类型与约束 |
|---|---|
| `logits, dx` | 同型 BF16 或 FP16 `[Rows,V]`，维度为正。V>1 时列步长为 1，多行时行距至少为 V，允许行间隙 |
| `labels` | 连续 INT32 或 INT64 `[Rows]`。等于 `ignore_index` 或不在 `[0,V)` 的行损失、梯度均为零，仍写 LSE |
| `loss, lse, grad_loss` | 连续 FP32 `[Rows]`。依次为逐行损失、自然对数归一化常数、每行上游梯度 |
| `ignore_index, label_smoothing, z_loss` | 显式给出有符号 INT64、平滑系数 ε∈[0,1)、有限系数 z≥0。前反向选项必须一致 |
| `allow_inplace` | 布尔值。默认独立输出。为真时仅额外允许 `dx` 与 `logits` 起址、形状、类型和全部步长一致。部分重叠仍拒绝 |

对于有效标签 y 和有限的一行 x，令 `L = log(sum(exp(x)))`，目标分布
`t[j] = (1-ε)·[j=y] + ε/V`。前向写 `lse=L`、`loss=L−sum(t·x)+z·L²`。
反向读取原 logits 和保存的 LSE，写 `dx[j]=grad_loss·((1+2zL)·exp(x[j]−L)−t[j])`。
接口不做跨行归约，也不自动建立反向图。原位求导会覆盖 logits，须等其他读者使用完毕。

用 `-inf` 屏蔽列时，有效目标被屏蔽或平滑非零且存在屏蔽列，损失为正无穷。
全屏蔽行的 LSE 为负无穷，反向概率项和 z 项为零，有效标签仍贡献负目标分布。

### 前向和反向示例

```python
import torch
from aiter.ops.hk_cross_entropy import hk_cross_entropy_fwd, hk_cross_entropy_bwd

rows, vocab = 8, 32000
x = torch.randn(rows, vocab + 16, device="cuda", dtype=torch.bfloat16)[:, :vocab]
labels = torch.arange(rows, device="cuda", dtype=torch.int64)
labels[0] = -100
loss = torch.empty(rows, device="cuda", dtype=torch.float32)
lse = torch.empty_like(loss)
grad = torch.full_like(loss, 0.75)
dx = torch.empty_like(x)
opt = dict(ignore_index=-100, label_smoothing=0.1, z_loss=1e-4)
hk_cross_entropy_fwd(x, labels, loss, lse, **opt)
hk_cross_entropy_bwd(grad, x, labels, lse, dx, **opt)
torch.testing.assert_close(lse, torch.logsumexp(x.float(), 1))
assert loss[0].item() == 0 and dx[0].count_nonzero().item() == 0
print(loss.mean().item(), dx.shape)
```

### 如何选用

前向测试使用无平滑、无 z 项、标签有效的数据。完整对照是 PyTorch 转 FP32 后计算
`logsumexp` 和目标列差值，写回 loss 与 LSE。原生 `F.cross_entropy` 和 FlashAttention Triton CE
只取各自的 loss，不补算 LSE。下表取最终 65 个候选桶内 **338 个点** 的 wall 结果。
这些点对原生 Triton CE 均无回退。小行数、小词表在全样本中有回退，不能从表中推断收益。

| 架构 / 模式 | 点数 | 完整对照配对倍数 | PyTorch 原生比值 | FlashAttention 原生比值 |
|---|---:|---:|---:|---:|
| gfx936 call | 103 | 2.55×–12.92× | 1.02×–4.06× | 1.07×–1.83× |
| gfx936 graph | 136 | 2.73×–13.73× | 1.81×–4.34× | 1.04×–2.46× |
| gfx938 call | 13 | 2.66×–4.15× | 1.06×–1.33× | 1.08×–1.79× |
| gfx938 graph | 86 | 2.79×–11.57× | 1.90×–4.14× | 1.03×–2.51× |

反向测试在计时前保存各实现的前向状态，用相同的非单位上游梯度，只计求导，独立写 dx。
在 V∈{32000,65536,128256,151936,262144} 中，**只有 V=262144** 有完整候选桶。
每桶包含 Rows∈{128,1024,4096,8192}。下表给出各桶相对当轮最快对照的最小 wall 配对倍数范围，
以及入选点相对两个公开实现的 wall 比值范围。前向选择不自动适用于反向。

| 架构 | 入选的 logits / labels | 桶最小倍数 | PyTorch 原生 | FlashAttention Triton |
|---|---|---:|---:|---:|
| gfx936 | BF16/i64、FP16/i32 的 call 和 graph | 1.90×–2.39× | 2.17×–3.45× | 1.91×–3.64× |
| gfx938 | 同左，另加 BF16/i32、FP16/i64 的 graph | 1.12×–1.50× | 1.23×–2.02× | 1.12×–3.94× |

## 2. MLA Decode

### 接口与张量

```text
hk_mla_v32_csr(q, kv, out, *, csr, lse, lse_layout, softmax_scale, causal)
hk_mla_v32_work(q, kv, out, *, work, lse, lse_layout, softmax_scale, causal)
hk_mla_v32_fp8_csr(q, kv, out, *, csr, fp8, lse, lse_layout, softmax_scale, causal)
hk_mla_v32_fp8_work(q, kv, out, *, work, fp8, lse, lse_layout, softmax_scale, causal)
hk_mla_v40_csr(query_nope, query_rope, kv_nope, kv_rope, out, *,
               csr, nope_format, sink, lse, lse_layout, softmax_scale, causal)
hk_mla_v40_work(query_nope, query_rope, kv_nope, kv_rope, out, *,
                work, nope_format, sink, lse, lse_layout, softmax_scale, causal)
hk_mla_reduce_work_splits(split_output, split_lse, out, reduce_indptr, final_map,
                          partial_map, *, lse, lse_layout, out_encoding, out_scale)
```

记 T 为打包查询数，H 为查询头数，B 为序列数，P 为页长，C 为物理页数。每个头计算
`s = scale · QKᵀ`，写 `O = softmax(s)V`。空可见集在无 sink 时写零和负无穷 LSE。
因果遮罩按每段实际 KV 长度右对齐查询。所有关键字必填，未使用的可选张量显式传 `None`。

| 参数 | 契约 |
|---|---|
| v3.2 `q, kv` | `[T,H,576]` 与 `[C,P,576]`，KV 可在末维前保留单头维。全部 576 维参与 QK，前 512 维参与 PV。半精度路径 Q、KV、O 同型 |
| `out` | `[T,H,512]`，类型取决于入口。`softmax_scale` 必须显式传浮点数，v3.2 为 `1/24`，v4.0 为 `1/math.sqrt(512)`。`causal` 为布尔值 |
| `lse, lse_layout` | FP32 自然对数 LSE，或 `None`。`"token_major"` 对应 `[T,H]`、`[T,1,H]` 或 `[T,1,H,1]`，`"head_major"` 对应 `[H,T]`。归并沿用相同布局 |
| v4.0 `query_nope, kv_nope` | 专有连续 E4M3FN 存储 `[T,H,512]` 和 `[C,P,512]`，`nope_format="ocp_e4m3fn_e8m0x14"`。禁止视图、非零偏移和额外存储容量 |
| v4.0 `query_rope, kv_rope` | BF16 `[T,H,64]`、`[C,P,64]`。两种 KV 均允许可选单头维。解码后 448 维 NoPE 与 64 维 RoPE 一起参与 QK 和 PV。O 为 BF16 |
| v4.0 `sink` | `None` 或 FP32 `[H]`。每头加一个值为零的虚拟键，给定 logit 不再缩放。`-inf` 关闭该头的 sink。分片时仅在唯一的尾片计入 |

**v4.0 存储**　每条记录前 448 B 是 OCP E4M3FN 数据，随后 14 B 是原始 E8M0 指数，每 32 个值一个。
普通指数 b 对应乘数 `2**(b-127)`，0 和 255 分别表示零和正无穷。最后 50 B 为填充。
不能把 `dsv4_gather_upconvert` 的 584 B/token 平面缓存切片或 view 成此格式。应由上游按目标格式生成独立缓冲。

### 调度与分片

`MLACSR`、`MLAWork`、`MLAFP8` 是命名元组。以下字段按构造顺序列出。页表与映射均为设备 INT32，
调用方负责保证前缀、区间和容量有效。CSR 从页表决定任务，Work 按上层给出的工作表执行。

| 结构 | 字段 | 含义 |
|---|---|---|
| `MLACSR` | `qo_indptr, kv_indptr` | 各 `[B+1]`，起点为 0 的非递减前缀，单位分别为查询和页 |
| | `indices, last` | 一维物理页号、末页有效长度 `[B]`。非空段末页长度为 1 到 P，只有 P=1 可传 `last=None` |
| | `max_q, max_k` | 单段查询上界为正，KV 上界按 token 计，负数使用页表容量，非负数截断可见长度 |
| | `window_left, window_right` | 含边界的左右半径，负数无限制，因果模式右半径为 0 |
| | `num_kv_splits, workspace` | 0 自动选片，正数指定片数上限，最多 64。预分配连续一维 FP32，按 `513*min(T,B*max_q)*H*片数` 个元素准备，容量限制并行分片 |
| `MLAWork` | `indices, last` | 同 CSR |
| | `work_indptr, work_info` | 前缀 `[workers+1]` 指向 `[works,8]` 记录，也可将记录展平 |
| | `split_output, split_lse` | 全直出传两个 `None`。分片用 FP32 `[S,M,H,512]`、`[S,M,H]`，M 与 H 可合并，LSE 可追加单例维，S 为槽数，M 为每槽查询数 |
| `MLAFP8` | `q_encoding, kv_encoding, out_encoding` | gfx938 v3.2。KV 必须为 `"ocp_e4m3fn"` 或 `"ocp_e5m2"`，Q 也可用半精度，O 可用半精度或 E4M3FN。编码必须匹配 dtype，半精度传 `None`，拒绝 FNUZ |
| | `q_scale, kv_scale, v_scale, out_scale` | 正有限 FP32。K、V 乘数为 `[1]`，FP8 Q 乘数与 FP8 O 写回除数为 `[1]` 或 `[H]`。半精度对应项传 `None`。空 Q/K/O 比例取 1，空 V 比例沿用 K |

Work 每条记录为 `(batch_idx, partial_qo_loc, qo_start, qo_end, kv_start, kv_end, kv_offset, padding)`。
两个左闭右开区间分别索引全局查询和页号数组。`kv_offset` 是本片之后的 token 数，只有尾片使用末页长度。
`partial_qo_loc<0` 直接写最终结果，其他值指定分片起始行。各并发写区必须互斥。

归并时 `final_map[tiles,2]` 给出最终查询区间，`reduce_indptr[tiles+1]` 索引 `partial_map` 中的分片首行。
按分片 LSE 的 softmax 权重合并已归一化的输出，再写最终 LSE。空槽保留直出值。
半精度输出传 `out_encoding=None, out_scale=None`，gfx938 E4M3FN 只在最终写回时编码。

### v3.2 CSR 示例

```python
import torch
from aiter.ops.hk_mla import MLACSR, hk_mla_v32_csr

dev, dt, heads = "cuda", torch.bfloat16, 16
def ids(x):
    return torch.tensor(x, device=dev, dtype=torch.int32)

q = torch.randn(1, heads, 576, device=dev, dtype=dt)
kv = torch.randn(2, 64, 576, device=dev, dtype=dt)
out = torch.empty(1, heads, 512, device=dev, dtype=dt)
lse = torch.empty(1, heads, device=dev, dtype=torch.float32)
ws = torch.empty(513 * heads * 2, device=dev, dtype=torch.float32)
csr = MLACSR(ids([0, 1]), ids([0, 2]), ids([1, 0]), ids([1]), 1, 65, -1, -1, 2, ws)
hk_mla_v32_csr(q, kv, out, csr=csr, lse=lse, lse_layout="token_major",
               softmax_scale=1/24, causal=True)
keys = torch.cat([kv[1], kv[0, :1]]).float()
scores = q[0].float() @ keys.T / 24
torch.testing.assert_close(lse[0], scores.logsumexp(-1), atol=3e-3, rtol=1e-3)
print(out.shape, lse.mean().item())
```

### gfx938 v4.0 示例

```python
import math
import torch
from aiter.ops.hk_mla import MLACSR, hk_mla_v40_csr

dev, bf, heads = "cuda", torch.bfloat16, 16
def ids(x):
    return torch.tensor(x, device=dev, dtype=torch.int32)

def packed(rows, cols):
    # 在专有目标缓冲中写入记录。指数 127 对应比例 1。
    raw = torch.zeros(rows, cols, 512, dtype=torch.uint8)
    raw[..., :448] = torch.randn(rows, cols, 448).to(torch.float8_e4m3fn).view(torch.uint8)
    raw[..., 448:462] = 127
    x = torch.empty(raw.shape, device=dev, dtype=torch.float8_e4m3fn)
    x.view(torch.uint8).copy_(raw)
    return x

q, kv = packed(1, heads), packed(1, 64)
qr = torch.randn(1, heads, 64, device=dev, dtype=bf)
kr = torch.randn(1, 64, 64, device=dev, dtype=bf)
out = torch.empty(1, heads, 512, device=dev, dtype=bf)
lse = torch.empty(heads, 1, device=dev, dtype=torch.float32)
ws = torch.empty(513 * heads, device=dev, dtype=torch.float32)
csr = MLACSR(ids([0, 1]), ids([0, 1]), ids([0]), ids([64]), 1, 64, -1, -1, 1, ws)
hk_mla_v40_csr(q, qr, kv, kr, out, csr=csr, nope_format="ocp_e4m3fn_e8m0x14",
               sink=torch.zeros(heads, device=dev, dtype=torch.float32),
               lse=lse, lse_layout="head_major", softmax_scale=1/math.sqrt(512), causal=True)
assert torch.isfinite(out).all() and torch.isfinite(lse).all()
print(out.shape, lse.mean().item())
```

### 延迟与选择

单步因果解码测试覆盖 B=1/4/16、H=16/128、P=1/64、KV 长度 512 至 8192 的枚举子集。
下表是 CSR 和 Work 各样本 wall 中位耗时的范围，单位 μs，均输出 O 与最终 FP32 LSE。
call 包含所需调度元数据，graph 重放已捕获的操作。扩展精度的形状子集较小，不宜横向比较精度。

| 架构 | Q / KV → O | call | graph |
|---|---|---:|---:|
| gfx936 | BF16 / BF16 → BF16 | 176.7–523.3 | 41.3–309.6 |
| gfx936 | FP16 / FP16 → FP16 | 172.8–521.4 | 41.2–307.7 |
| gfx938 | BF16 / BF16 → BF16 | 306.9–910.5 | 50.4–439.4 |
| gfx938 | FP16 / FP16 → FP16 | 305.5–868.4 | 49.4–422.9 |
| gfx938 | 半精度 / E4M3FN → 同型半精度 | 333.7–1246.7 | 55.5–760.6 |
| gfx938 | 半精度 / E5M2 → 同型半精度 | 334.3–1227.1 | 55.4–766.9 |
| gfx938 | E4M3FN / E4M3FN → BF16 | 344.5–1287.6 | 57.3–798.1 |
| gfx938 | E4M3FN / E4M3FN → E4M3FN | 384.1–1289.9 | 85.5–801.3 |
| gfx938 | v4.0 无 sink / 有 sink 合计 | 338.5–871.8 | 52.8–368.8 |

AITER 原 `mla_decode_fwd` 在这两个环境缺少 `mla_decode_stage1_asm_fwd`。FlashMLA 1.2.0
在 gfx936 缺少适用镜像，在两机均要求 P=64。仅 gfx938 有合格的 O+LSE 对照。
首次配对时 BF16 为 0.20×–1.78×，FP16（H=16）为 0.20×–1.62×，单位比例的混合 E5M2
为 0.12×–1.42×。只输出 O 的实现仅用于检查公开回退。其他格式或无同契约对照的点只报延迟。

唯一进入整桶复测的 gfx938 FP16、H=16、P=64、CSR graph 组合中，6 点有 5 点通过。
B=1、KV=512 的 wall 离散为 25.54%，超过 20% 上限，整桶退出。**MLA 无候选**。
需要自定义工作表或 v4.0 布局时可显式调用，不建议据此替换默认路径。

## 3. MoE 整层与原语

### 接口与计算顺序

```text
hk_moe_topk(logits, topk_ids, topk_weights, *, mode, renormalize,
            routed_scaling_factor, bias=None)
hk_moe_permute(hidden, topk_ids, permuted, expert_offsets, row_map, *, encoding=None)
hk_moe_grouped_gemm(a, w, expert_offsets, out, *, swiglu, scale_mode="none",
                    scale_a=None, scale_b=None, a_encoding=None, w_encoding=None)
hk_moe_unpermute(expert_out, row_map, topk_weights, out)
hk_moe_layer(hidden, logits, w1, w2, out, workspace, *, mode, renormalize,
             routed_scaling_factor, bias=None)
```

令 T 为 token 数，E 为专家数，K 为每行选择数，D 为隐藏宽度，N 为中间宽度，M≥T·K 为重排容量。
半精度整层依次执行路由、稳定重排、Gate/Up GEMM、Down GEMM、加权还原。
对每个专家先算 `mid = SiLU(x @ Gateᵀ) * (x @ Upᵀ)`，再算 `expert_out = mid @ Downᵀ`。
两次写回均舍入到半精度。最后按路由顺序以 FP32 累加加权结果。

| 参数或工作区字段 | 形状与约束 |
|---|---|
| `hidden, out` | 同型 BF16 或 FP16 `[T,D]`。整层 `w1[E,2N,D]` 按 Gate、Up 拼接，`w2[E,D,N]` 为 Down，均与输入同型 |
| `logits, bias` | BF16、FP16 或 FP32 `[T,E]` 分数，可用 `-inf` 屏蔽。仅 `mode="sigmoid"` 可选有限 FP32 `bias[E]` |
| `topk_ids, topk_weights` | INT32、FP32 各 `[T,K]`，1≤K≤E。`mode="softmax"` 用全行 softmax。sigmoid 有偏置时按 sigmoid 分数加 bias 排名，权重不加 bias |
| `permuted, expert_offsets, row_map` | `[M,D]`、INT32 `[E+1]` 非递减前缀、INT32 `[T,K]` 原路由到专家行的映射。首前缀为 0，末项不超过 M |
| `mid, expert_out` | `[M,N]` 和 `[M,D]`，与半精度输入同型。`unpermute` 跳过负数与越界映射 |

`MoEWorkspace(topk_ids, topk_weights, permuted, expert_offsets, row_map, mid, expert_out)`
持有表中七个独立缓冲。`hk_moe_layer` 复用这些缓冲，不在内部申请设备张量。

同分优先小编号，无偏置且全为 `-inf` 的行选前 K 个专家，权重为零。`renormalize=True` 时
除以所选权重之和，和为零则返回零。最后乘有限的 `routed_scaling_factor`。
重排按 token、路由的展平顺序在专家内保持稳定，非法 ID 不占行，映射写 −1。
E≤512 时，T·K≤8 使用 64 线程，否则使用显式 1024 线程直方图。E>512 时逐专家扫描。
单独调用重排也支持 INT8 与 gfx938 OCP FP8，逐行比例须用同一映射重排。

### 分组 GEMM 与量化比例

下表令 I 为 GEMM 输入宽度，J 为输出宽度，`P=2` 表示 `swiglu=True`，否则 P=1。
`a[M,I]` 与 `w[E,P*J,I]` 同型。`out[M,J]` 为 BF16 或 FP16，未分配给专家的尾行不写。
`G=ceil(I/128)`，`L=ceil(J/128)`。比例为 FP32 反量化乘数，最后不足 128 的一组仍需比例。

| `scale_mode` | 输入 | `scale_a` | `scale_b` |
|---|---|---|---|
| `"none"` | 与输出同型的半精度 | `None` | `None` |
| `"T"` | INT8 | `[1]` | `[1]` 或 `[E]` |
| `"R"` | INT8 | `[M]` | `[E,P*J]` |
| `"B128"` | INT8 或 gfx938 OCP FP8 | `[M,G]` | `[E,P*L,G]` |
| `"G128"` | INT8 | `[M,G]` | `[E,P*J,G]` |

Gate 与 Up 分开计组。融合时 B128、G128 权重比例也可为 `[E,2,L,G]`、`[E,2,J,G]`。
分组激活比例可连续，也可用逻辑 `[M,G]`、步长 `(1,M)` 的列主序。封装零拷贝转置为连续
`[G,M]` 视图并传 `column_a=True`。半精度和 INT8 编码均传 `None`。FP8 必须显式指定
`encoding` 或相同的 `a_encoding, w_encoding`，匹配 `"ocp_e4m3fn"` 或 `"ocp_e5m2"`，拒绝 FNUZ。

### 半精度整层示例

```python
import torch
from aiter.ops.hk_moe import MoEWorkspace, hk_moe_layer

T, E, K, D, N = 32, 8, 2, 256, 128
M, dev, dt = T*K, "cuda", torch.bfloat16
def buf(*shape, dtype=dt):
    return torch.empty(shape, device=dev, dtype=dtype)

x = buf(T, D).normal_()
logits = buf(T, E, dtype=torch.float32).normal_()
w1 = buf(E, 2*N, D).normal_(std=0.05)
w2 = buf(E, D, N).normal_(std=0.05)
out = buf(T, D)
ws = MoEWorkspace(buf(T, K, dtype=torch.int32), buf(T, K, dtype=torch.float32),
                  buf(M, D), buf(E+1, dtype=torch.int32), buf(T, K, dtype=torch.int32),
                  buf(M, N), buf(M, D))
hk_moe_layer(x, logits, w1, w2, out, ws, mode="softmax",
             renormalize=True, routed_scaling_factor=1.0)
assert torch.isfinite(out).all() and ws.expert_offsets[-1].item() == M
print(out.shape)
```

### INT8 B128 组合示例

这里直接生成已量化权重及静态比例，用 PyTorch 演示两次外部动态量化。示例宽度均为 128 的倍数。
计整层延迟时要包含这两次量化。若用于图捕获，应预热外部量化并管理它的临时存储。

```python
import torch
from aiter.ops.hk_moe import (hk_moe_topk, hk_moe_permute,
                              hk_moe_grouped_gemm, hk_moe_unpermute)

T, E, K, D, N = 32, 8, 2, 256, 128
M, dev = T*K, "cuda"
def buf(*shape, dtype=torch.bfloat16):
    return torch.empty(shape, device=dev, dtype=dtype)

def quant(x):
    blocks = x.float().reshape(M, -1, 128)
    scale = blocks.abs().amax(-1).clamp_min(1e-8) / 127
    q = (blocks / scale.unsqueeze(-1)).round().clamp(-127, 127)
    return q.to(torch.int8).reshape_as(x), scale

x = buf(T, D).normal_()
logits = buf(T, E, dtype=torch.float32).normal_()
ids, weights = buf(T, K, dtype=torch.int32), buf(T, K, dtype=torch.float32)
offsets, rows = buf(E+1, dtype=torch.int32), buf(T, K, dtype=torch.int32)
xp, mid, z, out = buf(M, D), buf(M, N), buf(M, D), buf(T, D)
w1 = torch.randint(-64, 65, (E, 2*N, D), device=dev, dtype=torch.int8)
w2 = torch.randint(-64, 65, (E, D, N), device=dev, dtype=torch.int8)
s1 = buf(E, 2, N//128, D//128, dtype=torch.float32).fill_(0.001)
s2 = buf(E, D//128, N//128, dtype=torch.float32).fill_(0.001)

hk_moe_topk(logits, ids, weights, mode="softmax", renormalize=True,
            routed_scaling_factor=1.0)
hk_moe_permute(x, ids, xp, offsets, rows)
a, sx = quant(xp)
hk_moe_grouped_gemm(a, w1, offsets, mid, swiglu=True, scale_mode="B128",
                    scale_a=sx, scale_b=s1)
b, sm = quant(mid)
hk_moe_grouped_gemm(b, w2, offsets, z, swiglu=False, scale_mode="B128",
                    scale_a=sm, scale_b=s2)
hk_moe_unpermute(z, rows, weights, out)
assert torch.isfinite(out).all()
print(out.shape, out.float().norm().item())
```

### 如何选用

对 T∈{1,32,256,1024} 测量 MoE 整层耗时，包括路由、重排、两次 GEMM 和加权还原。
量化还计入输入与中间激活的两次动态量化。下表仅含四个 T 均通过的两个 **call** 组合。
最小配对倍数对每组最快的完整实现计算，其余三列为 wall 中位耗时比值。

| 架构和精度 | (E,K,D,N) | 最小配对倍数 | AITER 路由 + fused_moe | Torch 路由 + fused_moe | Torch 路由 + Triton fused_experts |
|---|---|---:|---:|---:|---:|
| gfx936 INT8 B128 | (64,8,2048,768) | 1.24× | 1.23×–1.88× | 1.29×–1.90× | 1.28×–2.01× |
| gfx938 FP16 | (8,2,4096,1536) | 1.22× | 1.30×–1.89× | 1.36×–1.91× | 1.21×–1.82× |

AITER 路由使用 `aiter.fused_moe.fused_topk`。Triton 对照使用 `aiter.ops.triton.fused_moe.fused_experts`，
其中激活处理调用 `boltops.fused_moe`。未单独测量完整 boltops 后端。
**graph 模式建议保留原 fused_moe**。BF16、T=256、(64,8,2048,768) 的 call 在 gfx936
未满足 Event 胜轮要求，在 gfx938 超出 wall 离散上限，不能沿用相同形状的 INT8 结论。
