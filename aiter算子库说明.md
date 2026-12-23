# AITER 算子库说明

## AITER 简介

AITER（AI Tensor Engine for ROCm）是服务深度学习的高性能张量算子库。面向 HCU 生态适配和优化大模型推理中的计算与多卡通信等算子。开发者可以在 PyTorch 模型中直接调用这些算子，也可以将它们集成到 vLLM、SGLang 等推理框架中。

AITER 通过 PyTorch 接口封装 HIP C++、Composable Kernel（CK）、Triton 和汇编（ASM）等底层实现。HCU 版本使用 DTK 工具链构建原生算子，既可以在制作 wheel 时预编译，也可以在首次调用时按需编译（JIT）。

**快速上手**　已有 wheel 时，按 [1.2 节安装](#wheel) 后运行 [1.4 节的自检示例](#quickstart)。需要从源码编译或修改算子时，请从 [1.3 节](#source) 开始。

## 目录

| 章节 | 适用场景 |
|---|---|
| [1. 安装与首次调用](#install) | 环境检查、安装 wheel、源码编译、开发安装及首次运行 |
| [2. MoE](#moe) | 选择专家、重排 token、准备权重、运行专家并合并输出 |
| [3. 归一化与 RoPE](#norm) | LayerNorm、RMSNorm、残差与量化融合、旋转位置编码 |
| [4. 激活](#activation) | 门控激活、按专家平滑量化、Softmax |
| [5. TopK 与索引](#topk) | 逐行选择、池化选择、候选索引到缓存位置的映射 |
| [6. 量化](#quant) | 按张量、逐 token、分组量化及转置 |
| [7. MQA](#mqa) | 连续和分页 Key 的多头加权打分 |
| [8. FLA 与 GDN](#fla) | 分块预填充、递推解码、状态池更新 |
| [9. KV Cache](#cache) | 生成页表、写入缓存、融合位置编码与量化、读取并反量化分页 Key |
| [10. mHC](#mhc) | 将多路残差接入层计算，再混合层输出 |
| [11. 采样](#sampling) | 从 logits 或归一化概率生成 token |
| [12. 多卡通信](#comm) | 两进程初始化、拼接、求和、归约切分与资源释放 |

<a id="install"></a>

## 1. 安装与首次调用

### 1.1 准备环境

在 Linux 上使用 Python 3.10 或更新版本。先在目标 Python 环境中安装与本机驱动、DTK 匹配的 PyTorch 和 Triton。HCU 版 PyTorch 也使用 `torch.cuda` 和 `device="cuda"`。以下命令均在同一个已激活的环境中执行。

```bash
python -V
python -m pip --version
python - <<'PY'
import sys
import torch
assert sys.version_info >= (3, 10)
assert torch.cuda.is_available(), "请先检查驱动、设备可见性和 PyTorch 安装"
print(sys.executable, torch.__version__, torch.version.hip)
print(torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).gcnArchName)
PY
```

<a id="wheel"></a>

### 1.2 安装已有 wheel

选用匹配系统、Python、PyTorch、DTK 和目标设备的构建。按提示输入实际 wheel 文件的绝对路径。安装后直接进入 [首次调用](#quickstart)。

```bash
{
    read -r -p "wheel 文件的绝对路径 " WHEEL
    python -m pip install "$WHEEL" && python -m pip show aiter
}
```

<a id="source"></a>

### 1.3 从源码构建或开发安装

在含 `setup.py` 和 `rebuild_aiter.sh` 的仓库根目录操作。编译需要 DTK 开发工具链、头文件和子模块。已取得完整源码和子模块时可跳过 Git 初始化。使用 Triton MoE 后端时还需安装与环境匹配的 `boltops`。

```bash
git submodule sync --recursive
git submodule update --init --recursive
python -m pip install -r requirements.txt
python -m pip install "setuptools==79.0.1" "setuptools_scm[toml]==10.2.1" \
    "ninja==1.11.1" wheel packaging
export PYTHON="$(command -v python)"
export GPU_ARCHS="gfx936;gfx938"
```

`GPU_ARCHS` 可只填目标架构，例如 `gfx938`。多架构用引号包住，以分号分隔。下面两种方式按需选择。

#### 构建 wheel

```bash
bash rebuild_aiter.sh wheel
ls -lt dist/*.whl
```

脚本会清理旧编译产物并预编译模块，将新 wheel 放入 `dist/`。该目录可能有历史版本，请按本次日志和文件名选择产物，再按 [1.2](#wheel) 安装。构建期间可通过 `AITER_PREBUILD_THREADS` 和 `AITER_NINJA_JOBS` 降低并发，减少内存占用。完整日志路径由脚本的 `Build log` 输出给出。

#### 可编辑安装

```bash
bash rebuild_aiter.sh develop
```

该命令会卸载当前环境中已安装的 AITER，再将当前源码以可编辑方式安装。它保留旧编译产物，缺失的模块按需编译。如需运行额外的源码测试，可在仓库根目录运行下面的 MoE 配置用例。此命令依赖源码中的测试文件，安装 wheel 后直接用 1.4 节自检即可。

```bash
python -m op_tests.ci_tests.test_aiter_moe_with_config_w8a8_channelwise
```

<a id="quickstart"></a>

### 1.4 验证安装与计算结果

切换到源码目录之外，避免当前目录或 `PYTHONPATH` 中的另一份源码遮蔽安装结果。运行下面的独立示例。wheel 安装应指向目标环境的安装目录，可编辑安装应指向选定的源码目录。

```bash
cd "$(mktemp -d)"
env -u PYTHONPATH python - <<'PY'
import sys
import aiter
print(sys.executable, aiter.__file__)
PY
```

以下代码可保存为 `check_aiter.py` 并用 `env -u PYTHONPATH python check_aiter.py` 运行。`silu_and_mul` 将输入按最后一维平分，计算 `SiLU(gate) * up`。结果直接写入调用者分配的 `out`。

```python
import torch
import aiter

x = torch.linspace(-1, 1, 1024, dtype=torch.float16, device="cuda").view(1, 1024)
out = torch.empty((1, 512), dtype=x.dtype, device=x.device)
aiter.silu_and_mul(out, x)
gate, up = x.float().chunk(2, dim=-1)
reference = (torch.nn.functional.silu(gate) * up).to(x.dtype)
torch.testing.assert_close(out, reference, rtol=1e-3, atol=1e-3)
print("AITER 自检通过", tuple(out.shape), out.dtype)
```

预期打印 `AITER 自检通过 (1, 512) torch.float16`。仅导入成功时还没有验证设备上的计算。首次调用缺少预编译产物的模块时可能触发即时编译（JIT），需要可用的编译工具链和可写缓存。

### 1.5 运行与排查

| 现象 | 检查方法 |
|---|---|
| 安装后找不到接口 | 对照 `python -m pip show aiter`、`sys.executable` 和 `aiter.__file__`，确认安装与执行使用同一环境。 |
| 源码安装后 MoE 导入时报缺少函数 | 在仓库根目录检查 `git submodule status --recursive`。若子模块未初始化或版本偏离主仓库记录，先保留本地改动，再按 1.3 节同步到匹配版本。 |
| 首次调用触发编译 | 在启动 Python 前设置 `AITER_LOG_MORE=1` 查看构建细节。切换工具链或版本时可将 `AITER_JIT_DIR` 指向新的可写目录。 |
| 需要核对 MoE 参数 | 启动进程前设置 `AITER_LOG_OP_PARAM=1`，检查实际传入的形状、类型和配置。 |

除特别说明的标量或元数据外，同一次调用的输入和输出都放在同一张卡上。`FP16`、`BF16`、`FP32` 分别表示 `torch.float16`、`torch.bfloat16`、`torch.float32`。带预分配输出的接口应按参数表准备张量，返回 `None` 时直接读取写入的缓冲区。

<a id="moe"></a>

## 2. MoE

混合专家模型（Mixture of Experts，MoE）先用门控网络选出每个 token 要访问的专家，再计算这些专家的输出，最后按路由权重加权求和。本章用 `M` 表示 token 数，`E` 表示专家数，`H` 表示隐藏维度，`I` 表示专家中间维度，`K` 表示每个 token 选择的专家数。

| 任务 | 建议入口 | 示例 |
|---|---|---|
| 从门控打分得到专家编号和权重 | `fused_topk`，或按需选用普通、分组、带偏置的路由接口 | 2.1 |
| 自行实现专家计算，需要准备路由数据或对专家输出求和 | `moe_sorting`、`moe_sum` | 2.2 |
| 框架需要显式选择配置、管理量化权重布局 | `get_aiter_moe_config` → 按需重排权重 → `aiter_moe` | 2.3 |
| 加载时准备每层权重，前向时由 AITER 选择后端 | `fused_moe_prepare_weights` → `fused_moe` | 2.4 |

完整的前向调用使用第 2.1 节的路由结果，接第 2.3 或 2.4 节中的任一入口即可。这两个入口都已经处理专家计算与聚合，无须在外面再做一次排序或求和。若选用 Triton 后端，运行环境需安装匹配的 `boltops`。

### 2.1 专家路由

#### 2.1.1 `fused_topk` 与 `topk_softmax`

**功能描述**

`fused_topk` 根据门控打分选择专家，直接返回权重和编号。默认计算 softmax 后选出 K 个专家，设置 `is_softmax=False` 则使用 sigmoid。已有输出缓冲区且只需要 softmax 路由时，也可直接调用 `aiter.topk_softmax`。

**参数说明**

| 参数 | 类型与形状 | 说明 |
|---|---|---|
| `hidden_states` | FP16 或 BF16 `[M, H]` | `fused_topk` 使用其 token 数和设备信息。门控打分由调用方提供 |
| `gating_output` | 浮点张量 `[M, E]` | 每行是一个 token 的原始门控 logits，示例使用 FP32 |
| `topk` | `int` | 选择数 K。`topk_softmax` 由输出缓冲区的列数确定 K |
| `renormalize`、`need_renorm` | `bool` | 分别是两个接口的归一化开关，开启后每行入选权重之和为 1 |
| `topk_weights` | FP32 `[M, K]` | 每个入选专家的权重 |
| `topk_ids` 或 `topk_indices` | int32 `[M, K]` | 同一行同一列的权重与专家编号配对使用 |
| `token_expert_indices` | int32 `[M, K]` | `topk_softmax` 需要的辅助索引输出，与专家编号分开分配 |
| 返回值 | 二元组或 `None` | `fused_topk` 返回 `(topk_weights, topk_ids)`，也可用同名关键字传入输出缓冲区。`topk_softmax` 写入前三个参数，返回 `None` |

**调用示例**

下面两种调用使用同一组分数。按专家编号重排后比较权重，避免依赖输出槽位的顺序。

```python
import torch
import aiter
from aiter.fused_moe import fused_topk

M, E, K = 8, 256, 8
x = torch.ones((M, 1024), device="cuda", dtype=torch.bfloat16)
scores = torch.linspace(-2, 2, E, device="cuda", dtype=torch.float32).repeat(M, 1)
weights, ids = fused_topk(x, scores, K, renormalize=True)

w = torch.empty_like(weights)
idx = torch.empty_like(ids)
aux = torch.empty_like(ids)
aiter.topk_softmax(w, idx, aux, scores, True)

expected = torch.arange(E - K, E, device="cuda", dtype=torch.int32).expand(M, K)
for values, experts in [(weights, ids), (w, idx)]:
    ordered, order = experts.sort(dim=1)
    assert torch.equal(ordered, expected)
    ref = scores[:, -K:].softmax(dim=1)
    torch.testing.assert_close(values.gather(1, order), ref, rtol=1e-4, atol=1e-6)
```

#### 2.1.2 `grouped_topk` 与 `biased_grouped_topk`

**功能描述**

将专家等分成若干组，先选组，再从保留的组中选择 K 个专家。

- `aiter.grouped_topk` 用组内最高分选择组，支持 softmax 或 sigmoid 打分。
- `aiter.biased_grouped_topk` 用 sigmoid 分数加上选择偏置，按组内最高两项的和选择组。偏置影响专家选择，写入权重仍取自加偏置前的分数。

**参数说明**

| 参数 | 类型与形状 | 说明 |
|---|---|---|
| `gating_output`、`correction_bias` | 连续浮点张量 `[M, E]`、`[E]` | 后者仅带偏置接口需要，与打分同 dtype、同设备 |
| `topk_weights`、`topk_ids` | FP32、int32，均为 `[M, K]` | 调用方分配，末维连续，两个输出的行步长相等 |
| `num_expert_group` | `int` | 专家组数，须能整除 E |
| `topk_grp`、`topk_group` | `int` | 分别对应普通分组、带偏置分组的入选组数，候选专家应足够填满路由槽位 |
| `is_softmax` | `bool`，默认 `True` | 普通分组接口的打分开关，设为 `False` 选用 sigmoid |
| `num_fused_shared_experts` | `int` | 带偏置接口纳入的共享专家数，占用尾部输出槽位。示例为 0 |
| `need_renorm`、`routed_scaling_factor` | `bool`、`float` | 控制入选路由权重归一化和倍率。示例开启归一化，倍率取默认值 1.0 |
| 返回与写回 | 输出缓冲区 | 普通分组返回 `None`。带偏置接口可能返回 `None` 或张量列表，两种调用均从传入的两个输出缓冲区读取结果 |

**调用示例**

每行有 256 个专家，分成 8 组，保留 4 组。给第 0 个专家加上偏置后，它会进入候选，最终权重仍可用原始 sigmoid 分数验证。

```python
import torch
import aiter

M, E, K = 8, 256, 8
scores = torch.linspace(-2, 2, E, device="cuda", dtype=torch.float32).repeat(M, 1)
w = torch.empty((M, K), device="cuda", dtype=torch.float32)
ids = torch.empty((M, K), device="cuda", dtype=torch.int32)
aiter.grouped_topk(scores, w, ids, 8, 4, True, True)
assert (ids >= E - K).all().item()
torch.testing.assert_close(w.sum(1), torch.ones_like(w[:, 0]))

bias = scores.new_zeros(E)
bias[0] = 2.0
aiter.biased_grouped_topk(scores, bias, w, ids, 8, 4, 0, True)
assert (ids == 0).any(dim=1).all().item()
chosen = scores.sigmoid().gather(1, ids.long())
torch.testing.assert_close(w, chosen / chosen.sum(1, keepdim=True), rtol=1e-4, atol=1e-6)
```

### 2.2 路由重排与专家输出归并

#### 2.2.1 `moe_sorting` 与 `moe_sum`

**功能描述**

`moe_sorting` 把同一专家的路由记录排在一起，并将各专家占用的记录数向上补齐到块大小的整数倍。专家计算完成后，若输出已恢复到 `[M, K, H]` 顺序，`aiter.moe_sum` 可沿 K 维求和。路由权重应在求和前乘好。

**参数说明**

| 参数 | 类型与形状 | 说明 |
|---|---|---|
| `topk_ids`、`topk_weights` | 连续 int32、FP32，均为 `[M, K]` | 先传编号，再传权重，顺序与 `fused_topk` 的返回顺序相反 |
| `num_experts`、`model_dim`、`moebuf_dtype` | `int`、`int`、`torch.dtype` | 专家数 E、隐藏维度 H 和工作区元素类型 |
| `block_size` | `int`，默认 `32` | 每个专家单独补齐的路由块大小 |
| `expert_mask` | 可选 int32 `[E]` | 值为 1 表示专家在本卡，0 表示跳过。默认处理全部专家 |
| `moe_sorting` 返回值 | 六元组 | 按下表顺序返回，所有张量与输入位于同一设备 |
| `moe_sum(input, output)` | `[M, K, H]`、`[M, H]` | 两者使用相同浮点类型、同设备和连续布局。结果写入 `output`，返回 `None` |

令 `B=block_size`，`L=M*K+E*B-K` 为分配容量。只有前 `num_valid_ids[0]` 项属于本批次的补齐区域。

| 返回项 | 类型与形状 | 含义 |
|---|---|---|
| `sorted_ids` | int32 `[L]` | 有效路由的低 24 位是 token 编号，高 8 位是该 token 的路由槽位。填充位置可通过低 24 位等于 M 识别 |
| `sorted_weights` | FP32 `[L]` | 与排序后有效路由对应的权重 |
| `sorted_expert_ids` | int32 `[ceil(L/B)]` | 每个路由块对应的专家编号 |
| `num_valid_ids` | int32 `[1]` | 包含填充的路由记录总数 |
| `tokens_positions_per_expert` | int32 `[2*E]` | 前 E 项是各专家的实际记录数，后 E 项是各专家在补齐后序列中的起始偏移 |
| `moe_buf` | `moebuf_dtype [M, H]` | 已清零的工作区 |

**调用示例**

下面先检查路由计数，再用每位专家都输出全 1 向量的情形说明如何加权归并。归一化权重之和为 1，因此每个 token 的聚合结果也是全 1。

```python
import torch
import aiter
from aiter.fused_moe import fused_topk, moe_sorting

M, E, K, H = 8, 256, 8, 1024
x = torch.ones((M, H), dtype=torch.bfloat16, device="cuda")
scores = torch.randn((M, E), dtype=torch.float32, device="cuda")
weights, ids = fused_topk(x, scores, K, True)
sorted_ids, sorted_w, block_ids, padded, meta, buf = moe_sorting(
    ids, weights, E, H, x.dtype, block_size=32
)
assert meta[:E].sum().item() == M * K
assert padded.item() == (((meta[:E] + 31) // 32) * 32).sum().item()
assert buf.shape == (M, H)

expert_out = torch.ones((M, K, H), device="cuda", dtype=torch.float32)
output = torch.empty((M, H), device="cuda", dtype=torch.float32)
aiter.moe_sum(expert_out * weights.unsqueeze(-1), output)
torch.testing.assert_close(output, torch.ones_like(output))
```

### 2.3 显式配置专家前向

#### 2.3.1 `get_aiter_moe_config`

**功能描述**

`aiter.moe` 模块将配置查询、权重重排和前向计算分开。先用实际模型维度、计算类型和量化方式查询配置，再根据返回的 `AiterMoeConfig` 准备权重。门控结构的第一组权重包含 gate 和 up 两个投影，逻辑输出宽度为 `2*I`。

**参数说明**

| 参数 | 类型与默认值 | 说明 |
|---|---|---|
| `M`、`E`、`top_k` | `int` | token 数、专家数、每个 token 的路由数。在本章非专家并行示例中，`top_k=K` |
| `N1`、`N2`、`K` | `int` | 第一次投影输出宽度、第二次投影输出宽度、第一次投影输入宽度。**此接口的形参 `K` 表示输入宽度 H**，门控示例传 `N1=2*I, N2=H, K=H` |
| `dtype` | `torch.dtype` | 查询时使用实际计算类型，如 `torch.bfloat16` |
| `quant_type` | `MoeQuantType` 中的字符串常量 | 非量化用 `W16A16`。INT8 逐通道示例用 `W8A8`。其他模式如 `W4A16`、`W4A8`、`INT8_W8A16`、`FP8_W8A8` 需匹配设备和后端 |
| `block_size` | `int` | 示例传 0 表示逐通道。分组量化按模型的实际分组宽度填写 |
| `activation`、`gated` | `"silu"`、`None` | 默认根据激活函数推断门控。非门控结构如 `"relu2"` 使用 `N1=I` |
| `spec_sol_type`、`use_shuffle` | `None`、`0` | 默认自动选择。指定 `MoeSolutionType` 后只查该后端。`use_shuffle` 用于 ASM 权重布局匹配 |
| 返回值 | `(status, moe_cfg)` | 先检查 `status`。为 `False` 时没有匹配配置。成功时读取 `solution_type`、`quant_type`、`dtype` 和两个重排标志，`config` 保留给后端使用 |

#### 2.3.2 `aiter_moe_shfl_weight` 与 `aiter_moe`

**功能描述**

若 `moe_cfg.need_shuffle` 为真，用 `aiter_moe_shfl_weight(w1, w2, moe_cfg, block_shape=None)` 从原始权重生成与该配置配套的权重对。若 `moe_cfg.need_shuffle_scale` 为真，还需用 `aiter_moe_shfl_scale(w1_scale, w2_scale, moe_cfg)` 处理两组缩放系数。保留原始权重，配置变化时重新确认布局。

**参数说明**

| `aiter_moe` 参数 | 类型与形状 | 说明 |
|---|---|---|
| `hidden_states` | 浮点张量 `[M, H]` | 示例输入为 BF16 |
| `w1`、`w2` | 门控结构逻辑形状 `[E, 2*I, H]`、`[E, H, I]` | 第一组权重生成 gate 和 up，第二组投影回 H。若需要重排，传准备后的张量 |
| `topk_weights`、`topk_ids` | FP32、int32，均为 `[M, K]` | 与第 2.1 节返回顺序相同 |
| `moe_config` | `AiterMoeConfig` | 与当前形状、计算类型和权重布局匹配的查询结果 |
| `inplace`、`activation` | `False`、`"silu"` | 默认保留输入。选择的激活函数应与配置一致 |
| `w1_scale`、`w2_scale` | 可选浮点张量 | 逐通道 INT8 示例为 FP32 `[E, 2*I, 1]`、`[E, H, 1]` |
| `w1_zp`、`w2_zp`、`a1_scale`、`a2_scale` | 可选张量 | 分别是两组权重零点和两次投影的激活缩放系数，根据量化格式提供 |
| `block_shape` | 可选列表 | 逐通道用 `None`。分组或分块量化的块形状需与权重及 scale 一致 |
| `global_num_experts`、`expert_map` | `int`、可选 int32 张量 | 专家并行时给出全局专家数和全局编号到本地编号的映射，非本卡专家标为 -1 |
| `routed_scaling_factor` | `float`，默认 `1.0` | 路由结果的缩放倍率。若路由阶段已乘同一倍率，避免重复缩放 |
| `use_weight_shuffle` | `bool`，默认 `False` | 告知 ASM 等后端是否传入了对应的重排布局 |
| `output_dtype` | 可选 `torch.dtype` | 示例使用与激活相同的 dtype。`moe_c` 要求输出类型与计算类型一致 |
| `gemm1_alpha`、`gemm1_limit` | 可选 `float` | 特定激活函数的第一阶段后处理参数 |
| 返回值 | 张量 `[M, H]` | 已聚合的专家输出 |

**调用示例**

下面使用逐通道 INT8 专家权重和 BF16 输入。为便于检查，输入及量化权重都设为 1，两组权重的 scale 分别取 `1/H`、`1/I`。每个专家的两路投影都得到 1，归一化聚合后的期望值约为 `SiLU(1)`。

```python
import torch
from aiter.fused_moe import fused_topk
from aiter.moe import MoeQuantType, get_aiter_moe_config, aiter_moe_shfl_weight, aiter_moe

M, E, H, I, K = 8, 64, 1024, 128, 8
dtype = torch.bfloat16
ok, cfg = get_aiter_moe_config(
    M=M, E=E, N1=2*I, N2=H, K=H, top_k=K,
    block_size=0, dtype=dtype, quant_type=MoeQuantType.W8A8,
)
if not ok:
    raise RuntimeError("当前环境未找到匹配的逐通道 INT8 MoE 配置")

x = torch.ones((M, H), device="cuda", dtype=dtype)
scores = torch.randn((M, E), device="cuda", dtype=torch.float32)
weights, ids = fused_topk(x, scores, K, True)
w1 = torch.ones((E, 2*I, H), device="cuda", dtype=torch.int8)
w2 = torch.ones((E, H, I), device="cuda", dtype=torch.int8)
s1 = torch.full((E, 2*I, 1), 1/H, device="cuda", dtype=torch.float32)
s2 = torch.full((E, H, 1), 1/I, device="cuda", dtype=torch.float32)
p1, p2 = aiter_moe_shfl_weight(w1, w2, cfg) if cfg.need_shuffle else (w1, w2)
y = aiter_moe(
    x, p1, p2, weights, ids, cfg, w1_scale=s1, w2_scale=s2,
    global_num_experts=E, use_weight_shuffle=cfg.need_shuffle, output_dtype=dtype,
)
assert y.shape == x.shape and y.dtype == dtype
torch.testing.assert_close(y.float(), torch.nn.functional.silu(x.float()), rtol=0.02, atol=0.01)
```

#### 2.3.3 后端调用关系

`aiter_moe` 根据 `moe_cfg.solution_type` 调用对应实现。后端接收同一组输入激活、专家权重、路由权重和编号，依次完成专家分配、第一阶段投影、激活、第二阶段投影和结果聚合。各实现对布局及附加参数的要求不同，可通过配置对象确认实际使用的路径。

| 后端 | 实现入口 | 由上层接口处理的差异 |
|---|---|---|
| `moe_c` | `aiter.fused_moe_c.moe_c_fused_experts` | 量化标志、计算类型、权重打包及补齐信息 |
| ASM | `aiter.fused_moe_asm_wna16.fused_experts_asm_impl` | 两阶段方案编号、重排标志、逐通道或分块参数 |
| Triton | `boltops.fused_moe.triton.fused_moe.fused_experts_impl` | 量化模式、块形状与逐通道标志 |
| CK | `aiter.fused_moe_ck.run_fused_experts_ck_impl` | 显式查询 CK 且配置匹配时使用相应方案编号 |

### 2.4 自动选择布局的专家前向

#### 2.4.1 `fused_moe_prepare_weights`

**功能描述**

框架加载模型时，每层调用一次 `fused_moe_prepare_weights`。它从原始权重生成适合该层的布局，并将处理后的缩放系数保存在只读对象 `prepared` 中。只想查询布局时，可从同一模块导入 `describe_fused_moe_layout`，用相同参数查看 `layout`、`reason` 和 `feasible_layouts`。

**参数说明**

| 参数 | 类型与默认值 | 说明 |
|---|---|---|
| `w1`、`w2` | 原始专家权重 | 非量化门控示例为 BF16 `[E, 2*I, H]`、`[E, H, I]` |
| `quant_type`、`activation` | 量化类型、激活函数 | 示例用 `QuantType.No` 与 `ActivationType.Silu`。与随后调用的 `fused_moe` 保持一致 |
| `w1_scale`、`w2_scale` | 可选张量 | 有量化时按模型提供。若每位专家只有一个权重 scale，准备阶段可按需将它展开到输出通道 |
| `dtype`、`topk` | `torch.bfloat16`、`8` | 实际计算类型和路由编号的列数。若已拼入共享专家，按拼接后的列数计算 |
| `expert_mask` | 可选 int32 `[E]` | 专家并行使用全局 0/1 掩码，本地权重只存掩码为 1 的专家 |
| `backend`、`max_num_tokens` | `"auto"`、`None` | 默认自动决定布局，可给出预期 token 数上限 |
| `block_size_M`、`splitk` | `None`、`0` | 可选的分块设置，前向时保持一致 |
| `quant_type_a`、`quant_dtype_a` | 默认 `None` | 分别指定激活量化方式与量化数据类型 |
| 返回值 | `(w1p, w2p, prepared)` | 前两项是运行时权重，`prepared.layout` 为 `raw`、`asm_shuffle` 或 `marlin`。原始布局可直接复用输入权重 |

#### 2.4.2 `fused_moe`

**功能描述**

前向时将返回的两组权重和 `prepared` 一起传入，复用准备阶段的布局与 scale。可直接使用原始布局的场景，也可以将原始 `w1`、`w2` 及相应 scale 直接传给 `fused_moe` 并省略 `prepared`。运行时不会临时重排权重。更新模型权重或变更量化和路由配置后，请用对应的原始权重重新准备。

**参数说明**

| 参数 | 类型与形状 | 说明 |
|---|---|---|
| `hidden_states`、`w1`、`w2` | 激活 `[M, H]`、两组专家权重 | 激活使用 FP16 或 BF16。准备过的权重与 `prepared` 成套使用 |
| `topk_weight`、`topk_ids` | FP32、int32，均为 `[M, K]` | 权重形参使用单数 `topk_weight` |
| `prepared` | 仅限关键字，默认 `None` | 如果传入，缩放系数由它提供，不能再传 `w1_scale`、`w2_scale` |
| `expert_mask`、`activation`、`quant_type`、`dtype` | 与准备阶段一致 | `expert_mask` 为 0/1 掩码，与第 2.3 节的 `expert_map` 用途不同。省略 `dtype` 时沿用激活类型 |
| `a1_scale`、`a2_scale`、`w1_zp`、`w2_zp` | 可选张量 | 两阶段激活缩放系数与权重零点，权重零点成对传入 |
| `output` | 可选连续张量 `[M, H]` | 与输入同设备，dtype 与输出类型一致 |
| 返回值 | 张量 `[M, H]` | 如提供 `output`，写入并返回该张量 |

**调用示例**

下面以 BF16 门控模型为例。权重只准备一次，实际部署时可对不同批次复用准备结果。

```python
import torch
from aiter import ActivationType, QuantType
from aiter.fused_moe import fused_moe, fused_topk
from aiter.fused_moe_layout import fused_moe_prepare_weights

M, E, H, I, K = 8, 64, 1024, 128, 8
dtype = torch.bfloat16
w1 = torch.full((E, 2*I, H), 1/H, dtype=dtype, device="cuda")
w2 = torch.full((E, H, I), 1/I, dtype=dtype, device="cuda")
options = dict(quant_type=QuantType.No, activation=ActivationType.Silu, dtype=dtype)
p1, p2, prepared = fused_moe_prepare_weights(w1, w2, topk=K, **options)

x = torch.ones((M, H), dtype=dtype, device="cuda")
scores = torch.randn((M, E), dtype=torch.float32, device="cuda")
weights, ids = fused_topk(x, scores, K, True)
y = fused_moe(x, p1, p2, weights, ids, prepared=prepared, **options)
assert y.shape == x.shape and y.dtype == dtype
torch.testing.assert_close(y.float(), torch.nn.functional.silu(x.float()), rtol=0.02, atol=0.01)
```

<a id="norm"></a>

## 3. 归一化与 RoPE

归一化的范围由最后一维的含义决定。设 `M` 为 token 数，`N` 为特征宽度，`H` 为注意力头数，`D` 为每个头的维度。除特别说明外，同一示例中的输入、权重和输出使用同一设备上的连续张量。

| 任务 | 入口 | 结果位置 |
|---|---|---|
| 整行或逐头归一化 | `layernorm2d_fwd`、`rms_norm`、`rmsnorm2d_fwd`、`head_rms_norm` | 返回新张量 |
| 训练时保留反向所需数据 | `rmsnorm_forward` 或 `rmsnorm_forward_autograd` | 显式获取统计量或由 autograd 保存 |
| 相加残差后做 RMSNorm | `rmsnorm2d_fwd_with_add`、`fused_add_rms_norm_cu` | 写入独立缓冲区或覆盖原输入 |
| 归一化后直接量化 | `rmsnorm_quant`、`add_rmsnorm_quant` 以及逐行动态量化接口 | 写入量化数据、scale 和可选残差 |
| 分别归一化 Q 和 K | `fused_qk_rmsnorm` | 写入两个输出缓冲区 |
| 应用旋转位置编码 | `rope_cached_2c_fwd_inplace`、`fused_rmsnorm_rope_op`、`fused_qk_rmsnorm_rope`、`fuse_rms_mrope` | 按输入布局和是否融合归一化选择 |

### 3.1 LayerNorm、RMSNorm 与逐头归一化

#### 功能描述

`aiter.layernorm2d_fwd` 先对每行减去均值，再按标准差归一化，最后乘 `weight`、加 `bias`。`aiter.rms_norm` 与 `aiter.rmsnorm2d_fwd` 使用相同的 RMSNorm 计算，即 `x * rsqrt(mean(x²) + epsilon) * weight`。

当多个头并排存放在一行时，`aiter.head_rms_norm` 将每行分成 `H` 组，每组独立计算均方根。以 `N=1024`、`D=128` 为例，每行使用 8 个归一化因子。

#### 参数说明

| 参数 | 类型或默认值 | 说明 |
|---|---|---|
| `input` | FP16 或 BF16，`[M, N]` | 每行对应一个 token。 |
| `weight` | 同输入类型，`[N]` | 每个通道的缩放权重。逐头归一化也传入完整的 `[H*D]` 权重。 |
| `bias`、`x_bias` | 同输入类型，`[N]` | 仅用于 LayerNorm。`bias` 加在归一化和缩放之后。`x_bias=None`，传入时先加到输入上。 |
| `epsilon` | `float` | 加在方差或均方值上的稳定项。 |
| `norm_head_dim` | 正整数 | 仅用于 `head_rms_norm`。指定 `D`，要求 `N` 是 `D` 的整数倍。 |
| 返回值 | Tensor，`[M, N]` | 四个入口都返回与输入同形状、同类型的结果。 |

#### 调用示例

```python
import torch
import torch.nn.functional as F
import aiter

M, N, D = 8, 1024, 128
x = torch.randn(M, N, dtype=torch.float16, device="cuda")
w = torch.ones(N, dtype=x.dtype, device=x.device)
bias = torch.zeros_like(w)
eps = 1e-5
ln = aiter.layernorm2d_fwd(x, w, bias, eps)
rms = aiter.rms_norm(x, w, eps)
rms2d = aiter.rmsnorm2d_fwd(x, w, eps)
heads = aiter.head_rms_norm(x, w, eps, D)

torch.testing.assert_close(ln, F.layer_norm(x, (N,), w, bias, eps),
                           rtol=0.01, atol=0.01)
torch.testing.assert_close(rms, rms2d)
xh = x.float().reshape(M, N // D, D)
ref = xh * torch.rsqrt(xh.square().mean(-1, keepdim=True) + eps)
torch.testing.assert_close(heads.float(), ref.reshape(M, N) * w.float(),
                           rtol=0.01, atol=0.01)
```

### 3.2 RMSNorm 前向与反向

#### 功能描述

由 PyTorch 管理梯度时使用 `aiter.rmsnorm_forward_autograd`，其返回值只有归一化结果。需要自己组织反向计算时，调用 `aiter.rmsnorm_forward` 取得 `y` 和 `rstd`，再把前向保存的 `x`、`rstd` 和 `weight` 传给 `aiter.rmsnorm_backward_autograd`。

#### 参数说明

| 参数 | 类型或默认值 | 说明 |
|---|---|---|
| `x`、`weight` | FP16 或 BF16，`[M, N]`、`[N]` | 同类型。该组前向接口要求 `N >= 64`。 |
| `eps` 或 `epsilon` | `float` | `rmsnorm_forward` 使用 `eps`，自动求导接口使用 `epsilon`。 |
| `training` | `bool` | 显式前向必传，自动求导入口默认为 `True`。需反向计算时设为 `True`。 |
| `grad`、`rstd` | 与 `y` 同形状同类型、FP32 `[M]` | 分别为上游梯度和每行保存的 `1/sqrt(mean(x²)+eps)`。 |
| 前向返回值 | `(y, rstd)` 或 `y` | 显式前向固定返回二元组，`training=False` 时 `rstd` 为空。自动求导入口只返回 `y`。 |
| 反向返回值 | `(dx, dweight)` | 显式反向返回输入梯度和权重梯度。自动求导时从对应叶子张量的 `.grad` 读取。 |

#### 调用示例

```python
import torch
import aiter

x = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
w = torch.ones(x.shape[1], dtype=x.dtype, device=x.device)
eps = 1e-5
dy = torch.randn_like(x)

y, rstd = aiter.rmsnorm_forward(x, w, eps, training=True)
assert rstd.shape == (x.shape[0],) and rstd.dtype == torch.float32
dx, dw = aiter.rmsnorm_backward_autograd(dy, x, rstd, w)

x.requires_grad_()
w.requires_grad_()
y_auto = aiter.rmsnorm_forward_autograd(x, w, eps, training=True)
y_auto.backward(dy)
torch.testing.assert_close(y_auto.detach(), y)
torch.testing.assert_close(x.grad, dx, rtol=0.01, atol=0.01)
torch.testing.assert_close(w.grad, dw, rtol=0.01, atol=0.01)
```

### 3.3 残差相加与 RMSNorm

#### 功能描述

两种调用都先计算 `z = input + residual_in`，再计算 `RMSNorm(z)`。需要保留原始输入时使用 `aiter.rmsnorm2d_fwd_with_add`。允许覆盖输入时可用 `aiter.fused_add_rms_norm_cu` 节省两个输出缓冲区。

#### 参数说明

| 参数 | 类型或默认值 | 说明 |
|---|---|---|
| `input`、`residual_in` | FP16 或 BF16，`[M, N]` | 形状和类型相同。原地接口分别写回归一化结果与相加后的残差。 |
| `out`、`residual_out` | 同输入类型，`[M, N]` | 独立输出接口中分别保存归一化结果和 `z`。 |
| `weight`、`epsilon` | 同输入类型 `[N]`、`float` | 归一化权重与稳定项。 |
| 返回值 | `None` | 结果写入上面指定的两块内存。 |

#### 调用示例

```python
import torch
import aiter

x = torch.randn(8, 1024, device="cuda", dtype=torch.float16)
r = torch.randn_like(x)
w = torch.ones(x.shape[1], device=x.device, dtype=x.dtype)
y, z = torch.empty_like(x), torch.empty_like(r)
aiter.rmsnorm2d_fwd_with_add(y, x, r, z, w, 1e-5)
torch.testing.assert_close(z, x + r)

x_inplace, r_inplace = x.clone(), r.clone()
aiter.fused_add_rms_norm_cu(x_inplace, r_inplace, w, 1e-5)
torch.testing.assert_close(r_inplace, z)
torch.testing.assert_close(x_inplace, y, rtol=0.01, atol=0.01)
```

### 3.4 RMSNorm 与动态量化

#### 功能描述

`aiter.rmsnorm2d_fwd_with_dynamicquant` 和 `aiter.rmsnorm2d_fwd_with_add_dynamicquant` 逐行量化。`aiter.rmsnorm_quant` 和 `aiter.add_rmsnorm_quant` 还支持把一行划分成多组，分别计算 scale。带残差的入口同时保存相加后的浮点张量，供下一层使用。

#### 参数说明

| 参数 | 类型或默认值 | 说明 |
|---|---|---|
| `input`、`weight`、`epsilon` | FP16 或 BF16 `[M, N]`、同类型 `[N]`、`float` | 输入、权重和稳定项。`rmsnorm_quant` 与 `add_rmsnorm_quant` 要求 `N <= 8192`。 |
| `residual_in`、`residual_out` | 与输入同形状同类型 | 只在带残差的两个入口中传入，分别表示原始残差与相加结果。 |
| `out` | 量化数据 `[M, N]` | 例中使用 INT8。`rmsnorm_quant` 与 `add_rmsnorm_quant` 在支持 FP8 的环境也可写入 E4M3FN。 |
| `yscale` 或 `scale` | FP32 | 逐行时预分配 `[M, 1]`。按大小为 `G` 的组量化时，默认布局为 `[M, N/G]`。 |
| `group_size` | `0` | 后两个入口的可选参数。0 表示逐行，分组时选能整除 `N` 的受支持组长，如 32 或 128。 |
| `shuffle_scale`、`gemma_norm` | 均为 `False` | 后两个入口可设置。分组时开启 `shuffle_scale` 将 FP32 scale 按 `[N/G, M]` 写回。`gemma_norm=True` 使用 `1 + weight`。 |
| 返回值 | `None` | 将结果写入 `out`、缩放因子缓冲和可选的 `residual_out`。 |

#### 调用示例

下面保持相同的输入宽度。逐行量化需要 1 个 scale，分组量化需要 8 个。示例依次复用输出缓冲区，复用前先检查结果。

```python
import torch
import aiter

M, N, G = 8, 1024, 128
x = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
r, z = torch.randn_like(x), torch.empty_like(x)
w = torch.ones(N, device=x.device, dtype=x.dtype)
out = torch.empty_like(x, dtype=torch.int8)
s = torch.empty(M, 1, device=x.device, dtype=torch.float32)
sg = torch.empty(M, N // G, device=x.device, dtype=torch.float32)

aiter.rmsnorm2d_fwd_with_dynamicquant(out, x, s, w, 1e-5)
assert (s > 0).all() and out.dtype == torch.int8
aiter.rmsnorm2d_fwd_with_add_dynamicquant(out, x, r, z, s, w, 1e-5)
torch.testing.assert_close(z, x + r)
aiter.rmsnorm_quant(out, x, sg, w, 1e-5, group_size=G)
assert (sg > 0).all()
z.fill_(float("nan"))
sg.fill_(float("nan"))
aiter.add_rmsnorm_quant(out, x, r, z, sg, w, 1e-5, group_size=G)
torch.testing.assert_close(z, x + r)
assert torch.isfinite(sg).all() and (sg > 0).all()
```

### 3.5 Q 和 K 独立归一化

#### 功能描述

`aiter.fused_qk_rmsnorm` 对 Q 和 K 分别使用各自的行宽、权重和稳定项。适合直接接收 QKV 投影拆出的两个二维视图。调用公开入口时准备两个输出缓冲区。

#### 参数说明

| 参数 | 类型或默认值 | 说明 |
|---|---|---|
| `q`、`k` | FP16 或 BF16，`[M, Nq]`、`[M, Nk]` | 两者行数相同，末维连续，宽度可以不同。 |
| `q_weight`、`k_weight` | 同输入类型，`[Nq]`、`[Nk]` | 分别对 Q、K 各自的整行做缩放。 |
| `q_epsilon`、`k_epsilon` | `float` | 建议分别显式传入两个稳定项。 |
| `q_out_quantized`、`k_out` | 分别与 `q`、`k` 同形状同类型 | 保留 `quant_type=None` 的非量化用法。参数 `q_out_quantized` 在此处存放浮点 Q 结果。 |
| 返回值 | `None` | 从两个预分配缓冲区读取归一化结果。 |

#### 调用示例

```python
import torch
import aiter

qkv = torch.randn(4, 2048, device="cuda", dtype=torch.float16)
q, k, v = qkv.split([1024, 512, 512], dim=-1)
wq = torch.ones(1024, device=q.device, dtype=q.dtype)
wk = torch.ones(512, device=k.device, dtype=k.dtype)
qo, ko = torch.empty_like(q), torch.empty_like(k)
aiter.fused_qk_rmsnorm(
    q_out_quantized=qo, q=q, q_weight=wq, q_epsilon=1e-5,
    k_out=ko, k=k, k_weight=wk, k_epsilon=1e-5,
)
for src, dst in [(q, qo), (k, ko)]:
    ref = src.float() * torch.rsqrt(src.float().square().mean(-1, keepdim=True) + 1e-5)
    torch.testing.assert_close(dst.float(), ref, rtol=0.01, atol=0.01)
```

### 3.6 复用三角函数表的原地 RoPE

#### 功能描述

`aiter.rope_cached_2c_fwd_inplace` 让两个序列优先的张量共用已计算好的余弦表和正弦表。旋转结果分别写回两个输入，适用于只需要位置编码的 Q、K。

#### 参数说明

| 参数 | 类型或默认值 | 说明 |
|---|---|---|
| `input_x`、`input_y` | FP16 或 BF16，`[S, B, Hx, D]`、`[S, B, Hy, D]` | `S` 是序列长度，`B` 是批大小。头数可以不同，其他维度相同。 |
| `cos`、`sin` | 同类型的两张表，`[S, 1, 1, F]` | 示例用 FP16。表沿批维和头维共享。 |
| `rotate_style` | `0` 或 `1` | 0 按前后半维度配对（NeoX），1 按相邻奇偶维度配对（GPT-J）。 |
| `reuse_freqs_front_part` | `bool` | `True` 时旋转宽度为 `2*F`，每对通道复用一个频率。`False` 时旋转宽度为 `F`。 |
| `nope_first` | `bool` | 旋转宽度小于 `D` 时，`True` 保留前段不动，`False` 保留后段不动。 |
| 返回值 | `None` | 调用后直接使用 `input_x` 与 `input_y`。 |

#### 调用示例

用余弦为 0、正弦为 1 的表旋转 90°。前后半向量组成的数对 `(a, b)` 应变为 `(-b, a)`。

```python
import torch
import aiter

q = torch.ones(8, 1, 4, 128, device="cuda", dtype=torch.float16)
k = torch.ones(8, 1, 2, 128, device=q.device, dtype=q.dtype)
cos = torch.zeros(8, 1, 1, 64, device=q.device, dtype=q.dtype)
sin = torch.ones_like(cos)
result = aiter.rope_cached_2c_fwd_inplace(q, k, cos, sin, 0, True, False)
assert result is None
for x in (q, k):
    assert (x[..., :64] == -1).all() and (x[..., 64:] == 1).all()
```

### 3.7 融合 RMSNorm 与 RoPE

#### 功能描述

单个 Q 或 K 使用 `aiter.fused_rmsnorm_rope_op`。当 Q 和 K 的形状相同时，`aiter.fused_qk_rmsnorm_rope` 可在一次调用中完成两者的处理。两种入口都沿每个头的最后一维归一化，乘权重后将相邻元素配成复数并旋转。中间计算使用 FP32，最终输出 BF16。此组接口用于推理。

#### 参数说明

| 参数 | 类型或默认值 | 说明 |
|---|---|---|
| `input` 或 `q`、`k` | BF16，`[B, S, H, 128]` | 批维在前。允许从融合 QKV 中拆出的非连续视图，要求 `stride(-1) == 1`。双输入的形状必须相同。 |
| `input_weight` 或 `q_weight`、`k_weight` | 连续 BF16，`[128]` | 同一输入的所有头共用一组权重。 |
| `freqs` | 连续 FP32，`[L, 128]` | `L >= S`。每行 64 组交替存放的余弦和正弦值，两路输入共享。 |
| `eps` | `1e-6` | 非负的稳定项。 |
| 返回值 | Tensor 或二元组 | 单输入返回与输入同形状同类型的结果。双输入返回 `(q_output, k_output)`。兼容接口 `aiter.fused_rmsnorm_rope` 将结果写入第 4 个参数 `output`，返回 `None`。 |

#### 调用示例

下例从融合 QKV 投影取出 Q、K，直接用视图计算。单输入的函数式接口和预分配接口分别用于核对 Q、K 的结果。

```python
import torch
import aiter

B, S, H, D = 1, 16, 4, 128
qkv = torch.randn(B, S, 3 * H * D, device="cuda", dtype=torch.bfloat16)
q, k, v = [part.unflatten(-1, (H, D)) for part in qkv.chunk(3, dim=-1)]
assert not q.is_contiguous() and q.stride(-1) == 1
wq = torch.ones(D, device=q.device, dtype=q.dtype)
wk = torch.ones_like(wq)
pos = torch.arange(S, device=q.device, dtype=torch.float32)
inv_freq = 10000.0 ** (-torch.arange(0, D, 2, device=q.device).float() / D)
angles = pos[:, None] * inv_freq[None, :]
freqs = torch.stack((angles.cos(), angles.sin()), dim=-1).flatten(1).contiguous()

with torch.inference_mode():
    qo, ko = aiter.fused_qk_rmsnorm_rope(q, k, wq, wk, freqs)
    q_single = aiter.fused_rmsnorm_rope_op(q, wq, freqs)
    k_buffer = torch.empty_like(k)
    aiter.fused_rmsnorm_rope(k, wk, freqs, k_buffer)
    torch.testing.assert_close(qo, q_single, rtol=0.02, atol=0.02)
    torch.testing.assert_close(ko, k_buffer, rtol=0.02, atol=0.02)
```

#### 使用 torch.compile

先在计算图外调用 `aiter.load_fused_rmsnorm_rope_ops()` 注册函数式算子。随后可在图内使用 `torch.ops.aiter.fused_rmsnorm_rope` 或 `torch.ops.aiter.fused_qk_rmsnorm_rope`。下例固定输入形状，用同一份频率表对比编译前后的结果。

```python
import torch
import aiter

aiter.load_fused_rmsnorm_rope_ops()

def rotate(q, k, wq, wk, freqs):
    return torch.ops.aiter.fused_qk_rmsnorm_rope(q, k, wq, wk, freqs, 1e-6)

q = torch.randn(1, 16, 4, 128, device="cuda", dtype=torch.bfloat16)
k = torch.randn_like(q)
wq = torch.ones(128, device=q.device, dtype=q.dtype)
wk = torch.ones_like(wq)
freqs = torch.zeros(16, 128, device=q.device, dtype=torch.float32)
freqs[:, 0::2] = 1.0
with torch.inference_mode():
    ref = rotate(q, k, wq, wk, freqs)
    compiled = torch.compile(rotate, fullgraph=True, dynamic=False)
    result = compiled(q, k, wq, wk, freqs)
    torch.testing.assert_close(result, ref, rtol=0.02, atol=0.02)
```

### 3.8 多模态旋转位置编码 fuse_rms_mrope

#### 功能描述

对多模态序列，`fuse_rms_mrope` 先按需加入残差，再按头做 RMSNorm，最后按时间、高度、宽度三组位置计算旋转。Q、K 可以有不同的头数，旋转配对使用每个头的前后两半。

#### 参数说明

| 参数 | 类型或默认值 | 说明 |
|---|---|---|
| `q`、`k` | `[T, Hq*D]`、`[T, Hk*D]` | `T` 为 token 数。示例使用连续 BF16，所有张量的类型须相同。 |
| `cos`、`sin` | `[3, T, D/2]` | 第 0 维依次为时间、高度、宽度。 |
| `mrope_section`、`head_size` | 三个非负整数的列表、整数 | 三段长度之和为 `D/2`，`D=head_size` 可取 64 或 128。 |
| `is_interleaved` | `bool` | `False` 时按三段连续选取频率。`True` 时在各段指定的范围内交错选取高度和宽度频率，其他位置使用时间频率。 |
| `weight_q`、`weight_k` | `[D]` | Q、K 的逐头归一化权重。 |
| `residual_q`、`residual_k` | 默认为 `None` | 成对传入或同时省略。形状分别与 Q、K 一致，算子只读取残差。 |
| `epsilon` | `1e-6` | 大于 0 的稳定项。 |
| 返回值 | `None` | 两路结果分别写回 `q` 和 `k`。 |

#### 调用示例

下面用 8 个 token 的三维坐标构造分段旋转表。每个头的 64 对通道中，前 16 对使用时间位置，其后各 24 对分别使用高度、宽度位置。

```python
import torch
from aiter.ops.fuse_rms_mrope import fuse_rms_mrope

T, D = 8, 128
q = torch.randn(T, 4 * D, device="cuda", dtype=torch.bfloat16)
k = torch.randn(T, D, device=q.device, dtype=q.dtype)
wq = torch.ones(D, device=q.device, dtype=q.dtype)
wk = torch.ones_like(wq)
i = torch.arange(T, device=q.device)
positions = torch.stack((i // 4, (i // 2) % 2, i % 2)).float()
inv_freq = 10000.0 ** (-torch.arange(0, D, 2, device=q.device).float() / D)
angles = positions[..., None] * inv_freq
cos, sin = angles.cos().to(q.dtype), angles.sin().to(q.dtype)
q0, k0 = q.clone(), k.clone()
with torch.inference_mode():
    fuse_rms_mrope(q, k, cos, sin, [16, 24, 24], D, False, wq, wk)
assert not torch.equal(q, q0) and not torch.equal(k, k0)
assert torch.isfinite(q).all() and torch.isfinite(k).all()
```

<a id="activation"></a>

## 4. 激活

| 输入和任务 | 接口 | 输出 |
|---|---|---|
| 已拼接的门控分支和上投影分支 | `silu_and_mul` | 写入半宽张量 |
| 两路投影先相加，再执行门控激活 | `add_swiglu` | 返回可求导张量 |
| token 已按专家连续排列 | `moe_swiglu_dynamic_quant` 及其包装函数 | INT8 激活和逐 token 缩放因子 |
| 每行 logits 转换为概率 | `softmax`、`softmax_out` | 与输入同形状的概率矩阵 |

### 4.1 门控激活 silu_and_mul

#### 功能描述

`aiter.silu_and_mul(out, input, limit=0.0)` 将 `input` 的前一半作为 gate，后一半作为 up，逐元素计算 `SiLU(gate) * up`。完整调用和数值校验见 [1.4](#quickstart)。

#### 参数说明

| 参数 | 类型或默认值 | 说明 |
|---|---|---|
| `input` | 连续 FP16 或 BF16，`[..., 2*D]` | 最后一维按前后两半存放 |
| `limit` | `float`，默认 `0.0` | 0 表示不裁剪。为正时，对 gate 限制上界，对 up 裁剪到 `[-limit, limit]` |
| `out` | 连续张量，`[..., D]` | 与输入同类型、同设备，存储不重叠。函数返回 `None` |

### 4.2 先相加再激活 add_swiglu

#### 功能描述

适合主干投影与已缩放的 LoRA 增量。先计算 `base + delta`，再对结果执行门控激活。支持对一路或两路输入做一阶求导。

#### 参数说明

| 参数 | 类型或形状 | 说明 |
|---|---|---|
| `base`、`delta` | 连续 FP16 或 BF16，`[..., 2*D]` | 至少二维，两者形状和类型相同，`D > 0` |
| 返回值 | 同类型，`[..., D]` | 不修改输入 |

#### 调用示例

```python
import torch
from aiter.ops.triton.add_swiglu import add_swiglu

base = torch.randn(128, 512, device="cuda", dtype=torch.bfloat16)
delta = torch.randn_like(base).requires_grad_()
y = add_swiglu(base, delta)
y.float().sum().backward()
assert y.shape == (128, 256) and delta.grad.shape == base.shape
```

### 4.3 按专家执行 SwiGLU 和动态量化

#### 功能描述

`moe_swiglu_dynamic_quant` 对每行计算门控激活，乘以所属专家的平滑系数，再按行量化到 INT8。上游应先将同一专家的 token 排到一起。已有输出缓冲时直接调用原接口，需要自动分配时用 `moe_swiglu_dynamic_quant_wrapper`。

#### 参数说明

| 参数 | 类型或形状 | 说明 |
|---|---|---|
| `scatter_tokens` | FP16 或 BF16，`[T, 2*D]` | 各专家的 token 行，按 gate、up 顺序拼接 |
| `smooth` | FP32，`[E, D]` | 各专家逐通道平滑系数 |
| `experts_tokens_count`、`experts_tokens_start` | int32，各 `[E]` | 各专家的行数和起始行，行区间应覆盖输入且互不重叠 |
| `beta` | `float` | 保留参数。直接调用传 `1.0`，包装函数默认 `1.0` |
| `output`、`scales` | INT8 `[T, D]`、FP32 `[T]` | 直接调用写回两者并返回 `None`。包装函数返回 `(output, scales)`，反量化时按行乘 `scales[:, None]` |

#### 调用示例

下面 4 个专家各接收 64 行。两次调用展示两种输出管理方式，实际使用时选其一。

```python
import torch
import aiter

x = torch.ones(256, 1024, dtype=torch.float16, device="cuda")
smooth = torch.ones(4, 512, dtype=torch.float32, device=x.device)
counts = torch.full((4,), 64, dtype=torch.int32, device=x.device)
starts = torch.arange(4, dtype=torch.int32, device=x.device) * 64
q, s = aiter.moe_swiglu_dynamic_quant_wrapper(x, smooth, counts, starts)
dst, scales = torch.empty_like(q), torch.empty_like(s)
aiter.moe_swiglu_dynamic_quant(x, smooth, counts, starts, dst, scales, 1.0)
torch.testing.assert_close(dst, q)
torch.testing.assert_close(scales, s)
```

### 4.4 Softmax

#### 功能描述

沿二维输入的最后一维计算归一化概率。需要截断采样时，可把结果交给[采样接口](#sampling)。

#### 参数说明

| 参数 | 类型或默认值 | 说明 |
|---|---|---|
| `input` | 连续 FP16、BF16 或 FP32，`[B, D]` | `1 ≤ D ≤ 524288`，以 FP32 做中间计算，仅支持前向 |
| `dim` | `int`，默认 `-1` | 可用 `-1` 或 `1` |
| `out` | 与输入同形状、同类型的连续张量 | 不与输入重叠。`softmax` 接受可选关键字 `out` 并返回结果。`softmax_out` 的第一个参数为必传输出，返回 `None` |

#### 调用示例

```python
import torch
import aiter

x = torch.randn(2, 256, dtype=torch.float32, device="cuda")
p = aiter.softmax(x, dim=-1)
buf = torch.empty_like(x)
aiter.softmax_out(buf, x, dim=-1)
torch.testing.assert_close(buf, p)
torch.testing.assert_close(p.sum(dim=1), torch.ones(2, device=x.device))
```

<a id="topk"></a>

## 5. TopK 与索引

| 任务 | 调用入口 | 得到的索引 |
|---|---|---|
| 取最大或最小的 K 个值，复用缓冲 | `topk_plain` | 全行模式下为原始列号，同时写回分数 |
| 为各行指定不同区间 | `topk_per_row_prefill`、`topk_per_row_decode` | 相对于每行有效区间的局部位置 |
| 根据组分数选择整组 token | `kpool_topk` | 展开后的 token 位置，支持附加地址映射 |
| 选择候选并转换为缓存地址 | `fast_topk_v2` 和两种 `fast_topk_transform` 接口 | 分别为局部索引、页表映射结果或拼接位置 |

如需按门控分数选择 MoE 专家，请参阅 [MoE 路由](#moe)。本章示例按索引集合核对结果，不依赖返回顺序。

### 5.1 通用选择 topk_plain

#### 功能描述

对二维张量的每一行选择 K 个元素。`largest=True` 选择较大的值，`False` 选择较小的值。

#### 参数说明

| 参数 | 类型或形状 | 说明 |
|---|---|---|
| `x` | FP16、BF16 或 FP32，`[B, N]` | 示例使用行优先的连续输入 |
| `topk_ids`、`topk_out` | int32 和输入类型，各 `[B, K]` | 先传索引缓冲，再传值缓冲。函数写入两者，返回 `None` |
| `topk`、`largest` | `int`、`bool` | K 不超过行内有效元素数 |
| `rowStarts`、`rowEnds` | int32，各 `[B]` | 每行的起点和不含末端的终点。整行选择时显式传两个空 int32 张量 |
| `stride0`、`stride1` | `int`，默认 `-1`、`1` | 行和列的元素步长。默认行步长取 N |

#### 调用示例

```python
import torch
from aiter.ops.topk_plain import topk_plain

x = torch.arange(4096, dtype=torch.float32, device="cuda").repeat(2, 1)
ids = torch.empty(2, 64, dtype=torch.int32, device=x.device)
values = torch.empty(2, 64, dtype=x.dtype, device=x.device)
empty = torch.empty(0, dtype=torch.int32, device=x.device)
topk_plain(x, ids, values, 64, True, empty, empty, -1, 1)
torch.testing.assert_close(values, x.gather(1, ids.long()))
torch.testing.assert_close(values.sort().values, x[:, -64:])
```

### 5.2 逐行 TopK 的预填充与解码

#### 功能描述

两个入口都选最大的 2048 个位置。预填充时每行指定自己的区间，解码时按请求长度展开多行。仅取索引时，长度不足 2048 的行用 `-1` 补齐，访问原张量前应过滤这些位置。

#### 参数说明

| 参数 | 类型或形状 | 说明 |
|---|---|---|
| `logits` | FP32，`[R, N]` | R 行分数。需要返回值时使用列连续的输入 |
| `row_starts`、`row_ends` | int32，各 `[R]` | 预填充选择 `[start, end)`，有效索引加上 `start` 才是原列号 |
| `return_values` | `bool`，默认 `False` | 预填充返回 `(indices, values)`，未请求分数时 `values` 为 `None` |
| `next_n`、`seq_lens` | 正整数、int32 `[B]` | 解码时 `R=B*next_n`。每个请求从长度 `L-next_n+1` 到 `L` 依次选择，均从第 0 列开始 |
| 返回结果 | int32 `[R, 2048]` | 解码直接返回索引。预填充可选的分数为同形状 FP32 |

#### 调用示例

```python
import torch
from aiter.ops.topk_per_row import topk_per_row_prefill, topk_per_row_decode

x = torch.arange(4096, dtype=torch.float32, device="cuda").repeat(2, 1)
starts = torch.tensor([0, 256], dtype=torch.int32, device=x.device)
ends = torch.tensor([3072, 4096], dtype=torch.int32, device=x.device)
idx, vals = topk_per_row_prefill(x, starts, ends, return_values=True)
torch.testing.assert_close(vals, x.gather(1, (idx + starts[:, None]).long()))

# 同一个请求展开两行，有效长度分别为 4095 和 4096。
lengths = torch.tensor([4096], dtype=torch.int32, device=x.device)
ids = topk_per_row_decode(x, 2, lengths)
assert ids.max(dim=1).values.tolist() == [4094, 4095]
```

### 5.3 整组选择 kpool_topk

#### 功能描述

输入每列是一个组的分数。先取 `topk / pool_size` 个组，再把每个组展开成连续的 token 位置。例如每组 16 个 token 时，组 2 对应位置 32 到 47。

#### 参数说明

| 参数 | 类型或形状 | 说明 |
|---|---|---|
| `score`、`lengths` | FP32 `[R, G]`、int32 `[R]` | 每行 G 个组分数，长度按组计 |
| `pool_size`、`topk` | `int` | 组大小大于 1。所需 token 数能被组大小整除，商可为 64、128、160、192、224、256 或 512 |
| `row_starts` | 可选 int32 `[R]` | 每行在组分数中的起点 |
| `page_table`、`topk_indices_offset` | 可选 int32 二维表或逐行偏移 | 选择页表映射或拼接偏移中的一种。`page_table_row_index` 可指定每行对应的页表行号 |
| `seq_lens` | 可选 int32 `[R]` | 以 token 为单位的长度。传入时为不满一组的尾部额外留出 `pool_size-1` 列 |
| 返回值 | int32 张量 | 默认 `[R, topk]`。无效位置填 `-1` |

#### 调用示例

```python
import torch
import aiter

score = torch.arange(256, dtype=torch.float32, device="cuda").view(1, 256)
lengths = torch.tensor([256], dtype=torch.int32, device=score.device)
ids = aiter.kpool_topk(score, lengths, pool_size=16, topk=2048)
# 递增分数选中组 128 到 255，展开后覆盖 token 2048 到 4095。
expected = torch.arange(2048, 4096, dtype=torch.int32, device=score.device)
assert torch.equal(ids[0].sort().values, expected)
```

### 5.4 fast_topk_v2

#### 功能描述

5.4–5.6 节的三个接口用于推理，均分配新输出。分数矩阵的末维须连续，行步长可包含填充。长度、起始位置、前缀和及偏移量都使用同一设备上的连续 int32 张量。

对第 r 行的 `[start_r,start_r+lengths[r])` 区间执行 TopK，返回相对该有效区间的局部位置 j。若需要访问 score，对应列为 `start_r+j`。`row_starts=None` 时 start 为 0，短行直接返回全部有效位置。

本接口固定 K=2048，返回新分配的 int32 `[Q,2048]`。输出不保证排序，同分允许不同合法选择，有效长度不足 K 时其余位置填 `-1`。`row_starts` 不会加到返回索引中。

#### 参数说明

| 参数           | 类型/默认值                      | 说明                          |
| ------------ | --------------------------- | --------------------------- |
| `score`      | FP32 Tensor `[Q,W]`         | 候选分数，列连续                    |
| `lengths`    | int32 Tensor `[Q]`          | 有效长度，须非负                    |
| `topk`       | Python `int`                | 固定 2048                     |
| `row_starts` | int32 Tensor `[Q]` 或 `None` | score 起点，须保证起点非负且起点加长度不超过 W |
| 返回值          | int32 Tensor `[Q,2048]`     | 有效区间内的局部索引，无效槽位 -1          |

#### 调用示例

```python
import torch
from aiter.ops.topk_transform import fast_topk_v2

score = torch.arange(4100, device="cuda", dtype=torch.float32).repeat(2, 1)
lengths = torch.tensor([4096, 1024], device="cuda", dtype=torch.int32)
row_starts = torch.tensor([3, 5], device="cuda", dtype=torch.int32)
indices = fast_topk_v2(score, lengths, 2048, row_starts=row_starts)
# indices 为 int32 [2,2048]，相对各行有效区间编号，第二行尾部填 -1。
assert torch.equal(indices[0].sort().values,
                   torch.arange(2048, 4096, device="cuda", dtype=torch.int32))
assert (indices[1, 1024:] == -1).all()
```

### 5.5 fast_topk_transform_fused

#### 功能描述

面向稀疏注意力的分页 KV cache 候选选择，融合 TopK 选择与 page-size-1 页表映射。第 r 行属于请求 s，选中局部位置 j 后输出 `page_table_size_1[s,j]`。decode 每请求一个 Query，prefill 根据 `cu_seqlens_q` 关联多个 Query，接口不计算 logits，也不执行 KV gather。

本接口固定 K=2048，返回新分配的 int32 `[Q,2048]`。输出不保证排序，同分允许不同合法选择，有效长度不足 K 时其余位置填 `-1`。`row_starts` 只指定 score 的有效区间，不会加到查页表的局部位置中。

#### 参数说明

| 参数                  | 类型/默认值                      | 说明                                                            |
| ------------------- | --------------------------- | ------------------------------------------------------------- |
| `score`             | FP32 Tensor `[Q,W]`         | 候选分数，列连续                                                      |
| `lengths`           | int32 Tensor `[Q]`          | 每行有效长度，须落在 score 有效区间和页表容量内                                   |
| `page_table_size_1` | int32 Tensor `[S,C]`        | 局部 KV 位置到物理编号的页表，page size 必须为 1，列连续，C 覆盖所有有效 KV 位置，不是固定 2048 |
| `cu_seqlens_q`      | int32 Tensor `[S+1]`        | Query 分组前缀和，0 开始、Q 结束、单调不减，S 不超过 Q                            |
| `topk`              | Python `int`                | 固定 2048                                                       |
| `row_starts`        | int32 Tensor `[Q]` 或 `None` | 仅影响 score 读取，查页表不加该起点                                         |
| 返回值                 | int32 Tensor `[Q,2048]`     | 页表映射后的物理编号，填充为 -1                                             |

页表的末维也应连续，`cu_seqlens_q` 使用连续的 int32 张量。当 `row_starts=None` 且 S=Q 时使用 decode 快捷路径，必须保证每请求一个 Query、前缀和为 `[0,1,...,Q]`。所用页编号须有效、非负且不溢出 int32。

#### 调用示例

```python
import torch
from aiter.ops.topk_transform import fast_topk_transform_fused

device = "cuda"
Q, N, K = 2, 4096, 2048
score = torch.arange(N, device=device, dtype=torch.float32).repeat(Q, 1)
lengths = torch.tensor([4096, 3000], device=device, dtype=torch.int32)
# 一请求一个 Query，因此 S=Q，cu_seqlens_q=[0,1,...,Q]。
cu_seqlens_q = torch.arange(Q + 1, device=device, dtype=torch.int32)
# page_size=1，每个有效 KV 位置均有映射，表宽为 N。
pages = torch.arange(N, device=device, dtype=torch.int32)[None, :] * 7
pages = (pages + torch.tensor([[11], [40000]], device=device,
                             dtype=torch.int32)).contiguous()
with torch.inference_mode():
    indices = fast_topk_transform_fused(
        score, lengths, pages, cu_seqlens_q, K,
    )
assert indices.shape == (Q, K) and indices.dtype == torch.int32
for r in range(Q):
    end = int(lengths[r])
    assert torch.equal(indices[r].sort().values, pages[r, end-K:end])
```

### 5.6 fast_topk_transform_ragged_fused

#### 功能描述

面向稀疏注意力的 ragged KV 候选选择，融合 TopK 选择与 ragged KV 拼接地址转换，适用于 prefill / extend。选中第 r 行局部位置 j 后返回 `topk_indices_offset[r]+j`。offset 是真实 KV 的拼接起点，独立于 score 的 row\_starts，同一序列的多个 Query 可以共用 offset。

本接口固定 K=2048，返回新分配的 int32 `[Q,2048]`。输出不保证排序，同分允许不同合法选择，有效长度不足 K 时其余位置填 `-1`。`row_starts` 不会自动加到输出的 KV 全局索引中。

#### 参数说明

| 参数                    | 类型/默认值                      | 说明                                     |
| --------------------- | --------------------------- | -------------------------------------- |
| `score`               | FP32 Tensor `[Q,W]`         | 候选分数，列连续                               |
| `lengths`             | int32 Tensor `[Q]`          | 有效长度，须非负且落在 score 有效范围内                |
| `topk_indices_offset` | int32 Tensor `[Q]`          | 连续存放每行的 ragged KV 全局起点，加局部索引后须为有效 int32 地址 |
| `topk`                | Python `int`                | 固定 2048                                |
| `row_starts`          | int32 Tensor `[Q]` 或 `None` | score 起点，None 表示 0，包括长行，不会加到输出索引       |
| 返回值                   | int32 Tensor `[Q,2048]`     | ragged KV 全局索引，填充为 -1                  |

#### 调用示例

```python
import torch
from aiter.ops.topk_transform import fast_topk_transform_ragged_fused

device = "cuda"
Q, W, K = 2, 8205, 2048
# 用递增分数方便核对，实际模型传入已计算好的 FP32 logits。
score = torch.arange(W, device=device, dtype=torch.float32).repeat(Q, 1)
lengths = torch.tensor([4096, 3000], device=device, dtype=torch.int32)
row_starts = torch.tensor([3, 4106], device=device, dtype=torch.int32)
# KV 拼接地址与 score 列起点不同，不能混用。
offsets = torch.tensor([0, 8192], device=device, dtype=torch.int32)

with torch.inference_mode():
    indices = fast_topk_transform_ragged_fused(
        score, lengths, offsets, K, row_starts=row_starts,
    )
assert indices.shape == (Q, K) and indices.dtype == torch.int32
for r in range(Q):
    expected = torch.arange(
        int(offsets[r]) + int(lengths[r]) - K,
        int(offsets[r]) + int(lengths[r]), device=device,
    )
    assert torch.equal(indices[r].sort().values, expected.to(torch.int32))
```

<a id="quant"></a>

## 6. 量化

设连续输入 `x` 的形状为 `[M, K]`，每行对应一个 token。先根据下游算子需要的缩放因子（scale）形状选择量化粒度。输入、输出和 scale 放在同一张卡上。

| 量化粒度 | 常用 scale 形状 | 入口 |
|---|---|---|
| 整个张量共用一个 scale | `[1]` | `dynamic_per_tensor_quant`、`static_per_tensor_quant` |
| 每个 token 单独计算 | `[M, 1]` | `dynamic_per_token_scaled_quant`、`per_token_quant_hip`、`per_token_quant_int8` |
| 每个 token 沿末维每 G 个元素一组 | `[M, K/G]` | `per_group_quant_hip`、`per_token_group_quant_fp8`、`per_1x32_f4_quant_hip` |
| 按行块、列块分别量化 | 取决于输出布局 | `blockwise_scaled_cast_transpose` |

### 6.1 整张量量化

#### 功能描述

当每次输入的幅值范围可能变化时，用 `aiter.dynamic_per_tensor_quant` 生成量化结果和 scale。已知合适的 scale 时可用 `aiter.static_per_tensor_quant` 复用它。以 INT8 为例，反量化时用 `out.float() * scale` 恢复近似值。

#### 参数说明

| 参数 | 类型或默认值 | 说明 |
|---|---|---|
| `out` | INT8 或 FP8 E4M3FN | 预分配，形状与输入一致。FP8 需要构建和设备支持对应格式。 |
| `input` | FP16 或 BF16，`[..., K]` | 连续输入，`K > 0`。 |
| `scale` | FP32，`[1]` | 动态接口写入此缓冲，静态接口读取调用方给出的正缩放因子。 |
| 返回值 | `None` | 两个接口均将量化结果写入 `out`。 |

#### 调用示例

```python
import torch
import aiter

x = torch.randn(8, 1024, dtype=torch.float16, device="cuda")
q = torch.empty_like(x, dtype=torch.int8)
scale = torch.empty(1, dtype=torch.float32, device=x.device)
aiter.dynamic_per_tensor_quant(q, x, scale)

q_fixed = torch.empty_like(q)
aiter.static_per_tensor_quant(q_fixed, x, scale)
assert scale.item() > 0
torch.testing.assert_close(q_fixed, q)
```

### 6.2 逐 token 量化

#### 功能描述

同一批中每行的数值范围不同时，逐行量化可以避免一行的极大值决定其他行的精度。`aiter.dynamic_per_token_scaled_quant` 适合复用缓冲区。`aiter.per_token_quant_hip` 自动分配结果。MoE 中需要按专家掩码筛选 token 时，可以使用 `aiter.fused_moe_c` 模块的 `per_token_quant_int8`。

#### 参数说明

| 参数 | 类型或默认值 | 说明 |
|---|---|---|
| `input` 或 `x` | FP16 或 BF16，`[M, K]` | 每行独立计算一个 scale。 |
| `out`、`scales` | `[M, K]`、FP32 `[M, 1]` | 仅预分配接口需要。`out` 使用 INT8 或受支持的 FP8 E4M3FN。 |
| `scale`、`quant_dtype` | `None`、`torch.int8` | `per_token_quant_hip` 使用动态缩放，保留 `scale=None`。通过 `quant_dtype` 选择输出类型。 |
| `num_rows`、`num_rows_factor` | `None`、`1` | 前两个接口可用同设备的单元素 INT32 张量和正整数倍数限定有效行数。默认处理所有行。 |
| `topk_ids`、`num_experts`、`expert_mask` | `None`、`0`、`None` | `per_token_quant_int8` 的可选关键字。按专家筛选时一起传入整数路由表 `[M, topk]`、专家总数和每个专家的 0/1 掩码。只读取命中启用专家的行。 |
| 返回值 | `None` 或 `(q, scales)` | 预分配接口写入 `out`、`scales` 并返回 `None`。后两个入口返回量化数据与 FP32 缩放因子，`per_token_quant_int8` 固定输出 INT8。 |

#### 调用示例

```python
import torch
import aiter

x = torch.randn(8, 1024, device="cuda", dtype=torch.bfloat16)
q = torch.empty_like(x, dtype=torch.int8)
s = torch.empty(8, 1, device=x.device, dtype=torch.float32)
aiter.dynamic_per_token_scaled_quant(q, x, s)
q_hip, s_hip = aiter.per_token_quant_hip(x, quant_dtype=torch.int8)

for data, scale in [(q, s), (q_hip, s_hip)]:
    assert data.dtype == torch.int8 and data.shape == x.shape
    assert scale.shape == (8, 1) and (scale > 0).all()
    assert ((data.float() * scale - x.float()).abs() <= scale + 1e-5).all()
```

下面单独调用 MoE 的逐行 INT8 量化入口。省略专家掩码时量化所有行。全 1 输入的每行缩放因子为 `1/127`，量化值为 127。

```python
import torch
from aiter.fused_moe_c import per_token_quant_int8

x = torch.ones((8192, 4096), device="cuda", dtype=torch.bfloat16)
q, s = per_token_quant_int8(x)
assert q.shape == x.shape and q.dtype == torch.int8 and s.shape == (8192, 1)
assert (q == 127).all()
torch.testing.assert_close(s, torch.full_like(s, 1 / 127))
```

### 6.3 逐 token 分组量化

#### 功能描述

每行再按连续的 `G` 个元素分组，每组独立计算缩放因子。例如 `K=1024`、`G=128` 时，每行产生 8 个 scale。`aiter.per_group_quant_hip` 自动分配输出。需要预分配 FP8 输出或控制极小值处理时可用 `aiter.per_token_group_quant_fp8`。使用打包的 MXFP4 数据时选 `aiter.per_1x32_f4_quant_hip`。

#### 参数说明

| 参数或入口 | 类型或默认值 | 说明 |
|---|---|---|
| `x` 或 `input` | FP16 或 BF16，`[M, K]` | `K` 须能被组长整除。`per_token_group_quant_fp8` 也接受 FP32 输入。 |
| `per_group_quant_hip` | `group_size=128`，`quant_dtype=torch.int8` | 组长可取 32、64、128。输出可选 INT8 或 FP8 E4M3FN。保留 `scale=None` 自动计算 scale。 |
| `transpose_scale`、`scale_type` | `False`、`torch.float32` | 上述接口默认按行存储 scale。E4M3FN 输出还可配合 `aiter.dtypes.fp8_e8m0`。下游有专门布局要求时才启用 scale 重排。 |
| `per_token_group_quant_fp8` | `out`、`input`、`scales`、`group_size` | `out` 为 E4M3FN 或 E5M2，形状与输入一致。`scales` 为 FP32 `[M, K/G]`。组长为 16 至 16384 之间的 2 的幂。 |
| `eps`、`use_ue8m0` | `1e-5`、`False` | 预分配 FP8 接口用正数 `eps` 限定每组绝对值最大值的下限。开启 `use_ue8m0` 后 scale 向上取到 2 的幂，仍写入 FP32 缓冲区。 |
| `per_1x32_f4_quant_hip` | `quant_dtype=aiter.dtypes.fp4x2`，`shuffle=False` | 组长固定 32，两个 FP4 值共用一个字节。默认 scale 为 E8M0，`[M, K/32]`。`shuffle=True` 会重排 scale，行、列分别向上补齐到 256、8 的倍数。 |
| 返回值 | `(q, scales)` 或 `None` | 两个自动分配接口返回二元组，`q` 的形状分别为 `[M, K]` 和 `[M, K/2]`。预分配 FP8 接口写回两个缓冲区，返回 `None`。 |

#### 调用示例

下面用相同的分组方式分别生成 INT8 和 FP8 数据。读取 scale 时，第 `i` 行第 `j` 个因子对应 `x[i, j*G:(j+1)*G]`。

```python
import torch
import aiter

M, K, G = 8, 1024, 128
x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
q8, s8 = aiter.per_group_quant_hip(x, group_size=G, quant_dtype=torch.int8)
qf = torch.empty_like(x, dtype=torch.float8_e4m3fn)
sf = torch.empty(M, K // G, device=x.device, dtype=torch.float32)
aiter.per_token_group_quant_fp8(qf, x, sf, G, eps=1e-5, use_ue8m0=False)
assert q8.shape == qf.shape == x.shape
assert s8.shape == sf.shape == (M, K // G)
amax = x.float().reshape(M, K // G, G).abs().amax(dim=-1)
torch.testing.assert_close(s8, amax / 127.0)
torch.testing.assert_close(sf, amax.clamp_min(1e-5) / 448.0)
```

下例按 32 个元素一组生成打包 FP4，每行 256 个输入对应 128 字节数据和 8 字节 scale。

```python
import torch
import aiter

x = torch.ones(16, 256, device="cuda", dtype=torch.bfloat16)
q, s = aiter.per_1x32_f4_quant_hip(x)
assert q.shape == (16, 128) and s.shape == (16, 8)
assert q.element_size() == s.element_size() == 1
# 全 1 输入的缩放因子是 1/4，每个字节存放两个数值为 4 的 FP4 元素。
assert (s.view(torch.uint8) == 125).all()
assert (q.view(torch.uint8) == 0x66).all()
```

### 6.4 分块量化与转置 blockwise_scaled_cast_transpose

#### 功能描述

`aiter.blockwise_scaled_cast_transpose` 可以在一次调用中按行的 `1×128` 块和按列的 `128×1` 块分别量化。两组输出各有自己的反量化因子，列向数据可直接按转置顺序存放。只需要一个方向时，将另一个方向的两个缓冲区都传 `None`，并把对应开关设为 `False`。

#### 参数说明

设 `R=ceil(M/128)`、`C=ceil(K/128)`，`M4` 与 `K4` 为各自向上补齐到 4 的倍数后的长度。所有参数都需显式指定。

| 参数 | 类型或取值 | 说明 |
|---|---|---|
| `input` | FP16、BF16 或 FP32，`[M, K]` | 连续输入。 |
| `output`、`output_t` | 连续的单字节缓冲区 | 行向数据为 `[M, K]`。当 `all_gather_usage=False` 时，列向数据为 `[K, M]`，设为 `True` 时保持 `[M, K]`。 |
| `scale_inv`、`scale_inv_t` | FP32 | `all_gather_usage=False` 时分别为 `[C, M4]`、`[R, K4]`。设为 `True` 时分别为 `[M, C]`、`[R, K]`。 |
| `block_len`、`block_scaling_dim` | `128`、`1` | 固定块长与量化维度数。 |
| `rowwise`、`columnwise` | `bool` | 分别启用行向、列向输出。 |
| `epsilon`、`pow2_scale` | `float`、`bool` | 绝对值最大值的下限，以及是否将缩放因子限制为 2 的幂。 |
| `all_gather_usage` | `bool` | 设为 `True` 时使用适合跨卡收集的紧凑布局。 |
| `out_dtype` | `torch.dtype` | 指定单字节数据按 INT8、FP8 E4M3FN 或 FP8 E5M2 解释。 |
| 返回值 | `None` | 写回所选方向的数据与反量化因子。 |

#### 调用示例

下例选择转置布局，输入为 128 行、256 列。按行量化时每行有两组，按列量化时每列只有一组。

```python
import torch
import aiter

M, K = 128, 256
x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
row = torch.empty(M, K, device=x.device, dtype=torch.uint8)
col = torch.empty(K, M, device=x.device, dtype=torch.uint8)
sr = torch.empty(K // 128, M, device=x.device, dtype=torch.float32)
sc = torch.empty(M // 128, K, device=x.device, dtype=torch.float32)
aiter.blockwise_scaled_cast_transpose(
    x, row, sr, col, sc, block_len=128, block_scaling_dim=1,
    rowwise=True, columnwise=True, epsilon=1e-10, pow2_scale=False,
    all_gather_usage=False, out_dtype=torch.int8,
)
row_values = row.view(torch.int8)
col_values = col.view(torch.int8)
assert row_values.shape == x.shape and col_values.shape == x.T.shape
assert (sr > 0).all() and (sc > 0).all()
```

<a id="mqa"></a>

## 7. MQA

多个查询头共享一份 Key。这里的两个接口用于给候选位置打分，计算每个头的 Q、K 点积，经过 ReLU 后乘以该头的权重，最后跨头求和。需要挑选候选时，将结果交给 [TopK](#topk)。

### 7.1 连续 Key 打分 mqa_logits

#### 功能描述

已按 token 顺序存放 K 时，给每个查询指定可见区间 `[KS[i], KE[i])`。默认将区间外的分数置为 `-inf`。

#### 参数说明

| 参数 | 类型或形状 | 说明 |
|---|---|---|
| `Q`、`K` | `[M, H, D]`、`[N, D]` | 连续且类型相同，示例使用 BF16。也可使用 FP16 或 FP8 E4M3FN |
| `Weights` | FP32 `[M, H]` | 每个查询、每个头的权重 |
| `KS`、`KE` | int32，各 `[M]` | 满足 `0 ≤ KS[i] ≤ KE[i] ≤ N` |
| `q_seq_len`、`kv_seq_len` | `int` | 分别为查询数 M 和 Key 数 N |
| `num_heads`、`head_dim` | `int` | H 取 1 到 128 之间的 2 的幂，D 为 128 |
| `KV_scale` | 可选 FP32 `[N]` | FP8 路径使用每个 Key 的反量化因子 |
| `clean_logits`、`D_out` | 默认 `True`、`None` | 保持默认可自动分配、清理无效位置。某些路径要求预分配的行列容量均向上对齐到 128 |
| 返回值 | FP32 `[M, N]` | 每行是一个查询的候选分数 |

#### 调用示例

令所有元素为 1，每个头的权重为 `1/H`。各头的点积都是 128，取加权平均后仍为 128。

```python
import torch
from aiter.ops.mqa_logits import mqa_logits

M, N, H, D = 16, 256, 32, 128
q = torch.ones(M, H, D, dtype=torch.bfloat16, device="cuda")
k = torch.ones(N, D, dtype=q.dtype, device=q.device)
w = torch.full((M, H), 1 / H, dtype=torch.float32, device=q.device)
ks = torch.zeros(M, dtype=torch.int32, device=q.device)
ke = torch.full_like(ks, N)
scores = mqa_logits(q, k, w, ks, ke, M, N, H, D, None, True, None)
torch.testing.assert_close(scores, torch.full_like(scores, 128.0))
```

### 7.2 分页 Key 打分 paged_mqa_logits

#### 功能描述

`aiter.paged_mqa_logits` 从 `block_tables` 找到物理页，读出每个 Key 及其反量化因子，按因果关系屏蔽无效位置。请求 `b` 中第 `r` 个查询对应第 `b*R+r` 行，可见的列满足 `0 ≤ n < context_lens[b]-R+r+1`。该接口只输出分数，不做 Softmax、Value 聚合或隐式缩放。

#### 参数说明

B 是请求数，R 是每个请求的查询数，P 是物理页数，S 是每页 Key 数，T 是页表容量。输入和输出放在同一设备，采用连续布局。

| 参数 | 类型或形状 | 说明 |
|---|---|---|
| `q` | FP8 E4M3FN `[B, R, H, 128]` | `R` 为 1、2 或 4，`H` 为 32 或 64，`1 ≤ B*R ≤ 65535` |
| `kv_cache` | uint8 `[P, S, 1, 132]` | 每页先存 `S*128` 个 Key 字节，再存 `S*4` 个 FP32 缩放因子字节。S 可为 1 或 64 |
| `weights` | FP32 `[B*R, H]` | 行顺序与返回值相同，权重可以为负 |
| `context_lens` | int32 `[B]` | 每请求有效长度应在 `[R, min(N, T*S)]` 内 |
| `block_tables` | int32 `[B, T]` | 所使用的物理页号在 `[0, P)` 内 |
| `max_model_len` | 正整数 N | 分数矩阵的列数 |
| `out` | 可选 FP32 `[B*R, N]` | 关键字参数。提供时写入并返回该张量，不能与输入共用存储 |
| `clean_logits`、`kernelId` | 默认 `True`、`None` | 关键字参数。默认将无效列填为 `-inf` 并自动选用实现。关闭清理时由调用者屏蔽无效列 |
| 返回值 | FP32 `[B*R, N]` | 每个查询对应一行 |

#### 调用示例

每页存 64 个 Key，前 8192 字节存 Key，后 256 字节存 64 个正的 FP32 缩放因子。第二个请求的有效长度比输出宽度少 13，检查其末尾 13 列是否被屏蔽。

```python
import torch
import aiter

device = "cuda"
B, R, H, D = 2, 1, 32, 128
S, N = 64, 256
T = (N + S - 1) // S
P = B * T  # 每个请求使用互不重叠的物理页

q = (torch.randn(B, R, H, D, device=device) * 0.25).to(
    torch.float8_e4m3fn
)
keys = (torch.randn(P, S, D, device=device) * 0.25).to(
    torch.float8_e4m3fn
)
scales = torch.ones(P, S, device=device, dtype=torch.float32)

# 每页先放全部 Key 字节，再放全部 scale 字节。
raw = torch.empty(P, S * (D + 4), device=device, dtype=torch.uint8)
raw[:, :S * D].copy_(keys.view(torch.uint8).reshape(P, S * D))
raw[:, S * D:].copy_(scales.view(torch.uint8).reshape(P, S * 4))
kv_cache = raw.view(P, S, 1, D + 4)

weights = torch.randn(B * R, H, device=device, dtype=torch.float32)
context_lens = torch.tensor([N, N - 13], device=device, dtype=torch.int32)
block_tables = torch.arange(P, device=device, dtype=torch.int32).reshape(B, T)

logits = aiter.paged_mqa_logits(
    q, kv_cache, weights, context_lens, block_tables, N,
    clean_logits=True, kernelId=None,
)
assert logits.shape == (2, 256) and logits.dtype == torch.float32
assert torch.isneginf(logits[1, -13:]).all()
assert torch.isfinite(logits[1, :-13]).all()

# 也可以复用输出缓冲区。
out = torch.empty(B * R, N, device=device, dtype=torch.float32)
aiter.paged_mqa_logits(
    q, kv_cache, weights, context_lens, block_tables, N, out=out,
)
torch.testing.assert_close(out, logits)
```

<a id="fla"></a>

## 8. FLA 与 GDN

Gated DeltaNet（GDN）在每个请求的状态矩阵中保存历史信息。预填充时，FLA（Flash Linear Attention）按块递推状态，再计算各 token 的输出。解码时，只更新本次请求对应的状态槽位。

| 输入和任务 | 选择 |
|---|---|
| 已有预处理后的 `k, w, u`，需要块状态和校正后的值 | 8.1 的 vLLM 或 SGLang 分块前向 |
| 已有块状态 `h` 和校正值 `v_new`，需要各 token 的输出 | 8.1 的 `chunk_fwd_o_vllm_hip_blockdim64` |
| 解码时 Q、K、V 已按行拼接，每个请求一个 token | 8.2 的打包解码 |
| Q、K、V 分开存储，需要融合门控和状态更新 | 8.3 的 vLLM 或 SGLang 递推更新 |

下文用 `B` 表示批大小，`T` 表示序列长度，`Hg` 表示 Q/K 头数，`H` 表示 V 头数，`H` 是 `Hg` 的整数倍。`K` 和 `V` 分别表示键和值的头维度。`S` 是状态池容量，写入同一状态池的并发请求应使用不同的有效槽位。

### 8.1 分块前向与输出计算

#### 功能描述

`aiter.chunk_gated_delta_rule_fwd_vllm_hip_blockdim64` 和 `aiter.chunk_gated_delta_rule_fwd_sglang_hip_blockdim64` 按每块 64 个 token 递推，保存每块开始时的状态 `h`，并可返回校正值 `v_new`。两者的兼容名称分别是 `aiter.chunk_gated_delta_rule_fwd` 和 `aiter.chunk_gated_delta_rule_fwd_sglang`。

vLLM 接口单独返回最终状态，SGLang 接口直接更新状态池。后续计算中，将 `v_new` 作为 `aiter.chunk_fwd_o_vllm_hip_blockdim64` 的 `v` 参数，与 `q, k, h` 一起传入。

#### 参数说明

以下按等长输入说明。每条序列有 `C = ceil(T / 64)` 个块，`K = V = 128`。输入放在同一设备上，最后一维连续。

| 参数 | 类型与默认值 | 说明 |
|---|---|---|
| `k, w, u` | 同为 FP16 或 BF16 | `k [B,T,Hg,K]`，`w [B,T,H,K]`，`u [B,T,H,V]`。`w, u` 为前序计算准备的中间量。 |
| `g, gk` | 可选 FP32，默认 `None` | 分别为逐头门控 `[B,T,H]` 和逐键通道门控 `[B,T,H,K]`。 |
| `initial_state` | `[S,H,V,K]` | vLLM 可省略，提供时用 FP32。SGLang 必填，支持 FP32 或 BF16。状态池内部的 `[H,V,K]` 连续。 |
| `initial_state_indices` | 连续 INT32 `[B]` | 每个请求对应的状态行号。SGLang 必填，`-1` 表示从零状态开始且跳过写回。 |
| `chunk_size, transpose_state_layout` | `64, True` | 按 `[V,K]` 顺序保存每个头的状态。 |
| `save_new_value, output_final_state` | 均默认 `True` | 前者控制 `v_new`。后者控制 vLLM 的最终状态返回，SGLang 即使传 `False` 也会更新有效槽位。 |
| `use_exp2` | `bool = False` | 使用自然指数门控时保留默认值。SGLang 分块接口使用 `False`。 |
| vLLM 返回值 | `(h, v_new, final_state)` | `h [B,C,H,V,K]` 与 `k` 同类型，`v_new` 与 `u` 同形同类型，`final_state` 为 FP32 状态张量。关闭相应输出时该项为 `None`。 |
| SGLang 返回值 | `(h, v_new)` | 最终状态直接写到 `initial_state` 指定的槽位。 |
| 输出计算的 `q, k, v, h` | 同为 FP16 或 BF16 | `q, k` 均为 `[B,T,Hg,K]`，`v` 为 `[B,T,H,V]`，`h` 为分块前向返回的块状态。 |
| 输出计算的 `g, g_gamma, scale` | 默认均为 `None` | 可选 FP32 门控 `[B,T,H]`、逐头衰减参数 `[H]`。缩放系数默认 `K ** -0.5`。 |
| 输出计算返回值 | Tensor | 与 `v` 同形同类型的逐 token 输出。 |

变长批次可把 `N` 条请求沿 token 维拼成 `[1,T,...]`，此时 `T` 为总 token 数，状态索引长度为 `N`。`cu_seqlens` 是长度为 `N+1` 的连续 INT32 或 INT64 累计长度，首项为 0。设各请求的块数之和为 `NT`，则 `h` 的形状为 `[1,NT,H,V,K]`。分块前向可自动补齐 `chunk_indices`（INT32 或 INT64，`[NT,2]`）和 `chunk_offsets`（INT64，各请求的块起点）。跨层复用时可预先生成并传入。输出计算只需相同的 `cu_seqlens` 和 `chunk_indices`。

#### 调用示例

用一个完整块对照两种状态管理方式。取单位向量作为每个 Q 和 K，所有值为 1，初始状态和 `w` 为零，缩放系数取 1。每个位置都与其自身和之前的 token 相乘，因此第一个位置的结果为 1，最后一个为 64。

```python
import torch
import aiter

B, T, Hg, H, D = 1, 64, 2, 4, 128
k = torch.zeros(B, T, Hg, D, device="cuda", dtype=torch.float16)
k[..., 0] = 1
q = k.clone()
w = torch.zeros(B, T, H, D, device="cuda", dtype=k.dtype)
u = torch.ones_like(w)
g = torch.zeros(B, T, H, device="cuda", dtype=torch.float32)
state = torch.zeros(B, H, D, D, device="cuda", dtype=torch.float32)
slots = torch.arange(B, device="cuda", dtype=torch.int32)

h, v_new, final = aiter.chunk_gated_delta_rule_fwd_vllm_hip_blockdim64(
    k, w, u, g=g, initial_state=state, initial_state_indices=slots
)
pool = state.clone()
hs, vs = aiter.chunk_gated_delta_rule_fwd_sglang_hip_blockdim64(
    k, w, u, g=g, initial_state=pool, initial_state_indices=slots
)
assert h.shape == (B, 1, H, D, D)
torch.testing.assert_close(hs, h)
torch.testing.assert_close(vs, v_new)
torch.testing.assert_close(pool, final)
torch.testing.assert_close(pool[..., 0], torch.full_like(pool[..., 0], T))

y = aiter.chunk_fwd_o_vllm_hip_blockdim64(q, k, v_new, h, g=g, scale=1.0)
ref = torch.arange(1, T + 1, device="cuda", dtype=y.dtype).view(1, T, 1, 1)
torch.testing.assert_close(y, ref.expand_as(u))
```

### 8.2 打包解码 `aiter_fused_recurrent_gated_delta_rule_packed_decode`

#### 功能描述

每行输入依次存放一个请求的全部 Q、K、V 头。`aiter.aiter_fused_recurrent_gated_delta_rule_packed_decode` 在一次调用中读取拼接向量、计算门控、写入输出并更新指定状态行。

#### 参数说明

| 参数 | 类型与默认值 | 说明 |
|---|---|---|
| `mixed_qkv` | FP16、BF16 或 FP32 | `[B,2*Hg*K+H*V]`，每行按 Q、K、V 顺序拼接。 |
| `a, b` | 浮点张量 `[B,H]` | 衰减门和更新门的输入。示例使用 FP32。 |
| `A_log, dt_bias` | 浮点张量 `[H]` | 每个 V 头的对数衰减参数和时间偏置。 |
| `scale, use_qk_l2norm_in_kernel` | `float`，`bool = False` | 显式传入 Q 的缩放系数。可在计算中对 Q、K 做 L2 归一化。 |
| `initial_state` | FP16、BF16 或 FP32 `[S,H,V,K]` | 预分配的可写状态池，单个槽位内部连续。 |
| `out` | 与 `mixed_qkv` 同类型 | 预分配连续输出 `[B,1,H,V]`。 |
| `ssm_state_indices` | INT32 或 INT64 `[B]` | 每行对应的状态槽位。负索引使该行输出为零并跳过状态更新。 |
| 返回值 | `(out, final_state)` | 两项分别复用传入的 `out` 和 `initial_state`。 |

#### 调用示例

两个请求分别使用状态池的第 2、0 行，第 1 行保持不变。初始状态为零，`b = 0` 令更新权重为 `sigmoid(0) = 0.5`。用相同的单位向量作为 Q 和 K 时，输出等于 V 的一半。

```python
import torch
import aiter

B, Hg, H, D = 2, 8, 16, 128
q = torch.zeros(B, Hg, D, device="cuda", dtype=torch.bfloat16)
q[..., 0] = 1
v = torch.ones(B, H, D, device="cuda", dtype=q.dtype)
v[1] *= 2
mixed_qkv = torch.cat([q.flatten(1), q.flatten(1), v.flatten(1)], dim=1)
a = torch.zeros(B, H, device="cuda", dtype=torch.float32)
b = torch.zeros_like(a)
A_log = torch.zeros(H, device="cuda", dtype=torch.float32)
dt_bias = torch.zeros_like(A_log)
pool = torch.zeros(3, H, D, D, device="cuda", dtype=torch.float32)
out = torch.empty(B, 1, H, D, device="cuda", dtype=q.dtype)
slots = torch.tensor([2, 0], device="cuda", dtype=torch.int32)

y, final = aiter.aiter_fused_recurrent_gated_delta_rule_packed_decode(
    mixed_qkv, a, b, A_log, dt_bias, 1.0, pool, out, slots
)
torch.testing.assert_close(y[:, 0], v * 0.5)
torch.testing.assert_close(final[slots.long(), :, :, 0], v.float() * 0.5)
assert y.data_ptr() == out.data_ptr() and final.data_ptr() == pool.data_ptr()
assert torch.count_nonzero(pool[1]).item() == 0
```

### 8.3 分离 Q、K、V 的门控递推更新

#### 功能描述

`aiter.vllm_fused_sigmoid_gating_delta_rule_update` 和 `aiter.sglang_fused_sigmoid_gating_delta_rule_update` 对每条序列依次计算衰减与更新门，用当前 K、V 修正历史状态，再由 Q 得到输出。两种接口的门控参数顺序和状态返回方式不同，示例按名称传参。

#### 参数说明

以下说明常规 GDN 用法（`is_kda=False`）。有 `N` 个请求时，可用 `cu_seqlens` 将它们打包为一个批次。表中 `M` 为总 token 数。vLLM 的 `K` 可取 32、64、128、256 或 512，SGLang 的 `K` 取 1 至 128。

| 参数 | 类型与默认值 | 说明 |
|---|---|---|
| `q, k, v` | 同为 FP16、BF16 或 FP32 | 等长时 Q/K 为 `[B,T,Hg,K]`，V 为 `[B,T,H,V]`。打包时采用 `[1,M,Hg,K]` 和 `[1,M,H,V]`。 |
| `A_log, a, b, dt_bias` | `A_log` 为 FP32 `[H]` | `a, b` 为 `[M,H]`，`dt_bias` 为 `[H]`。vLLM 要求后三者与 Q 同类型。 |
| `beta, threshold` 或 `softplus_beta, softplus_threshold` | 浮点数 | vLLM 默认取 `1.0, 20.0`。SGLang 用后一组参数名，需显式传入。 |
| `scale, use_qk_l2norm_in_kernel` | `None, False` | 默认按 `K ** -0.5` 缩放 Q，可开启 Q/K 的 L2 归一化。 |
| `cu_seqlens` | 可选 `[N+1]` | 从 0 开始的累计长度。vLLM 用 INT32，SGLang 也接受 INT64。 |
| vLLM 的 `initial_state, ssm_state_indices` | FP32 `[S,H,V,K]`、INT32 | 传入状态池。单步解码按请求提供 `[N]` 槽位。推测解码使用二维槽位表和 `num_accepted_tokens`。 |
| SGLang 的 `initial_state_source, initial_state_indices` | 状态池 `[S,H,V,K]`、INT32 或 INT64 `[N]` | 状态池可用 FP32、BF16 或 FP16。负槽位表示从零状态开始且不写回。 |
| vLLM 返回值 | `(out, final_state)` | `out` 与 `v` 同形同类型。默认 `inplace_final_state=True`，返回的状态复用输入池。 |
| SGLang 返回值 | `out` | 与 `v` 同形同类型。默认更新有效槽位，`disable_state_update=True` 时保留原状态。 |

#### 调用示例

两条长度均为 1 的请求打包为 `[1,2,...]`。两个接口分别使用独立的零状态池，以便比较一次更新后的结果。

```python
import torch
import aiter

M, Hg, H, D = 2, 8, 16, 128
q = torch.zeros(1, M, Hg, D, device="cuda", dtype=torch.bfloat16)
q[..., 0] = 1
k = q.clone()
v = torch.ones(1, M, H, D, device="cuda", dtype=q.dtype)
v[:, 1] *= 2
a = torch.zeros(M, H, device="cuda", dtype=q.dtype)
b = torch.zeros_like(a)
A_log = torch.zeros(H, device="cuda", dtype=torch.float32)
dt_bias = torch.zeros(H, device="cuda", dtype=q.dtype)
cu = torch.tensor([0, 1, 2], device="cuda", dtype=torch.int32)
slots = torch.tensor([1, 0], device="cuda", dtype=torch.int32)
pool_v = torch.zeros(M, H, D, D, device="cuda", dtype=torch.float32)
pool_s = pool_v.clone()

yv, final = aiter.vllm_fused_sigmoid_gating_delta_rule_update(
    A_log=A_log, a=a, b=b, dt_bias=dt_bias, q=q, k=k, v=v,
    scale=1.0, initial_state=pool_v, inplace_final_state=True,
    cu_seqlens=cu, ssm_state_indices=slots
)
ys = aiter.sglang_fused_sigmoid_gating_delta_rule_update(
    A_log=A_log, a=a, dt_bias=dt_bias, softplus_beta=1.0,
    softplus_threshold=20.0, q=q, k=k, v=v, b=b,
    initial_state_source=pool_s, initial_state_indices=slots,
    scale=1.0, cu_seqlens=cu
)
torch.testing.assert_close(yv, v * 0.5)
torch.testing.assert_close(ys, yv)
torch.testing.assert_close(pool_s, final)
torch.testing.assert_close(pool_v[slots.long(), :, :, 0], v[0].float() * 0.5)
```

<a id="cache"></a>

## 9. KV Cache

KV Cache 保存历史 token 的 Key 和 Value，供后续注意力计算复用。**物理槽位号**定位单个 token，**物理页号**定位包含多个槽位的页。每页有 `P` 个槽位时，槽位 `s` 位于第 `s // P` 页的第 `s % P` 个位置。

| 任务 | 选择 |
|---|---|
| 根据请求长度和物理槽位映射生成页表 | 9.1 `fused_metadata_kernel_general` |
| 已有 K 和 V，按槽位写入分页缓存 | 9.2 `reshape_and_cache` |
| 已有拼接的 QKV，希望一次完成 Q/K 归一化、位置编码和缓存写入 | 9.3 的 RoPE 或三维 MRoPE 融合接口 |
| 按物理槽位从 DSV4 滑动窗口和额外缓存中读取 Key，转为 BF16 并生成紧凑索引 | 9.4 `dsv4_gather_upconvert_compact_k_cache_paged` |

### 9.1 `fused_metadata_kernel_general` 生成页表

#### 功能描述

`aiter.fused_metadata_kernel_general` 将请求长度加上统一偏移，计算累计长度，并从每个逻辑页首 token 的槽位号得到物理页号。启用滑动窗口注意力（SWA）时，还可按另一份槽位映射生成窗口页表。

#### 参数说明

用 `B` 表示请求数，`R` 表示请求池行数，`L` 表示每行的 token 容量，`C` 表示每个请求分配的页表列数。所有张量在同一设备上，输出均使用连续的 INT32 缓冲区。

| 参数 | 类型与默认值 | 说明 |
|---|---|---|
| `seq_lens, req_pool_indices` | INT32 或 INT64 `[B]` | 请求的原始 KV 长度和在映射表中的行号，行号范围为 `[0,R)`。 |
| `req_to_token` | INT32 `[R,L]` | 每个逻辑 token 对应的物理槽位。每行须覆盖全部页首位置，包括第 `(C-1)*P` 列。 |
| `B, max_seq_pages` | 整数，默认均为 0 | 调用时显式传入请求数 `B` 和页表宽度 `C`。 |
| `page_size, seq_len_delta` | 整数，默认 `1, 0` | 页大小 `P` 须为正的 2 的幂，长度偏移作用于每个请求。 |
| `cache_seqlens_int32` | INT32 `[B]` | 写入各请求调整后的长度。 |
| `cu_seqlens_k` | INT32 `[B+1]` | 写入以 0 开头的累计长度，末项是总 token 数。总和需在 INT32 范围内。 |
| `page_table` | INT32 `[B,C]` | 输出。第 `i` 行第 `c` 列为 `req_to_token[req_pool_indices[i], c*P] // P`。 |
| `use_swa` | `bool = False` | 启用时需提供下列两项。 |
| `full_to_swa_mapping, swa_page_table` | 默认均为 `None` | 前者为覆盖所引用物理槽位的一维 INT32 或 INT64 映射。先映射槽位再除以 `P`，将结果写入后者 `[B,C]`。 |
| 返回值 | `None` | 页表写满全部 `C` 列，读取时依据实际长度确定有效页数。`B=0` 时只将 `cu_seqlens_k[0]` 置零。 |

#### 调用示例

两个请求按与请求池相反的顺序排列。每页 16 个槽位，第一个请求使用物理页 2 和 3，第二个请求只需读取第一页。

```python
import torch
import aiter

device = "cuda"
B, C, P = 2, 2, 16
lengths = torch.tensor([19, 7], device=device, dtype=torch.int32)
rows = torch.tensor([1, 0], device=device, dtype=torch.int32)
mapping = torch.arange(B * C * P, device=device, dtype=torch.int32).view(B, C * P)
adjusted = torch.empty_like(lengths)
cu = torch.empty(B + 1, device=device, dtype=torch.int32)
pages = torch.empty(B, C, device=device, dtype=torch.int32)

aiter.fused_metadata_kernel_general(
    lengths, mapping, rows, adjusted, cu, pages,
    B=B, max_seq_pages=C, page_size=P, seq_len_delta=1
)
assert adjusted.tolist() == [20, 8]
assert cu.tolist() == [0, 20, 28]
assert pages.tolist() == [[2, 3], [0, 1]]
```

### 9.2 `reshape_and_cache` 写入分页缓存

#### 功能描述

`aiter.ops.cache.reshape_and_cache` 将按 token 排列的 K、V 写入 `slot_mapping` 指定的物理槽位。每个 token 的数据可以跨多个头，写入位置与输入行号无须相同。

#### 参数说明

设 `T` 为本次写入的 token 数，`H` 为 KV 头数，`D` 为头维度，`N` 为物理页数，`P` 为页大小。缓存按向量宽度 `x = 16 // key_cache.element_size()` 排列。`D` 须能被 `x` 整除，使用五维 V 布局时 `P` 也须能被 `x` 整除。

| 参数 | 类型与默认值 | 说明 |
|---|---|---|
| `key, value` | FP16 或 BF16 `[T,H,D]` | 两者类型相同，每个 token 内的数据连续。 |
| `key_cache` | `[N,H,D//x,P,x]` | K 输出缓冲，头维度按 `x` 拆分。 |
| `value_cache, asm_layout` | Tensor，布尔值 | `False` 使用 `[N,H,D,P]`，`True` 使用 `[N,H,P//x,D,x]`。 |
| `slot_mapping` | 连续 INT64 `[T]` | 非负值小于 `N*P`，指向互不冲突的槽位。负值跳过该 token。 |
| `kv_cache_dtype, k_scale, v_scale` | 字符串和两个浮点数 | `"auto"` 按输入类型写入，两个缩放系数传 `1.0`。使用支持的 FP8 缓存时，分别提供 K 和 V 的量化尺度。 |
| 返回值 | `None` | 原地写入两个缓存，未指定的槽位保持原值。 |

#### 调用示例

将两个 token 分别写到第 0 页的偏移 3 和第 1 页的偏移 1。读回时将 K 的最后一个向量维拼回头维度。

```python
import torch
from aiter.ops.cache import reshape_and_cache

T, H, D, N, P = 2, 1, 128, 2, 16
key = torch.randn(T, H, D, device="cuda", dtype=torch.bfloat16)
value = torch.randn_like(key)
x = 16 // key.element_size()
kc = torch.zeros(N, H, D // x, P, x, device=key.device, dtype=key.dtype)
vc = torch.zeros(N, H, D, P, device=key.device, dtype=key.dtype)
slots = torch.tensor([3, 17], device=key.device, dtype=torch.int64)

reshape_and_cache(key, value, kc, vc, slots, "auto", 1.0, 1.0, False)
for i, slot in enumerate([3, 17]):
    page, offset = divmod(slot, P)
    torch.testing.assert_close(kc[page, :, :, offset, :].reshape(H, D), key[i])
    torch.testing.assert_close(vc[page, :, :, offset], value[i])
```

### 9.3 Q/K 归一化、旋转位置编码和缓存写入

#### 功能描述

两个接口从拼接的 QKV 中取出各头，对 Q 和 K 分别做 RMSNorm 和旋转位置编码，写出 Q，并按槽位缓存处理后的 K 和原始 V。需要压缩缓存时，可选用 FP8 缓冲并提供逐张量缩放系数。

- `aiter.fused_qk_norm_rope_cache_pts_quant_shuffle` 用一维位置索引，适合普通文本序列。
- `aiter.ops.fused_qk_norm_mrope_cache_quant.fused_qk_norm_mrope_3d_cache_pts_quant_shuffle` 从时间、高度、宽度三个位置维度分别取值，适合多模态输入。

#### 参数说明

`T` 为 token 数，`Hq, Hk, Hv` 为三组头数，`D` 为头维度。下表中的模型张量使用同一种 FP16 或 BF16 类型，输入和输出缓冲均连续。

| 参数 | 类型与默认值 | 说明 |
|---|---|---|
| `qkv, qw, kw` | 模型张量 | `qkv [T,Hq+Hk+Hv,D]` 依次存放 Q、K、V。`qw, kw` 均为 `[D]`，分别用于 Q、K 的归一化。 |
| `num_tokens, num_heads_q, num_heads_k, num_heads_v, head_size` | 整数 | 依次传入 `T,Hq,Hk,Hv,D`，其中 `D` 取 64、128 或 256。 |
| `rotary_dim, cos_sin` | `int = 0`，模型张量 | 旋转宽度 `R` 默认等于 `D`。`cos_sin [最大位置数,R]` 的前半存 cos，后半存 sin。部分旋转只作用于前 `R` 个通道。 |
| `positions` | INT64 | RoPE 取 `[T]`，三维 MRoPE 取 `[3,T]`。每个索引指向 `cos_sin` 的有效行。 |
| `is_neox_style, eps` | 布尔值，浮点数 | `True` 将前后半段对应通道配对，`False` 将相邻通道配对。`eps` 用于 RMSNorm。 |
| `mrope_section_, is_interleaved` | 三个整数的列表，布尔值 | 仅 MRoPE 需要。三个分段长度之和为 `R//2`，后者控制三路位置是否交错排列。 |
| `q_out, slot_mapping` | 模型张量，INT64 | Q 输出 `[T,Hq,D]`。`slot_mapping [T]` 决定每行的 K/V 写入位置。 |
| `k_cache, v_cache` | 同类型的两个缓冲区 | 可与输入同类型，或在支持 FP8 的环境使用 FP8。普通布局为 `[槽位数,Hk,D]` 和 `[槽位数,Hv,D]`。 |
| `use_shuffle_layout, block_size, x` | 布尔值，两个整数 | 普通布局传 `False, 0, 0`。传 `True` 时，按 9.2 的五维 K、V 布局分配，分别使用 `Hk` 和 `Hv`，并传入页大小与向量宽度。 |
| `per_tensor_k_scale, per_tensor_v_scale` | 各含一个值的 FP32 张量 | 可用 CPU 标量张量。同类型直接存储时传 1。转换为 FP8 时分别除以对应的正数尺度。 |
| `k_out, v_out, return_kv` | 两个可选缓冲区，布尔值 | `True` 时还按输入行序写入 `[T,Hk,D]`、`[T,Hv,D]`，类型与缓存一致。只需缓存时传 `None, None, False`。 |
| 返回值 | `None` | 读取预分配的 `q_out`、缓存及可选的 `k_out, v_out`。 |

#### 调用示例

下面设置三维位置的三行相同，验证此时两种位置编码得到相同结果。将 V 的三行设置为不同值，可以区分 token 行序和物理槽位顺序。

```python
import torch
import aiter
from aiter.ops.fused_qk_norm_mrope_cache_quant import (
    fused_qk_norm_mrope_3d_cache_pts_quant_shuffle,
)

T, H, D = 3, 32, 128
device, dtype = "cuda", torch.bfloat16
qkv = torch.ones(T, 3 * H, D, device=device, dtype=dtype)
qkv[:, 2 * H:] = torch.arange(1, T + 1, device=device, dtype=dtype)[:, None, None]
qw = torch.ones(D, device=device, dtype=dtype)
kw = torch.ones_like(qw)
pos = torch.arange(T, device=device, dtype=torch.int64)
pos3 = pos.repeat(3, 1)
angles = pos.float()[:, None] * torch.ones(1, D // 2, device=device)
cos_sin = torch.cat([angles.cos(), angles.sin()], dim=1).to(dtype)
slots = torch.tensor([3, 0, 2], device=device, dtype=torch.int64)
scale = torch.tensor(1.0, dtype=torch.float32)

def run(use_mrope):
    q = torch.empty(T, H, D, device=device, dtype=dtype)
    kc = torch.zeros(4, H, D, device=device, dtype=dtype)
    vc = torch.zeros_like(kc)
    k_out, v_out = torch.empty_like(q), torch.empty_like(q)
    if use_mrope:
        fused_qk_norm_mrope_3d_cache_pts_quant_shuffle(
            qkv, qw, kw, cos_sin, pos3, T, H, H, H, D, True,
            [24, 20, 20], False, 1e-6, q, kc, vc, slots,
            scale, scale, k_out, v_out, True, False, 0, 0
        )
    else:
        aiter.fused_qk_norm_rope_cache_pts_quant_shuffle(
            qkv, qw, kw, cos_sin, pos, T, H, H, H, D, True,
            1e-6, q, kc, vc, slots, scale, scale, k_out, v_out,
            True, False, 0, 0
        )
    torch.testing.assert_close(kc[slots], k_out)
    torch.testing.assert_close(vc[slots], v_out)
    torch.testing.assert_close(v_out, qkv[:, 2 * H:])
    torch.testing.assert_close(q[0], torch.ones_like(q[0]))
    return q, k_out

q1, k1 = run(False)
q3, k3 = run(True)
torch.testing.assert_close(q1, q3)
torch.testing.assert_close(k1, k3)
```

### 9.4 `dsv4_gather_upconvert_compact_k_cache_paged` 读取并反量化分页 Key

#### 功能描述

`aiter.dsv4_gather_upconvert_compact_k_cache_paged` 按物理槽位号读取 DSV4 的两份分页 Key 缓存。每个查询的结果按顺序拼接滑动窗口（SWA）和额外缓存中的 Key。每个 Key 的前 448 维（NoPE）从 FP8 分组反量化为 BF16，后 64 维（RoPE）直接复制 BF16 数据。

相邻查询的滑动窗口可能重叠。启用组内复用后，命中的位置只写入指向组内首个查询的索引，**不会写入当前查询对应的 `out` 行**。读取时按有效长度截取 `compact_indices`，再用其中的行号访问 `out.view(-1, 512)`。

#### 参数说明

`Q` 是查询数，`Ka` 和 `Kb` 分别是两份索引表的列数，`K = Ka + Kb`。`Q*K` 和每份缓存的总槽位数均须在 INT32 范围内。所有张量放在同一设备上，索引、长度和输出均连续。为各输出单独分配缓冲区。当前支持 `gfx936` 和 `gfx938`。

| 参数 | 类型与默认值 | 说明 |
|---|---|---|
| `swa_cache` | UINT8 `[Na, 256, 1, 584]` | 滑动窗口缓存，共 `Na` 页，每页固定 256 个槽位。 |
| `swa_indices, swa_lengths` | INT32 `[Q, Ka]` 和 `[Q]` | 每行前 `swa_lengths[q]` 个槽位号参与读取，长度应在 `[0, Ka]` 内。 |
| `extra_cache` | UINT8 `[Nb, P, 1, 584]` | 额外缓存，共 `Nb` 页，每页 `P` 个槽位。 |
| `extra_indices, extra_lengths` | INT32 `[Q, Kb]` 和 `[Q]` | 每行前 `extra_lengths[q]` 个槽位号参与读取，长度应在 `[0, Kb]` 内。 |
| `out` | BF16 `[Q, K, 1, 512]` | 存放转换后的 Key。额外缓存的起始列由该查询的 SWA 有效长度决定。 |
| `compact_indices` | INT32 `[Q, 1, K]` | 每个 Key 在 `out.view(-1, 512)` 中的行号。未复用时，第 `q` 个查询的有效列 `c` 对应 `q*K+c`。 |
| `extra_page_size` | 整数 | 与 `extra_cache` 的页大小 `P` 一致，可取 2、64、128 或 256。 |
| `reuse_group` | `int = 1` | `1` 表示各查询独立读取。`5` 按同列匹配，`6` 按偏移列匹配。若 `Q*K > 0`，`Q` 须为组大小的整数倍，只有 `6` 要求 `Ka >= 5`。 |
| `out_lengths` | 可选 INT32 `[Q]`，默认 `None` | 写入 `swa_lengths + extra_lengths`，不能与任一输入长度张量重叠。 |
| 返回值 | `None` | 原地写入 `out`、`compact_indices` 和可选的 `out_lengths`。 |

**页内布局**　每页有 `S` 个槽位，先连续存放全部 `S*576` 字节的 Key 数据，再存放全部 `S*8` 字节的缩放信息。每个 Key 包含 448 字节 FP8 E4M3FN 和 128 字节 BF16。每 64 个 FP8 元素共用一个 UE8M0 缩放因子，每个槽位共 7 个因子和 1 个填充字节。缓存的后三维步长为 `(584, 584, 1)`，页步长至少为 `S*584` 字节且为 16 字节的整数倍；非空的 `swa_cache`、`extra_cache` 与 `out` 起始地址均须满足 16 字节对齐。

**复用与边界**　每组由 `reuse_group` 个连续查询组成。令 `m = q % reuse_group`，组内首个查询为 `q-m`。后续查询只与首个查询比较 SWA 槽位号，额外缓存始终独立读取。

- `reuse_group=5` 时，列 `c` 只与首个查询的同一列 `c` 比较，适用于多个查询共享相同起点的前缀。
- `reuse_group=6` 时，列 `c` 与首个查询的列 `(c+m) % Ka` 比较，适用于窗口逐行右移一个槽位的情况。

两列都在各自有效范围内且指向同一个有效槽位时，复用首个查询的输出行。否则按当前查询的索引独立读取。

读取时将两份长度分别限制在 `[0, Ka]` 和 `[0, Kb]` 内，`out_lengths` 仍按原始长度做 INT32 加法。有效范围内的槽位号为负或越界时，对应的 Key 清零，索引仍指向自身。尾部填充位置的 Key 和索引都置零。行号 0 也可能指向有效的 Key，因此要用长度区分填充位置。

#### 调用示例

首个查询读取 SWA 槽位 0 到 5，后续查询每次将窗口起点右移一个槽位，终点保持不变。每个查询再从额外缓存读取槽位 1。以 `q=1` 为例，前 5 个 Key 复用首个查询的输出行 1 到 5，额外 Key 写入行 `1*8+5=13`，最后两列为填充。

```python
import torch
import aiter

device = "cuda"
Q, Ka, Kb, P = 6, 6, 2, 2
K = Ka + Kb

def make_page(size, scale_byte):
    raw = torch.zeros(size * 584, device=device, dtype=torch.uint8)
    data = raw[:size * 576].view(size, 576)
    data[:, :448] = 0x38  # FP8 E4M3FN 的 1.0
    rope = data[:, 448:].view(torch.bfloat16)
    rope.copy_(torch.arange(size, device=device)[:, None])  # 用槽位号标记 RoPE
    raw[size * 576:].view(size, 8)[:, :7] = scale_byte
    return raw.view(1, size, 1, 584)

swa_cache = make_page(256, 127)  # 缩放因子为 1
extra_cache = make_page(P, 128)  # 缩放因子为 2
q = torch.arange(Q, device=device, dtype=torch.int32)
swa_indices = q[:, None] + torch.arange(Ka, device=device, dtype=torch.int32)
swa_lengths = Ka - q
extra_indices = torch.tensor([[1, 0]] * Q, device=device, dtype=torch.int32)
extra_lengths = torch.ones_like(q)
out = torch.empty(Q, K, 1, 512, device=device, dtype=torch.bfloat16)
compact_indices = torch.empty(Q, 1, K, device=device, dtype=torch.int32)
out_lengths = torch.empty_like(q)

aiter.dsv4_gather_upconvert_compact_k_cache_paged(
    swa_cache, swa_indices, swa_lengths, extra_cache, extra_indices, extra_lengths,
    out, compact_indices, extra_page_size=P, reuse_group=6, out_lengths=out_lengths,
)
assert out_lengths.tolist() == [7, 6, 5, 4, 3, 2]
assert compact_indices[1, 0].tolist() == [1, 2, 3, 4, 5, 13, 0, 0]

ids = compact_indices[1, 0, :out_lengths[1].item()]
keys = out.view(-1, 512)[ids.long()]
assert keys[:, 0].tolist() == [1, 1, 1, 1, 1, 2]    # NoPE 反量化结果
assert keys[:, 448].tolist() == [1, 2, 3, 4, 5, 1]  # RoPE 中的槽位号
```

<a id="mhc"></a>

## 10. mHC

### 10.1 `mhc_pre` 与 `mhc_post`

#### 功能描述

mHC（Manifold-Constrained Hyper-Connections）在层间传递多路残差。`aiter.mhc_pre` 将四路残差加权合成一份层输入，并生成两组混合系数。把层输入送入注意力层或前馈网络后，将层输出、原始四路残差和两组系数一起传给 `aiter.mhc_post`，得到下一层的四路残差。

对于每个 token，第 `j` 路输出为

```text
out[j] = post_mix[j, 0] * x + sum_i(comb_mix[i, j] * residual[i])
```

#### 参数说明

以下为完整的四路前处理和后处理。`M` 为 token 数，`H` 为每路隐藏维度，示例取 `H=4096`。各张量在同一设备上连续存储。

| 前处理参数 | 类型与形状 | 说明 |
|---|---|---|
| `residual` | BF16 `[M, 4, H]` | 原始残差，后处理还会用到 |
| `fn` | FP32 `[24, 4*H]` | 投影权重。24 个输出依次对应 4 个输入系数、4 个输出系数和 16 个残差混合系数 |
| `hc_scale`、`hc_base` | FP32 `[3]`、`[24]` | 三组系数分别缩放，再逐项加偏置 |
| `rms_eps`、`hc_pre_eps`、`hc_sinkhorn_eps` | `float`，默认均为 `1e-6` | 分别用于均方根归一化、层输入混合和 Sinkhorn 归一化 |
| `hc_post_mult_value` | `float`，默认 `1.0` | 输出混合系数的倍率 |
| `sinkhorn_repeat` | `int`，默认 `20` | 完整前处理使用正数，控制残差混合矩阵交替归一化的次数 |
| `use_tf32` | `bool`，默认 `False` | 控制投影权重是否使用 TF32 精度 |
| 返回值 | 三元组 | 依次为 FP32 `post_mix [M, 4, 1]`、FP32 `comb_mix [M, 4, 4]` 和 BF16 `layer_input [M, H]` |

| 后处理参数 | 类型与形状 | 说明 |
|---|---|---|
| `out` | BF16 `[M, 4, H]` | 调用方分配，写入下一层的四路残差 |
| `x` | BF16 `[M, H]` | 当前层处理 `layer_input` 后的输出 |
| `residual` | BF16 `[M, 4, H]` | 前处理时传入的残差 |
| `post_layer_mix`、`comb_res_mix` | FP32 `[M, 4, 1]`、`[M, 4, 4]` | 分别传入 `post_mix` 和 `comb_mix` |
| 返回值 | `None` | 从 `out` 读取结果 |

`mhc_pre` 自动选择各阶段实现，应用只需调用一次前处理。

| 阶段 | 接口与作用 |
|---|---|
| 投影与平方和 | `mhc_pre_gemm_sqrsum` 或 `mhc_pre_gemm_sqrsum_stage1_m128` 计算投影和残差平方和 |
| 分段归约 | 可选的 `mhc_pre_reduce_splitk` 合并多个分段的部分结果 |
| 融合计算 | `mhc_pre_big_fuse` 或 `mhc_pre_big_fuse_tlstyle` 生成两组混合系数及层输入 |

#### 调用示例

为便于手算，把四路残差依次设为 1、2、3、4，投影权重和偏置设为零。每路输入权重约为 0.5，合成的层输入约为 5。示例用乘 2 代替模型层，后处理将层输出的 0.5 倍与原始残差的均值 2.5 相加。

```python
import torch
import aiter

M, H = 32, 4096
streams = torch.arange(1, 5, device="cuda", dtype=torch.float32)
residual = streams.to(torch.bfloat16).view(1, 4, 1).expand(M, 4, H).contiguous()
fn = torch.zeros((24, 4 * H), dtype=torch.float32, device="cuda")
scale = torch.ones(3, dtype=torch.float32, device="cuda")
base = torch.zeros(24, dtype=torch.float32, device="cuda")

post_mix, comb_mix, layer_input = aiter.mhc_pre(residual, fn, scale, base)
torch.testing.assert_close(layer_input, torch.full_like(layer_input, 5.0))

x = layer_input * 2
out = torch.empty_like(residual)
aiter.mhc_post(out, x, residual, post_mix, comb_mix)
torch.testing.assert_close(out, torch.full_like(out, 7.5))
```

<a id="sampling"></a>

## 11. 采样

### 11.1 贪心选择与概率采样

#### 功能描述

给定词表上的一行分数，生成下一个 token 的编号。根据输入和选择策略使用下列接口。

| 接口 | 输入 | 选择策略 |
|---|---|---|
| `aiter.greedy_sample(out, input)` | 未归一化的 logits | 将分数最大位置的编号写入 `out` |
| `top_p_sampling_from_probs(probs, top_p, ...)` | 已归一化的概率 | 从概率最高、累计概率达到 `top_p` 的候选中采样 |
| `top_k_top_p_sampling_from_probs(probs, top_k, top_p, ...)` | 已归一化的概率 | 同时应用 top-k、top-p 两个条件，从两者的交集中采样。仅支持 `filter_apply_order="joint"` |

#### 参数说明

设输入有 `R` 行，词表大小为 `V`。所有张量位于同一设备。两种概率采样接口从 `aiter.ops.sampling` 导入。

| 参数 | 类型与形状 | 说明 |
|---|---|---|
| `input` | FP16、BF16 或 FP32 `[R, V]` | 贪心选择使用的连续 logits |
| `out` | int32 `[R]` | 贪心选择的预分配输出，函数返回 `None` |
| `probs` | FP16、BF16 或 FP32 `[R, V]` | 每行概率非负且和为 1。可用 `torch.softmax(logits, dim=-1, dtype=torch.float32)` 生成 |
| `top_k` | `int` 或 int32 `[R]` | 每行保留的候选数，至少为 1 |
| `top_p` | `float` 或 FP32 `[R]` | 每行累计概率阈值，取 `0 < top_p <= 1` |
| `indices` | 可选 int32 `[B]` | 指定从哪些输入行采样。第 `b` 个结果取自第 `indices[b]` 行，逐行阈值也按该输入行号读取。省略时 `B=R` |
| `seed`、`offset` | 可选 `int` | 同时指定时使用给定的随机种子和偏移量。否则使用 `generator` 或设备默认随机数生成器 |
| 概率采样返回值 | int32 `[B]` | 每个选中行对应一个词表编号，范围为 `[0, V)` |

#### 调用示例

每行设置三个高分候选。贪心选择取第一名，联合采样最多在前两名中选择。最后把输入行顺序反转，并把 `top_p` 设为 0.5，此时仅最高概率的候选就能达到阈值。

```python
import torch
import aiter
from aiter.ops.sampling import top_k_top_p_sampling_from_probs, top_p_sampling_from_probs

logits = torch.full((2, 4096), -20.0, dtype=torch.float32, device="cuda")
logits[0, :3] = torch.tensor([10., 9., 8.], device="cuda")
logits[1, :3] = torch.tensor([8., 9., 10.], device="cuda")

greedy = torch.empty(2, dtype=torch.int32, device="cuda")
aiter.greedy_sample(greedy, logits)
assert torch.equal(greedy, logits.argmax(dim=-1).int())

probs = torch.softmax(logits, dim=-1)
joint = top_k_top_p_sampling_from_probs(probs, top_k=2, top_p=0.95, seed=7, offset=0)
top2 = probs.topk(2, dim=-1).indices
assert (joint[:, None] == top2).any(dim=-1).all().item()

rows = torch.tensor([1, 0], dtype=torch.int32, device="cuda")
sampled = top_p_sampling_from_probs(probs, top_p=0.5, indices=rows, seed=7, offset=0)
assert torch.equal(sampled, greedy.flip(0))
```

<a id="comm"></a>

## 12. 多卡通信

### 12.1 AllGather、AllReduce 与 ReduceScatter

#### 功能描述

使用 `CustomAllreduce` 时，每个进程绑定一张卡，同一通信组的各个进程按相同顺序调用通信方法。选择接口时，先看下一层需要完整结果还是只需要本卡负责的分片。

| 方法 | 用途 | 返回或写回 |
|---|---|---|
| `ca.all_gather_unreg(inp, out=None, dim=0)` | 把各卡输入拷入通信缓冲区，按组内 rank 的顺序拼接 | 每卡返回完整结果。提供 `out` 时返回同一个张量 |
| `ca.all_gather_reg(inp, out=None, dim=0)` | 用注册形式执行相同的拼接 | 与 `all_gather_unreg` 相同 |
| `ca.custom_all_reduce(input)` | 对各卡对应元素求和 | 每卡返回与输入同形状的新张量。通信器禁用或输入不满足条件时返回 `None`，调用方需切换到其他通信实现 |
| `ca.reduce_scatter(inp, out, dim=0)` | 对各卡输入求和，再沿 `dim` 等分，取本 rank 的分片 | 写入必传的 `out`，成功返回 `None`。不满足输入条件时抛出 `ValueError` |

直接使用已注册输入时，输入地址须由通信器登记并在通信完成前保持有效。DTK 构建下，`all_gather_reg` 会转为拷入方式。Fabric 模式只用 `all_gather_unreg`。普通输入建议直接选用 `all_gather_unreg`。

#### 参数说明

设通信组有 `P` 张卡。下表以各卡输入均为 `[M, H]`、沿第 0 维通信为例。

| 参数 | 类型与形状 | 说明 |
|---|---|---|
| `group`、`device` | 非 NCCL 进程组、`torch.device` | 示例使用单机两卡、Gloo 进程组和本进程绑定的 HCU |
| `inp` 或 `input` | 连续张量 `[M, H]` | 各 rank 的形状和 dtype 一致。三类操作均可使用 FP16、BF16 或 FP32，输入总字节数为 16 的倍数 |
| `dim` | `int`，默认 `0` | AllGather 可选首维或末维，按末维拼接时每行字节数须为 16 的倍数。ReduceScatter 的切分维长度须能被 `P` 整除 |
| `out` | AllGather 为 `[P*M, H]`，ReduceScatter 为 `[M/P, H]` | 与本卡输入同设备、同 dtype，连续且地址按 16 字节对齐，与输入不重叠。按首维切分时每个分片字节数为 16 的倍数 |

#### 调用示例

将下面的代码保存为 `comm_example.py`，在同一台机器上选两张可互访的卡运行。示例让两卡输入分别为 1 和 2，检查拼接顺序和求和结果。为确认自定义通信实际生效，示例遇到通信器禁用或归约无结果时直接报错。集成到应用时，同一组的所有进程须一致选择通信路径和回退方式。切分前把各卡输入的后半部分加 10，因此 rank 0 应得到 3，rank 1 应得到 23。

```bash
AITER_AR_TRANSPORT=ipc torchrun --standalone --nproc-per-node=2 comm_example.py
```

```python
import os

import torch
import torch.distributed as dist
from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce

device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
torch.cuda.set_device(device)
dist.init_process_group("gloo")
ca = None
try:
    rank = dist.get_rank()
    assert dist.get_world_size() == 2
    ca = CustomAllreduce(dist.group.WORLD, device, enable_register_for_capturing=False)
    if ca.disabled:
        raise RuntimeError("请检查两张卡的互访条件和通信模块是否可用")

    x = torch.full((4, 256), rank + 1, dtype=torch.bfloat16, device=device)
    assert ca.should_custom_ag(x, dim=0)
    buf = x.new_empty((8, 256))
    gathered = ca.all_gather_unreg(x, out=buf, dim=0)
    gathered_reg = ca.all_gather_reg(x, dim=0)
    total = ca.custom_all_reduce(x)

    parts = torch.cat([x, x + 10], dim=0)
    assert ca.should_custom_rs(parts, dim=0)
    shard = torch.empty_like(x)
    ca.reduce_scatter(parts, shard, dim=0)
    torch.cuda.synchronize()
    dist.barrier()

    expected = torch.cat([torch.ones_like(x), torch.full_like(x, 2)], dim=0)
    assert gathered is buf
    torch.testing.assert_close(gathered, expected)
    torch.testing.assert_close(gathered_reg, expected)
    assert total is not None
    torch.testing.assert_close(total, torch.full_like(x, 3))
    torch.testing.assert_close(shard, torch.full_like(x, 3 + 20 * rank))
    print(f"rank {rank} 通信检查通过")
finally:
    if ca is not None:
        ca.close()
    dist.destroy_process_group()
```
