# fused_moe W4A8 moe_c 使能与问题修复报告

术语写法：沿用工作区 AGENTS.md。W4A8 指 INT4 weight（4 位整型权重）与 INT8 activation（8 位整型激活）；moe_c 为后端名称；ABI（应用二进制接口）表示 Python 与 C++ / kernel（内核）之间的数据约定；GEMM（矩阵乘）、JIT（即时编译）、object（目标文件）、pybind（Python 绑定层）、scale（缩放系数）、packed weight（打包权重）、channelwise（逐通道）、gated（带门控）、bf16 / fp16 / fp32 均保留英文写法。M 为 token 数，E 为 expert 数，N 为 intermediate dimension，K 为 model dimension。

证据标注：【代码】为源码确认；【实测】为 授权验证服务器容器日志；【推导】为源码与实测之间的解释；【待验证】表示尚未取得运行结果。本文不报告性能收益。

## 1. 结论和使能范围

【代码】【实测】已在独立 worktree `fix/fused-moe-w4a8-moec` 完成 W4A8 moe_c 使能。加载期调用 `fused_moe_prepare_weights`，配置匹配时重排权重并生成连续 fp32 `S/16` scale；运行期建立 INT8 byte view（字节视图）后调用 moe_c。显式选择 `triton`、配置不匹配或直接传 raw 权重的调用继续走 Triton。

【实测】本轮在授权验证服务器（gfx938）完成 `module_cpp_api` 全部 348 个编译单元的源码构建、链接与加载；完整布局测试 **91/91** 项、默认 `auto` 且无隔离绑定的 W4A8 `full` 套件 **24/24** 项、原始脚本全部 **17 个 M 取值**均通过。21 项诊断数值用例超限比例均为 0%。构建使用独立验证环境过滤禁止参数，另有旧 `module_moe_sum` 加载 defect；范围与证据见第 8 节。

| 情况 | 修改后的行为 | 证据等级 |
| --- | --- | --- |
| 对称 channelwise INT4、INT8 activation、配置匹配、prepared | moe_c；准备阶段重排权重并将 scale 转为 fp32 `S/16` | 【代码】【实测】 |
| `backend="moe_c"` 且无配置 | 准备阶段报错 | 【代码】 |
| `backend="auto"` 且无对应 dtype / shape 配置 | 保持 raw，交给 Triton | 【代码】【实测】 |
| 显式 `backend="triton"` 或未准备的 raw 权重 | 保持 raw weight 与数学 scale S，走 Triton | 【代码】【实测】 |
| non-gated `situ`、不对齐 shape、EP、groupwise、zero point | 明确拒绝 | 【代码】【实测】 |
| gfx946（含 BM256）、gfx928 / gfx92a / gfx936 | 配置匹配时默认放行，无 GPU 数值实测（可用 `backend="triton"` 绕开） | 【待验证】 |

## 2. 工作区与验证环境

| 项目 | 记录 | 证据 |
| --- | --- | --- |
| 本地 worktree | `fused-moe-w4a8-moec`（独立 worktree） | 【代码】Git worktree |
| 分支 / 基线 | `fix/fused-moe-w4a8-moec` / `6d07d49295db9c420c896f3dac2704e383cc82ca` | 【代码】Git HEAD |
| moe_c / CK submodule | `30ca7242fde07ee00916ba4ad7817846e1c955dc` / `985e59c78fccefba6ac3732e8df59dc64944163e` | 【实测】environment.json |
| 服务器 / 容器 / GPU | 授权验证服务器（验证容器），gfx938，72 CU | 【实测】environment.json |
| Python / PyTorch / Triton | 3.10.12 / 2.11.0 / 3.6.0（`boltops` 0.1.0） | 【实测】environment.json |
| 编译器 | DTK 26.04，aicc，clang 18.0.0（HIP 6.2.0） | 【实测】构建日志 |
| 隔离目录 | 验证容器内 `fused_moe_exp/w4a8_moec_20261201/`（`source`、`jit`、`triton_cache`） | 【实测】source_manifest_final.json |

【实测】前轮隔离诊断固定 `AITER_PTQ_I8_BACKEND=legacy`（Triton INT8 激活量化），独立进程单卡（device 0）运行且关闭 graph capture（图捕获），以隔离核对 moe_c 权重与 scale ABI；HIP 量化隔离验证见第 5 节；本轮默认 auto 集成见第 8 节。见环境记录（验证日志 environment.json）。

## 3. 阻断问题与修复方案

### 3.1 UINT8 weight 与 C++ `int8_t*` 接口不匹配

【代码】C++ 侧 `make_w4a8_params` 调用 `b_qweight.data_ptr<int8_t>()`，重排输出为 `torch.uint8`，直接传入会触发 `RuntimeError: expected scalar type Char but found Byte`。

【代码】在 [执行分支](../aiter/fused_moe_router.py#L373) 对权重建立 `.view(torch.int8)` 字节视图，保持底层字节不变；`PreparedMoe` 内保留 `uint8`，避免 INT4 类型推断误判。

[C++ INT8 指针要求](../csrc/py_itfs_moe_c/moe_c_w4a8.cu#L52)；复现日志（验证日志 baseline_r1/02_legacy_byte_bf16_E128_N640_M64_fp32.log）。

### 3.2 低精度 scale 被 C++ 按 `float*` 读取

【代码】weight scale 在 C++ 入口按 `reinterpret_cast<float*>(b_scale.data_ptr())` 读取。若传入 bf16 / fp16（每元素 2 bytes），按 4 bytes `float*` 读取会导致内容错位和步进错误。

【实测】固定 `int8` 权重容器后传入 bf16 scale（即使预先除以 16），GEMM1 仍出现大比例数值超限：

| 输入 scale / M | GEMM1 cosine | GEMM1 超限比例 | GEMM1 relative L2 |
| --- | --- | --- | --- |
| bf16 S / 1 | 0.9902584553 | 99.267578% | 14.222929 |
| bf16 S / 64 | 0.7290059924 | 93.801731% | 11.178457 |
| bf16 S/16 / 1 | 0.7445669174 | 55.195314% | 10.717875 |
| bf16 S/16 / 64 | 0.0061771614 | 51.481479% | 85.610619 |

【代码】准备阶段用 `.to(dtype=torch.float32)` 做数值转换；在 `fused_experts_impl_marlin` 入口（GEMM1 前）及 `invoke_fused_moe_kernel_marlin` 统一校验两组 `w1/w2` 为连续 `torch.int8`、两组 scale 为非空 `torch.float32`。

[C++ scale float* ABI](../csrc/py_itfs_moe_c/moe_c_w4a8.cu#L55)；[入口检查](../aiter/fused_moe_c.py#L4406)；复现日志（验证日志 dtype_isolation/bf16_scale_div16_M64.log）。

### 3.3 fp32 scale 缺少 `S/16` 补偿

【代码】gfx938 的 INT4 解码（`packed & 0xf0f0f0f0` 与 `(packed << 4) & 0xf0f0f0f0`）将权重置于高半字节送入 INT8 点积，相当于数值放大 16 倍；kernel 期望输入数学 scale 的 `S/16`。

【实测】传入未缩放的 fp32 `S` 时，GEMM1 cosine 达 `1.0 / 0.99999964`，但 relative L2 约为 `15`（输出放大 16 倍），经 SiLU 与二次量化后最终 relative L2 达 `5139.78 / 5202.09`。改传 `S/16` 后超限比例降为 0%：

| M | fp32 S 最终 cosine | fp32 S 最终超限比例 | fp32 S/16 最终 cosine | fp32 S/16 最终超限比例 |
| --- | --- | --- | --- | --- |
| 1 | 0.9214090109 | 99.975586% | 0.9999753833 | 0% |
| 64 | 0.9308975935 | 99.993134% | 0.9999477863 | 0% |

【代码】公开接口仍接收数学 scale `S`；补偿仅在 [准备分支](../aiter/fused_moe_layout.py#L512) 执行一次（先克隆原始权重再重排），Triton 路径保持 `S`。

gfx938 INT4 解码（moe_c 子模块 `csrc_for_aiter/936_938/moe_w4a8_utils.h`）；host 契约日志（验证日志 host_contract/01_host_bf16_E128_N640_M1_fp32.log）。

### 3.4 non-gated 形状推导、缓冲区宽度与 `situ` 约束

【代码】`fused_moe._normalize_problem` 原将 `marlin` 布局下满足 `w1.shape[1] == 2 * w2.shape[2]` 的权重视为 `w8a16`（`packed_mul = 1`），导致 non-gated W4A8 形状被误判；现改为 `quant_kind == "w8a16"` 才取 `packed_mul = 1`（[fused_moe.py](../aiter/fused_moe.py#L306)）。

【代码】【实测】`fused_experts_impl_marlin` 的 `intermediate_cache2` 原固定分配 `(M * top_k_num, N // 2)`，导致 non-gated 在激活阶段触发断言；现改为 `N // 2 if is_gated else N`（[fused_moe_c.py](../aiter/fused_moe_c.py#L4553)）。同时在 `_moe_c_match` 与 `fused_experts_impl_marlin` 入口拒绝 `activation == "situ"` 且 `not is_gated`（共享 `_GATED_ONLY_ACTIVATIONS` 及非 marlin 的 `fused_experts_impl` 未改动）。

### 3.5 不对齐 shape 校验与按 `indtype` 查表弃权

【代码】准备阶段在 [W4A8 准备分支](../aiter/fused_moe_layout.py#L501) 校验 3 维 `uint8` 权重，且 `rows` 与 `bytes` 均需为 32 的倍数（`N32` / `K64` 对齐），不再静默返回未重排数据（共享 `w4a8_moe_layout_shuffle` 未改动）。

【代码】【实测】路由与执行侧均按 计算 dtype 对应的 `indtype` 查配置（[fused_moe_router.py](../aiter/fused_moe_router.py#L656)）。`(128,640,4096)` 仅存在 bf16 配置时，fp16 自动回退 Triton 属于预期行为；真实存在 fp16 配置的 `(256,256,7168)` 与 `(192,384,4096)` 可正常走 moe_c 并通过校验。

## 4. 数值与契约验证

【代码】新增 [test_fused_moe_w4a8_moec.py](../op_tests/test_fused_moe_w4a8_moec.py#L1)（使用独立 PyTorch 参考实现，判据：全有限、`cosine >= 0.99`、`torch.isclose(rtol=0.01, atol=0.1)` 超限比例 `<= 3%`，固定种子 `20261201`、`randn / 10`）；并在 [test_moe_layout_prepare.py](../op_tests/test_moe_layout_prepare.py#L616) 补充双架构（模拟 `gfx938`/`gfx946`）准备契约校验与 `wint4a8_gfx946_repack_shuffle` 前向重排计数。

【实测】前轮在授权验证服务器（gfx938）的隔离验证结果（本轮完整默认入口验证见第 8 节）：
- **`full` 套件（24/24）**：包含 4 组 shape（`E/N/K` 为 `128/640/4096` bf16、`256/512/4096` bf16、`256/256/7168` fp16、`192/384/4096` fp16）× `M∈{1,64,1024}`（12 例）、bf16/fp16 输入 scale 转换（2 例）、显式 Triton 与无配置回退 Triton（3 例）、gates 拒绝（1 例）、bf16 non-gated（2 例，cosine `0.9999962` / `0.9999957`）、非法 byte / scale 拒绝（2 例）、以及 2 例显式隔离绑定 HIP 量化。所有数值用例超限比例均为 `0%`，且断言 `raw_unchanged=True`、`cache_hit=True`。
- **准备契约（34/34）**：覆盖 `gfx938`/`gfx946` 两种 shuffle 分支、三种 scale dtype、原始权重不变、连续 `fp32 S/16`、非 256 倍数对齐，以及非法 shape/dtype/scale 拒绝（`gfx938` 环境验证 Python 重排逻辑，不代表 `gfx946` kernel GPU 实测）。
- **入口拒绝（9/9）**：覆盖 `situ_non_gated`、`w1/w2` 非 `int8` 或非连续、`w1_scale/w2_scale` 缺失或 `bf16` 在 GEMM1 前抛出预期异常。

24 项 full 结果（验证日志 review_fix_20261202/full/results.json）；34 项准备契约（验证日志 review_fix_20261202/prepare_contracts.log）；9 项入口拒绝（验证日志 review_fix_20261202/entry_contracts.log）。

## 5. 早期 HIP 量化隔离验证与构建限制记录

【实测】默认 `auto` 分支调用 `dynamic_per_token_scaled_quant`（属于 `module_cpp_api`）。此前此前为隔离验证 HIP 量化算法，测试使用本次源码编译的 `quant_kernels.cuda.o` 建立最小 pybind 绑定：

| dtype / E / N / K / M | 实际 HIP 量化 shape | 最终 cosine | 超限比例 | 日志 |
| --- | --- | --- | --- | --- |
| bf16 / 128 / 640 / 4096 / 64 | `[64,4096]` 和 `[512,640]` | 0.9999477863 | 0% | HIP bf16 记录（验证日志 review_fix_20261202/full/20_fused_bf16_E128_N640_M64_fp32.log） |
| fp16 / 256 / 256 / 7168 / 64 | `[64,7168]` 和 `[512,256]` | 0.9999972582 | 0% | HIP fp16 记录（验证日志 review_fix_20261202/full/21_fused_fp16_E256_N256_M64_fp32.log） |

【实测】历史完整 `module_cpp_api` 构建曾因无关 SGLang 单元长时间编译而中止；最近一次完整布局套件运行在 `240.217` 秒达到测试驱动上限后被中止（`returncode=-15`），只能确认停在 JIT 前置构建阶段，不能把该次耗时全部归因于 SGLang。此前复用旧 SGLang object 的尝试因导出符号过期已作废。本分支仍将 `aiter/jit/core.py` 恢复为 `HEAD`；完整重编另发现 aicc 显示 HIP 6.2.0，而 JIT 实际读取的 hipconfig 返回 6.3.26255，会触发添加禁止参数的分支。此前根据编译器版本推断“不触发”不成立；后续验证在独立构建环境排除该参数，不将此兼容过滤写入分支源码。

完整布局套件中止记录（验证日志 review_fix_20261202/layout_full_result.json）；W4A8 重编日志（验证日志 build_verified_flags.log）；最终补丁（验证日志 patch_final.diff）。

## 6. 使用方式

```python
w1p, w2p, prepared = fused_moe_prepare_weights(
    w1_raw, w2_raw,
    quant_type=QuantType.per_Token,
    quant_dtype_a=torch.int8,
    w1_scale=s1, w2_scale=s2,  # 数学 scale S；不在调用处除以 16
    dtype=hidden_states.dtype,
    topk=topk_ids.shape[1],
    activation="silu",
    backend="auto",          # 指定 moe_c 可要求无配置时直接报错
)
out = fused_moe(
    hidden_states, w1p, w2p, topk_weights, topk_ids,
    quant_type=QuantType.per_Token,
    quant_dtype_a=torch.int8,
    dtype=hidden_states.dtype,
    activation="silu",
    prepared=prepared,
)
```

【代码】原始权重须为 K 方向连续打包的 3 维 `torch.uint8`（`rows` 与 `bytes` 均为 32 的倍数），scale shape 为 `[E, 2*N, 1]`（gated GEMM1）或 `[E, N, 1]`（non-gated GEMM1）与 `[E, K, 1]`（GEMM2）。

## 7. 未验证项与审查结论

| 检查项 | 判定 | 说明 |
| --- | --- | --- |
| 路由与执行配置查找、ABI 与缓存 | 通过【代码】【实测】 | `compute_dtype` 一致、INT8 byte view、连续 `fp32 S/16`、cache hit、raw 不变 |
| non-gated 缓冲区宽度与 `situ` 拒绝 | 通过【代码】【实测】 | 宽度按 `is_gated` 分配；`situ + non-gated` 在路由与入口均拒绝 |
| gfx946（含 BM256）及其他硬件 | 未验证 | 本次仅在授权验证服务器 gfx938 实测；配置匹配默认放行，可用 `backend="triton"` 绕开 |
| 全局 `aiter_moe` 自动适配 | 未实施【代码】 | 直接传 `uint8` 权重或低精度 scale 走 W4A8 moe_c 会在入口提前抛 `TypeError` |
| 完整公共依赖与默认入口集成 | 通过【实测】 | 本轮 `module_cpp_api` 完整构建与加载、91 项布局检查、24 项原生 auto 检查通过；使用外部编译参数兼容过滤，见第 8 节 |
| 原始 `test_moe_w4a8.py` 全 M 列表与极值输入 | 全 M 通过；极值输入未验证 | 全部 17 个 M 取值（1 至 32768）通过；不代表任意输入范围均已验证 |

【审查结论】在 `gfx938`、对称 channelwise、bf16/fp16 与已准备权重下，W4A8 moe_c 的 ABI、scale 与 non-gated 阻断问题已修复，默认 auto 原生集成验证通过。编译参数兼容过滤是本轮环境条件；`gfx946`（含 BM256）、其他架构及极值输入仍待独立实测。

## 8. 完整重编与默认入口验证（2026-12-02）

【实测】隔离目录 `jit_full_build_20261202_no_coerce` 从源码重新构建。验证专用 Python user-site hook 在导入 aiter 前过滤工作区禁止的非法类型合并选项（`coerce-illegal-types=1`），并在编译入口再次检查；13 份 Ninja 配置均无禁止参数或 O0/O1 覆盖，保留 O3。未替换 kernel、算子或量化函数绑定，原 vendor sitecustomize 保持生效；`aiter/jit/core.py` 与基线文本一致。因此，本轮结果须附带该工具链兼容条件。见编译配置（验证日志 full_build_20261202_no_coerce/build_configuration_final.json） 与 兼容机制（验证日志 full_build_20261202_no_coerce/build_compatibility_policy.json）。

【实测】此前含禁止参数的构建尝试已中止并保留为无效记录，未复用到本轮。隔离源码补齐了 worktree 随附的 779 个 gfx938 HSA kernel 资源并逐文件核对 SHA-256；这些是仓库分发资源，C++ JIT object 在新目录重新编译。8 个相关源码文件的 SHA-256 与当前 worktree 逐字节一致。见源码比对（验证日志 full_build_20261202_no_coerce/source_comparison_current.json） 与 HSA 资源清单（验证日志 full_build_20261202/hsa_asset_manifest.json）。

| 验证项目 | 结果 | 耗时 | 证据 |
| --- | --- | --- | --- |
| 完整 module_cpp_api 构建、链接、加载及 top-k 数值检查 | 通过；348 个编译单元，所需导出完整 | 3611.87 秒 | 构建结果（验证日志 full_build_20261202_no_coerce/cpp_api_build_result.json） |
| 完整 test_moe_layout_prepare.py | 91 PASS，0 FAIL，无 SKIP；含双架构 Python 准备契约 | 39.96 秒 | 布局日志（验证日志 full_build_20261202_no_coerce/layout_full.log） |
| W4A8 full，默认 auto，无隔离绑定 | 24/24 通过；21 项数值用例最低 cosine 0.9999461，超限比例均为 0% | 865.01 秒 | 24 项结果（验证日志 full_build_20261202_no_coerce/w4a8_full_native/results.json） |
| 原始 test_moe_w4a8.py 全 M 列表 | 17/17 逐元素比对通过，脚本 returncode=0 | 255.00 秒 | 原始脚本日志（验证日志 full_build_20261202_no_coerce/w4a8_original_all_m.log） |

【实测】原始脚本 M 列表为 `1,2,4,8,16,32,64,96,128,256,512,1024,2048,4096,8192,16384,32768`；固定 fp16、E=256、N=256、K=7168、topk=8。量化遵循生产 auto 判定条件，大输入可切换到 Triton；不把全 M 结果解释为全部执行 HIP 量化。测试保持 `testGraph=False`，本文不报告性能收益。见完整流水线结果（验证日志 full_build_20261202_no_coerce/validation_pipeline_result.json）。

【实测】本轮 Ninja 记录中，SGLang 单元耗时 3123.04 秒，grouped GEMM fp16 / bf16 分别为 1138.28 / 993.98 秒。编译器调用栈从 LLVM loop-strength reduction 推进到 GPU 后端 SelectionDAG 指令选择。此前 240.217 秒中止发生在 JIT 前置构建阶段；本轮完成构建后，完整布局断言仅需 39.96 秒且全部通过，支持将此前事件判为测试驱动总时限不足。不能据本轮单元耗时反推此前 240 秒全部耗在 SGLang。见逐单元编译耗时（验证日志 full_build_20261202_no_coerce/ninja_compile_timings.json）。

【实测】W4A8 相关 10 个依赖模块均完成构建和加载；另行检查的旧 `module_moe_sum` 加载失败：`undefined symbol: _Z11asm_moe_sumRN2at6TensorES1_S1_`。该模块与通过的 `module_moe_c_sum` 不同。其 [构建配置](../aiter/jit/optCompilerConfig.json#L305) 只包含 pybind 源文件，[头文件](../csrc/include/moe_sum.h#L7) 声明了函数，[绑定](../csrc/include/rocm_ops.hpp#L1424) 引用了它，当前源码未找到实现；[执行侧调用](../aiter/fused_moe_asm.py#L154) 已注释。本轮所需测试均未受其阻断，不把该模块记为通过。见独立加载失败记录（验证日志 full_build_20261202_no_coerce/dependencies/module_moe_sum.json）。

【待验证】本轮硬件仅为 gfx938。gfx946（含 BM256）及其他架构、极值输入仍未完成 GPU 数值验证；完整布局测试中模拟 gfx946 的准备契约通过，不替代 gfx946 kernel 实测。
