# gfx936 diffusion and tiled INT8 MoE operators

The public
names describe the operation. Both modules target **gfx936** and check the
device before launch. Their kernels assume wave64. The MoE projection kernels
use gfx936 integer matrix instructions and fixed LDS layouts. The CP8 layout
assumes eight context-parallel ranks. All calls operate on the local device
and current stream. The caller supplies output buffers and runs collectives.

## Diffusion projections and layouts

Import `aiter.ops.dit_fusions`. FP32 intermediates, BF16 rounding points and
INT8 scale reductions follow the original inference kernels.

| Entry point | Inputs and results |
|---|---|
| `residual_rmsnorm_smoothquant` | Width 4096. Add an optional BF16 delta to a BF16/FP32 residual, apply RMSNorm, and optionally write residual, BF16 normalized values and smoothed per-row INT8 values with FP32 scales. Pass same-device empty tensors for unused outputs. |
| `qkv_permute_norm_rope` | Use the inverse permutation to gather BF16 Q/K/V, apply modality-dependent Q/K RMSNorm and RoPE, and write separate outputs. Q has 32 heads, K/V have 8, and head width is 128. The two row boundaries select the three weight tables. |
| `qkv_permute_norm_rope_cp8_pack` | Fuse the preceding transform with the CP8 send layout, writing eight contiguous blocks of [rows, 768]. |
| `kv_permute_norm_rope_cp8_pack` | Split-KV variant of the preceding transform, writing eight contiguous blocks of [rows, 256]. |
| `q_permute_norm_rope_cp8_pack` | Split-Q variant of the preceding transform, writing eight contiguous blocks of [rows, 512]. |
| `attn_permute_gate_quant` | Permute BF16 attention outputs, apply an FP32 per-head sigmoid gate, smooth and write a width-4096 INT8 row and scale. |
| `attn_permute_gate_quant_cp8` | Read rank-major video and tail buffers directly, fusing CP8 restore with the preceding transform. |
| `cp8_qkv_pack` | Pack rank-local Q/K/V into the same CP8 send layout. |
| `cp8_attn_slice_restore`, `cp8_attn_output_restore` | Convert one or two rank-major receive buffers to contiguous width-4096 token rows. |
| `gather_kv_rows` | Gather corresponding BF16 key and value rows of width 128 with one index vector. |
| `attention_partition_merge` | Combine two BF16 width-128 attention outputs using FP32 log-sum-exp statistics in [tokens, heads] and [heads, tokens] order. |
| `splitkv_lse_merge` | Reduce up to 64 split-KV partial outputs using their FP32 log-sum-exp statistics. |

## Tiled W8A8 MoE

Import `aiter.ops.tiled_moe_w8a8`. This backend uses head width 256, expert
width 2560 and 64-row GEMM tiles. Pass contiguous buffers in the native
packed projection layout. A tensor with the same dimensions in a different
weight packing is incompatible.

| Entry point | Operation |
|---|---|
| `route_tiles` | Build INT32 expert IDs, start offsets and end offsets from monotonic per-expert route offsets. Unused tiles have expert ID -1. |
| `quantize_dynamic_in_tiles` | Gather each routed token and expert head, smooth and quantize the input tile. |
| `gate_up` | Run paired gate/up INT8 projections and the activation, writing BF16 hidden rows. |
| `quantize_dynamic_down_tiles` | Smooth and quantize the expert hidden rows, optionally packing K in groups of 64 or 128. |
| `fused_gate_up_quant_down` | Combine gate/up, activation and down-input quantization. |
| `down_project_scatter` | Run the expert down projection, multiply by route probability and scatter BF16 outputs. |
| `top6_route_reduce` | Sum six routed BF16 results per head/token in FP32 and write [sequence, heads, 256]. |

All index and metadata tensors are device inputs. Permutation/gather indices
must address existing rows. Route offsets must start at zero, end at the route
count and match the packed expert weights, scales and destination indices.
Use aligned buffers and disjoint input/output storage unless an entry point
explicitly supports in-place output. See the individual signatures for buffer
order and optional modes.

Run the single-device tests with `python -m pytest -q op_tests/test_dit_moe_gfx936.py`
on gfx936. They exercise all the APIs, including CP8 packing/restoration,
using local buffers.

Run `python op_tests/bench_dit_moe_gfx936.py --rows 1024` to time each native operation after validating the public API. The reported latency is the median of six ten-call GPU-event batches after five warmups.

## Native SDMA 8-GPU all_to_all

Import `aiter.ops.sdma_all_to_all`. On 8x gfx936 nodes with `HSA_ENABLE_SDMA=1`,
this module manages one persistent raw `hipMalloc` IPC receive arena (`DEFAULT_ARENA_BYTES`,
1,352 MiB) divided into disjoint slots (`SLOT_QKV`, `SLOT_KV`, `SLOT_Q`, `SLOT_VIDEO`,
`SLOT_TAIL`) and uncached system-scope GPU atomic barrier flags (`hipDeviceMallocUncached`),
enabling zero-CU ring-shifted `hipMemcpyPeerAsync` `all_to_allv` transfers on a dedicated
non-blocking stream.

| Entry point | Operation |
|---|---|
| `init`, `release` | Exchange raw `hipMalloc` IPC handles across an 8-rank `ProcessGroup` and release peer mappings cleanly before stage transitions. |
| `all_to_allv_gather_seq` | Scatter heads / gather sequence tokens into `SLOT_QKV` (or specified slot) returning a zero-copy receive view (optional `async_op` / barrier chaining). |
| `all_to_allv_scatter_seq` | Scatter sequence tokens / gather heads into `SLOT_VIDEO` / `SLOT_TAIL` returning a zero-copy receive view. |
| `all_to_all_equal` | Equal-split 8-GPU zero-copy `all_to_all` over the selected slot. |
| `all_to_allv` | General 8-GPU variable-length `all_to_allv` with optional `output` buffer copy-out or zero-copy arena view. |
