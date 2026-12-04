# Interleaved SwiGLU7 with padded INT8 output

`aiter.swiglu7_padded_quant(x, inverse, q, scale, valid_cols, out_cols)`
writes a quantized activation and one FP32 scale per row. It fuses the
interleaved SwiGLU7 with column smoothing,
row-wise quantization and zero padding for the following INT8 projection.

```python
import aiter
import torch

rows, valid, width = 17, 10920, 11008
x = torch.randn(rows, 21888, device="cuda", dtype=torch.bfloat16)
inverse = torch.ones(width, device=x.device, dtype=torch.float32)
q = torch.empty((rows, width), device=x.device, dtype=torch.int8)
scale = torch.empty(rows, device=x.device, dtype=torch.float32)
aiter.swiglu7_padded_quant(x, inverse, q, scale, valid, width)
```

For each valid pair, the even column holds the gate and the odd column holds
the value. The operator caps the gate at 7, clips the value to [-7, 7], and
computes `(gate * sigmoid(1.702 * gate)) * (value + 1)` in FP32. It rounds
this result to BF16 before multiplying by the FP32 inverse smoothing scale.
The row maximum is the largest absolute smoothed value, treating NaNs as
zero for the reduction. The output scale is `maximum / 127`. Quantization
uses the FP32 multiplier obtained by dividing 127 by the maximum in FP64
(zero for a zero maximum), rounds ties to even, and clamps to [-127, 127].
A NaN quantized value maps to -128. Columns beyond `valid_cols` produce
literal zero bytes. Trailing input pairs and inverse coefficients are ignored.

All four tensors must be contiguous and on the same GPU. Each output must
be disjoint from the inputs and the other output. The input row pitch in BF16
elements must be divisible by 8 and at least twice `valid_cols`. Both column
counts must be multiples of 4 with `0 < valid_cols <= out_cols <= 12288`.
The vector loads require 16-byte alignment of `x` and `inverse` and 4-byte
alignment of `q`. Zero rows are supported.

The HIP kernel uses 64-lane waves. The DPP row-maximum reduction is
specialized for gfx936. Other wave64 targets use shuffle reductions. The
shared-memory lookup window and launch sizes were tuned on gfx936, which
is also the hardware used for the bitwise tests and timings in MR !469.
Other wave64 architectures require separate validation. Its first nonempty call per device builds
a 256 KiB gate table and synchronizes the current stream to publish it.
Warm up on each device before graph capture. Later calls enqueue one kernel
on the caller's current stream. Each block stages the two frequently used
BF16 magnitude windows in 16 KiB of shared memory and processes up to 16 rows.

Run the bitwise regression tests with
`python -m pytest -q op_tests/test_swiglu7_padded_quant.py`.

Run `python op_tests/bench_swiglu7_padded_quant.py --rows 16384 64513` to time the public API. The benchmark reports the median of six ten-call GPU-event batches after five warmups.
