# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.

"""Measure warmed GPU-event latency for the AITER operators."""

import argparse
from statistics import median

import torch
import aiter


def elapsed(op, args):
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    start.record()
    for _ in range(10):
        op(*args)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 10


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", default=[16384, 64513])
    options = parser.parse_args()
    torch.manual_seed(1128)
    for rows in options.rows:
        x = torch.randn((rows, 21888), device="cuda", dtype=torch.bfloat16)
        inverse = torch.rand(11008, device="cuda") + 0.1
        q = torch.empty((rows, 11008), device="cuda", dtype=torch.int8)
        scale = torch.empty(rows, device="cuda", dtype=torch.float32)
        args = (x, inverse, q, scale, 10920, 11008)
        op = aiter.swiglu7_padded_quant
        for _ in range(5):
            op(*args)
        samples = [elapsed(op, args) for _ in range(6)]
        print(f"rows={rows} median_ms={median(samples):.4f}")


if __name__ == "__main__":
    main()
