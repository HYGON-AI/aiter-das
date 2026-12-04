# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Measure warmed GPU-event latency for the AITER operators."""

import argparse
from statistics import median

import torch
from aiter.jit.core import get_module

from test_dit_moe_gfx936 import (
    diffusion_case, dit_fusions, moe_case, tiled_moe_w8a8,
)


class RecordCalls:
    def __init__(self, module):
        self.module = module
        self.args = {}

    def __getattr__(self, name):
        def record(*args):
            self.args[name] = args
            return getattr(self.module, name)(*args)
        return record


def time_batch(op, args):
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    start.record()
    for _ in range(10):
        op(*args)
    end.record()
    end.synchronize()
    return 1000 * start.elapsed_time(end) / 10


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=1024)
    args = parser.parse_args()
    for case, module in ((diffusion_case, dit_fusions), (moe_case, tiled_moe_w8a8)):
        recorded = RecordCalls(module)
        case(recorded, args.rows)
        native = get_module(module.MD_NAME)
        for name, call_args in recorded.args.items():
            op = getattr(native, name)
            for _ in range(5):
                op(*call_args)
            samples = [time_batch(op, call_args) for _ in range(6)]
            print(f"{name} rows={args.rows} median_us={median(samples):.2f}", flush=True)


if __name__ == "__main__":
    main()
