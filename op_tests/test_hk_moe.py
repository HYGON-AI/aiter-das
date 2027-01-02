# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
import os
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import call, patch

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from op_tests.test_hk_cross_entropy import BridgeCase, ENABLE, F, I, MOE, buf

ROUTE = dict(mode="sigmoid", renormalize=True, routed_scaling_factor=0.7)
SRC = "pybind/hk_bridge_moe_pybind.cu"


class TestMoE(BridgeCase):
    def setUp(self):
        super().setUp()
        self.x, self.logits = buf(3, 8), buf(3, 4, dtype=F)
        self.y = buf(3, 8)
        self.s = self.m.MoEWorkspace(buf(3,2,dtype=I), buf(3,2,dtype=F), buf(7,8),
                                    buf(5,dtype=I), buf(3,2,dtype=I), buf(7,5), buf(7,8))
        self.w1, self.w2 = buf(4,10,8), buf(4,8,5)

    def layer(self, s):
        return self.m.hk_moe_layer(self.x, self.logits, self.w1, self.w2, self.y, s, **ROUTE)

    def test_layer(self):
        with patch("torch.empty", side_effect=AssertionError):
            self.assertIsNone(self.layer(self.s))
        self.assertEqual([c[0] for c in self.ext.method_calls],
                         ["topk", "permute", "grouped_gemm", "grouped_gemm", "unpermute"])
        self.assertEqual([c.kwargs["swiglu"] for c in self.ext.grouped_gemm.call_args_list],
                         [True, False])
        self.payload(self.ext.topk, SRC, 'm.def("topk"')
        self.payload(self.ext.permute, SRC, "void permute(", "void gemm(")
        self.payload(self.ext.grouped_gemm, SRC, "void gemm(", "} // namespace")
        self.payload(self.ext.unpermute, SRC, 'm.def("unpermute"')
        self.assertIs(self.ext.unpermute.call_args.kwargs["out"], self.y)
        self.core.get_module.assert_called_once_with(MOE)

    def test_no_partial_writes(self):
        s = self.s
        for ws in (replace(s, expert_out=s.permuted), replace(s, mid=buf(7,4)),
                   replace(s, row_map=s.topk_ids), replace(s, permuted=buf(5,8)),
                   replace(s, topk_weights=self.logits.view(-1)[:6].view(3,2))):
            with self.assertRaises(ValueError):
                self.layer(ws)
        for bad in (dict(mode="softmax", bias=buf(4,dtype=F)), dict(renormalize=1),
                    dict(mode="other"), dict(routed_scaling_factor=float("nan"))):
            with self.assertRaises(ValueError):
                self.m.hk_moe_topk(self.logits, s.topk_ids, s.topk_weights, **{**ROUTE, **bad})
        self.device.assert_not_called()

    def test_int8_scales(self):
        gemm = self.m.hk_moe_grouped_gemm
        args = buf(7,129,dtype=torch.int8), buf(4,10,129,dtype=torch.int8), self.s.expert_offsets, self.s.mid
        for mode, a, w in (("T",(1,),(4,)), ("R",(7,),(4,10)), ("G128",(7,2),(4,10,2)),
                           ("B128",(7,2),(4,2,1,2))):
            opts = dict(swiglu=True, scale_mode=mode, scale_b=buf(*w,dtype=F))
            gemm(*args, scale_a=buf(*a,dtype=F), **opts)
            self.assertFalse(self.ext.grouped_gemm.call_args.kwargs["column_a"])
            if len(a)==2:
                col = buf(2,7,dtype=F).t()
                gemm(*args, scale_a=col, **opts)
                payload = self.ext.grouped_gemm.call_args.kwargs
                sx = payload["scale_a"]
                self.assertTrue(payload["column_a"] and sx.is_contiguous())
                self.assertEqual((sx.shape,sx.data_ptr()), ((2,7),col.data_ptr()))
            with self.assertRaises((TypeError, ValueError)):
                gemm(*args, scale_a=buf(7,3,dtype=F), **opts)
        self.core.get_module.assert_called_once_with(MOE)

    def test_ocp(self):
        s = self.s
        for dt, enc in [(torch.float8_e4m3fn,"ocp_e4m3fn"), (torch.float8_e5m2,"ocp_e5m2")]:
            a = buf(7,8,dtype=dt)
            self.m.hk_moe_permute(buf(3,8,dtype=dt), s.topk_ids, a, s.expert_offsets,
                                  s.row_map, encoding=enc)
            args = a, buf(4,5,8,dtype=dt), s.expert_offsets, s.mid
            opts = dict(a_encoding=enc, w_encoding=enc, scale_mode="B128", swiglu=False,
                        scale_a=buf(7,1,dtype=F), scale_b=buf(4,1,1,dtype=F))
            self.m.hk_moe_grouped_gemm(*args, **opts)
            for bad in (dict(a_encoding=None), dict(w_encoding=2), dict(scale_mode="R")):
                with self.assertRaises((TypeError, ValueError)):
                    self.m.hk_moe_grouped_gemm(*args, **{**opts, **bad})
        self.core.get_module.assert_called_once_with(MOE)
        for dt in (torch.float8_e4m3fnuz, torch.float8_e5m2fnuz, torch.uint8):
            with self.assertRaises(TypeError):
                self.m.hk_moe_grouped_gemm(buf(7,8,dtype=dt), *args[1:], **opts)
        self.props.gcnArchName = self.core.get_gfx.return_value = "gfx936"
        with self.assertRaisesRegex(RuntimeError, "gfx938"):
            self.m.hk_moe_permute(a, None, None, None, None, encoding=enc)
        with self.assertRaisesRegex(RuntimeError, "gfx938"):
            self.m.hk_moe_grouped_gemm(*args, **opts)

    def test_guard(self):
        with patch.dict(os.environ, {ENABLE:"0"}), self.assertRaises(RuntimeError):
            self.layer(self.s)
        self.device.assert_not_called()
        self.capture.return_value = True
        with self.assertRaisesRegex(RuntimeError, "warm up"):
            self.layer(self.s)
        self.capture.return_value = False
        self.layer(self.s)
        self.capture.return_value = True
        self.ext.unpermute.side_effect = RuntimeError("injected")
        s = self.s
        with self.assertRaisesRegex(RuntimeError, "injected"):
            self.m.hk_moe_unpermute(s.expert_out, s.row_map, s.topk_weights, self.y)
        self.assertIs(self.device.return_value.__exit__.call_args.args[0], RuntimeError)
        self.assertEqual(self.core.get_module.call_args_list, [call(MOE)])


if __name__ == "__main__":
    unittest.main()
