# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU-only MLA contract tests with the native boundary mocked."""

import inspect
import itertools
import math
import os
from pathlib import Path
import re
import sys
from types import ModuleType
import unittest
from unittest.mock import MagicMock, Mock, patch

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from op_tests.test_hk_cross_entropy import ENABLE, ROOT, SimulatedHCU, load_file

MLA = "module_hk_bridge_mla"
E4, E5 = "ocp_e4m3fn", "ocp_e5m2"
B, F = torch.bfloat16, torch.float16
T, H, P = 3, 2, 4


def buf(*shape, dtype=torch.float32):
    return torch.empty(shape, dtype=dtype, device="cpu")


def ids(*shape):
    return buf(*shape, dtype=torch.int32)


class TestHKMLA(unittest.TestCase):
    def setUp(self):
        jit, ops = ModuleType("_mla.jit"), ModuleType("_mla.ops")
        jit.core = self.core = Mock()
        with patch.dict(sys.modules, {"_mla.jit": jit, "_mla.ops": ops}):
            ops._hk_bridge = load_file("_mla.ops._hk_bridge", "aiter/ops/_hk_bridge.py")
            self.m = m = load_file("_mla.ops.hk_mla", "aiter/ops/hk_mla.py")
        env = patch.dict(os.environ, {ENABLE: "1"})
        env.start()
        self.addCleanup(env.stop)
        self.q = buf(T, H, 576, dtype=B)
        self.k = buf(3, P, 1, 576, dtype=B)
        self.out = buf(T, H, 512, dtype=B)
        self.opts = dict(lse=buf(T, H), lse_layout="token_major",
                         softmax_scale=1 / 24, causal=True)
        self.csr = m.MLACSR(ids(3), ids(3), ids(6), ids(2), 2, -1, -1, -1, 2,
                            buf(T * H * 513 * 2))
        self.work = m.MLAWork(ids(6), ids(2), ids(3), ids(2, 8),
                              buf(2, T, H, 512), buf(2, T, H))
        self.args = self.q, self.k, self.out
        self.csr_op = m.hk_mla_v32_csr
        self.work_op = m.hk_mla_v32_work

    def v40(self):
        return ((buf(T, H, 512, dtype=torch.float8_e4m3fn), buf(T, H, 64, dtype=B),
                 buf(3, P, 512, dtype=torch.float8_e4m3fn), buf(3, P, 1, 64, dtype=B),
                 self.out), dict(self.opts, softmax_scale=1 / math.sqrt(512),
                                 nope_format="ocp_e4m3fn_e8m0x14", sink=buf(H)))

    def reduce(self):
        return ((self.work.split_output, self.work.split_lse, self.out,
                 ids(3), ids(2, 2), ids(5)),
                dict(lse=buf(H, T), lse_layout="head_major", out_encoding=None, out_scale=None))

    def test_explicit_signatures_and_separate_schedules(self):
        for name in self.m.__all__:
            if not name.startswith("hk_mla_"):
                continue
            sig = inspect.signature(getattr(self.m, name))
            self.assertTrue(all(p.default is p.empty for p in sig.parameters.values()))
            self.assertIn("lse_layout", sig.parameters)
            if name.endswith(("csr", "work")):
                self.assertIn("softmax_scale", sig.parameters)
                self.assertEqual(set(sig.parameters) & {"csr", "work"}, {name.split("_")[-1]})
        for cls in (self.m.MLACSR, self.m.MLAWork, self.m.MLAFP8):
            self.assertEqual(cls._field_defaults, {})
        with self.assertRaises(TypeError):
            self.csr_op(*self.args, csr=self.work, **self.opts)
        with self.assertRaises(TypeError):
            self.work_op(*self.args, work=self.csr, **self.opts)
        with self.assertRaises(TypeError):
            self.work_op(*self.args, work=self.work, workspace=self.csr.workspace, **self.opts)

    def test_disabled_before_metadata_device_or_import(self):
        os.environ.pop(ENABLE)
        with patch.object(torch, "cuda") as cuda, patch.object(self.m, "_tensor") as metadata:
            for switch in (None, "0", "true"):
                if switch is not None:
                    os.environ[ENABLE] = switch
                for name in self.m.__all__:
                    if not name.startswith("hk_mla_"):
                        continue
                    fn = getattr(self.m, name)
                    with self.assertRaisesRegex(RuntimeError, ENABLE):
                        fn(**dict.fromkeys(inspect.signature(fn).parameters))
            self.assertFalse(cuda.mock_calls or metadata.mock_calls or self.core.mock_calls)

    def test_both_layouts_and_dispatch(self):
        with patch.object(self.m, "_invoke") as invoke:
            for dtype, shape in itertools.product((B, F), [(T, H), (T, 1, H), (T, 1, H, 1)]):
                args = tuple(x.to(dtype) for x in self.args)
                self.csr_op(*args, csr=self.csr, **dict(self.opts, lse=buf(*shape)))
                entry, tensors, params = invoke.call_args.args
                self.assertEqual(entry, "v32_csr")
                self.assertEqual(params["lse_layout"], "token_major")
                self.assertEqual(params["softmax_scale"], 1 / 24)
                self.assertIs(tensors["workspace"], self.csr.workspace)
                self.assertIs(tensors["out"], args[2])
                self.assertNotIn("work_indptr", tensors)
            for records in (ids(0, 8), ids(0)):
                work = self.work._replace(work_indptr=ids(1), work_info=records,
                                          split_output=None, split_lse=None)
                opts = dict(self.opts, lse=buf(H, T), lse_layout="head_major")
                self.work_op(*self.args, work=work, **opts)
                entry, tensors, params = invoke.call_args.args
                self.assertEqual((entry, params["lse_layout"]), ("v32_work", "head_major"))
                self.assertNotIn("workspace", tensors)
                self.assertIs(tensors["work_info"], records)
            empty = self.csr._replace(last=None, indices=ids(0))
            self.csr_op(self.q, buf(0, 1, 576, dtype=B), self.out, csr=empty,
                        **dict(self.opts, lse=None))

    def reject(self, fn, args, **opts):
        with patch.object(self.m, "_invoke") as invoke:
            with self.assertRaises((ValueError, TypeError)):
                fn(*args, **opts)
            invoke.assert_not_called()

    def test_lse_scale_shape_device_and_aliases(self):
        for update in (dict(lse_layout=None), dict(lse_layout="other"),
                       dict(lse_layout="head_major"), dict(lse=buf(T, H, dtype=B)),
                       dict(softmax_scale=1 / math.sqrt(512)), dict(softmax_scale=float("nan")),
                       dict(causal=1), dict(lse=torch.empty((T, H), device="meta"))):
            self.reject(self.csr_op, self.args, csr=self.csr, **dict(self.opts, **update))
        for args in ((self.q, self.k, self.out.float()), (self.q, self.k, self.q),
                     (self.q, self.k, self.q.flatten()[:T*H*512].view_as(self.out)),
                     (self.q[..., :512], self.k, self.out),
                     (self.q, buf(3, P, 2, 576, dtype=B), self.out),
                     (self.q, self.k, torch.empty_like(self.out, requires_grad=True)),
                     (buf(T, H, 577, dtype=B)[..., :576], self.k, self.out)):
            self.reject(self.csr_op, args, csr=self.csr, **self.opts)

    def test_csr_metadata_and_workspace(self):
        for update in (dict(qo_indptr=ids(1)), dict(kv_indptr=ids(4)), dict(max_q=0),
                       dict(indices=ids(3, 2)), dict(last=ids(1)), dict(last=None),
                       dict(last=buf(2)), dict(max_k=2**31), dict(num_kv_splits=-1),
                       dict(window_left=True), dict(window_right=2**31), dict(workspace=None),
                       dict(workspace=buf(1, 2)), dict(workspace=buf(1, dtype=B)),
                       dict(workspace=self.opts["lse"].flatten())):
            self.reject(self.csr_op, self.args, csr=self.csr._replace(**update), **self.opts)
        with self.assertRaisesRegex(ValueError, "HCU"):
            self.csr_op(*self.args, csr=self.csr, **self.opts)
        self.assertFalse(self.core.mock_calls)

    def test_grid_limits_without_allocating_large_tensors(self):
        # Exercise both branches of H mla/kernel.cuh:19-21 with synthetic extents.
        for v40 in (False, True):
            for max_q in (1, 2):
                with self.assertRaisesRegex(ValueError, "grid overflow"):
                    self.m._schedule("csr", self.csr._replace(max_q=max_q), 2,
                                     2**30, 3, P, v40)
        with self.assertRaisesRegex(ValueError, "work grid overflow"):
            self.m._schedule("work", self.work, T, H, 2**30, P, False)

    def test_disjoint_views_and_exact_keyword_sets(self):
        # Non-overlapping slices in the same managed allocation are legal on v3.2.
        pool = buf(self.q.numel() + self.out.numel(), dtype=B)
        q = pool[:self.q.numel()].view_as(self.q)
        out = pool[self.q.numel():].view_as(self.out)
        with patch.object(self.m, "_invoke") as invoke:
            for entry, sched in (("csr", self.csr), ("work", self.work)):
                fn = getattr(self.m, "hk_mla_v32_" + entry)
                fn(q, self.k, out, **{entry: sched}, **self.opts)
                target, tensors, params = invoke.call_args.args
                self.assertEqual(target, "v32_" + entry)
                self.assertFalse(set(tensors) & set(params))
                self.assertEqual(set(tensors) | set(params),
                                 {"q", "kv", "out", *self.opts, *sched._fields})
                self.assertIs(tensors["q"], q)

    def test_work_records_and_partial_shapes(self):
        for update in (dict(work_indptr=ids(0)), dict(work_info=ids(9)), dict(work_info=ids(2, 4)),
                       dict(split_output=None), dict(split_lse=None), dict(split_lse=buf(3, T, H)),
                       dict(split_output=buf(2, 5, 512)), dict(split_output=buf(2, 0, H, 512)),
                       dict(split_lse=self.work.split_output.flatten()[:2*T*H].view(2, T, H))):
            self.reject(self.work_op, self.args, work=self.work._replace(**update), **self.opts)
        with patch.object(self.m, "_invoke"):
            for logshape in ((2, T*H), (2, T*H, 1), (2, T, H), (2, T, H, 1)):
                work = self.work._replace(work_info=ids(16), split_output=buf(2, T*H, 512),
                                          split_lse=buf(*logshape))
                self.work_op(*self.args, work=work, **self.opts)

    def test_reduction_shapes_and_layout(self):
        args, opts = self.reduce()
        fn = self.m.hk_mla_reduce_work_splits
        with patch.object(self.m, "_invoke") as invoke:
            fn(*args, **opts)
            entry, tensors, params = invoke.call_args.args
            self.assertEqual((entry, params["lse_layout"]),
                             ("reduce_work_splits", "head_major"))
            self.assertIs(tensors["partial_map"], args[-1])
            fn(*args[:3], ids(1), ids(0), ids(0), **opts)
        for idx, x in ((3, ids(0)), (4, ids(3)), (4, ids(1, 2)), (5, ids(3, 1))):
            self.reject(fn, (*args[:idx], x, *args[idx+1:]), **opts)
        self.reject(fn, args, **dict(opts, out_scale=buf(H)))
        self.reject(fn, args, **dict(opts, lse_layout="token_major"))

    def test_native_fp8_mixed_precision_matrix_and_reduction(self):
        narrow = [(B, None), (F, None)]
        native = [(torch.float8_e4m3fn, E4), (torch.float8_e5m2, E5)]
        with patch.object(self.m, "_invoke") as invoke:
            for (qd, qe), (kd, ke), (od, oe) in itertools.product(
                    narrow + native, native, narrow + native[:1]):
                fp8 = self.m.MLAFP8(qe, ke, oe, buf(H) if qe else None, buf(1),
                                    buf(1), buf(H) if oe else None)
                args = buf(T, H, 576, dtype=qd), buf(3, P, 576, dtype=kd), buf(T, H, 512, dtype=od)
                self.m.hk_mla_v32_fp8_csr(*args, csr=self.csr, fp8=fp8, **self.opts)
                self.m.hk_mla_v32_fp8_work(*args, work=self.work, fp8=fp8, **self.opts)
                entry, tensors, params = invoke.call_args.args
                self.assertEqual(entry, "v32_fp8_work")
                self.assertIs(fp8.kv_scale, tensors["kv_scale"])
                self.assertEqual(params["q_encoding"], qe)
                self.assertEqual(params["kv_encoding"], ke)
                self.assertEqual(params["out_encoding"], oe)
            self.assertEqual(invoke.call_count, 48)
            args, opts = self.reduce()
            opts.update(out_encoding=E4, out_scale=buf(H))
            self.m.hk_mla_reduce_work_splits(*args[:2], buf(T, H, 512, dtype=torch.float8_e4m3fn),
                                             *args[3:], **opts)
            self.assertEqual(invoke.call_args.args[0], "reduce_work_splits")

    def test_native_encoding_and_scale_rejections(self):
        fn = self.m.hk_mla_v32_fp8_csr
        fp8 = self.m.MLAFP8(None, E4, None, None, buf(1), None, None)
        opts = dict(self.opts, csr=self.csr, fp8=fp8)
        args = self.q, buf(3, P, 576, dtype=torch.float8_e4m3fn), self.out
        for update in (dict(kv_encoding=E5), dict(kv_encoding=None), dict(kv_encoding="fnuz"),
                       dict(q_encoding=E4), dict(out_encoding=E4), dict(q_scale=buf(1)),
                       dict(kv_scale=buf(H)), dict(out_scale=buf(H)),
                       dict(v_scale=buf(1, dtype=B))):
            self.reject(fn, args, **dict(opts, fp8=fp8._replace(**update)))
        for dt in (torch.float8_e4m3fnuz, torch.float8_e5m2fnuz, torch.uint8, B):
            self.reject(fn, (self.q, buf(3, P, 576, dtype=dt), self.out), **opts)
        self.reject(fn, (*args[:2], buf(T, H, 512, dtype=torch.float8_e5m2)),
                    **dict(opts, fp8=fp8._replace(out_encoding=E5)))
        self.reject(self.csr_op, args, csr=self.csr, **self.opts)

    def test_v40_separate_nope_rope_and_format(self):
        args, opts = self.v40()
        fn = self.m.hk_mla_v40_csr
        with patch.object(self.m, "_invoke") as invoke:
            fn(*args, csr=self.csr, **opts)
            self.m.hk_mla_v40_work(*args, work=self.work, **dict(opts, sink=None))
            entry, tensors, params = invoke.call_args.args
            self.assertEqual(entry, "v40_work")
            self.assertEqual(params["softmax_scale"], 1 / math.sqrt(512))
            self.assertIs(tensors["kv_rope"], args[3])
            self.assertIs(tensors["q"], args[0])
            self.assertIsNone(tensors["sink"])
        for change in (dict(softmax_scale=1 / 24), dict(nope_format=E4), dict(sink=buf(1)),
                       dict(sink=buf(H, dtype=B))):
            self.reject(fn, args, csr=self.csr, **dict(opts, **change))
        cache = buf(3, P, 1, 584, dtype=torch.uint8)
        sliced = cache.flatten()[:3*P*512].view(torch.float8_e4m3fn).reshape(3, P, 512)
        for idx, x in ((0, args[0].view_as(args[0])), (1, args[1].half()),
                       (2, cache), (2, sliced), (2, args[2].view(torch.uint8)),
                       (2, buf(3, P, 512, dtype=torch.float8_e4m3fnuz)),
                       (3, buf(3, P, 128, dtype=B)), (4, self.out.half())):
            self.reject(fn, (*args[:idx], x, *args[idx+1:]), csr=self.csr, **opts)

    def test_arch_gate_and_stream_before_native_entry(self):
        # Simulate the private launch boundary. All actual storage stays on CPU.
        out = Mock(is_cuda=True, device=torch.device("cuda", 1))
        self.core._HK_BRIDGE_TARGETS = {MLA: ("gfx936", "gfx938")}
        self.core.get_gfx.return_value = "gfx936"
        self.core.get_configured_gfx.return_value = "native"
        with (
            patch.object(torch, "cuda", MagicMock()) as cuda,
            patch.object(self.m.bridge, "_load") as build,
        ):
            cuda.get_device_properties.return_value.gcnArchName = "gfx936:xnack-"
            cuda.is_current_stream_capturing.return_value = False
            cuda.current_stream.return_value.cuda_stream = 1234
            cuda.current_stream.return_value.device = out.device
            # Invalid outputs must never be inspected on gfx936.
            q = self.q.as_subclass(SimulatedHCU)
            for kind, sched in (("csr", self.csr), ("work", self.work)):
                opts = {kind: sched, **self.opts}
                with self.assertRaisesRegex(RuntimeError, "gfx938"):
                    getattr(self.m, "hk_mla_v32_fp8_" + kind)(q, None, object(), fp8=None, **opts)
                with self.assertRaisesRegex(RuntimeError, "gfx938"):
                    getattr(self.m, "hk_mla_v40_" + kind)(
                        q, None, None, None, object(), sink=None, nope_format=None, **opts)
            args, opts = self.reduce()
            with self.assertRaisesRegex(RuntimeError, "gfx938"):
                self.m.hk_mla_reduce_work_splits(q, None, object(), *args[3:],
                                                **dict(opts, out_encoding=E4))
            build.assert_not_called()
            build.return_value.build_arch = "gfx936"
            self.m._invoke("v32_csr", {"out": out}, {"lse_layout": "head_major"})
            build.return_value.v32_csr.assert_called_once_with(
                out=out, stream_ptr=1234, lse_layout="head_major")
            build.assert_called_once_with(MLA)
            build.return_value.v32_work = None
            with self.assertRaisesRegex(RuntimeError, "fresh AITER_JIT_DIR"):
                self.m._invoke("v32_work", {"out": out}, {})
            cuda.get_device_properties.return_value.warp_size = 32
            with self.assertRaisesRegex(RuntimeError, "Wave64"):
                self.m._invoke("v32_csr", {"out": out}, {})
            cuda.current_stream.return_value.device = torch.device("cuda", 0)
            with self.assertRaisesRegex(ValueError, "stream device"):
                self.m._invoke("v32_csr", {"out": out}, {})

    def test_native_contract_source(self):
        header = (ROOT / "csrc/pybind/hk_bridge_mla_pybind.cu").read_text(encoding="utf8")
        tensor = (ROOT / "csrc/include/hk_bridge_tensor.h").read_text(encoding="utf8")
        for check in ('.trusted_device_pointers = false', '!= 512', 'storage_offset', 'is_contiguous'):
            self.assertIn(check, tensor)
        for field in ('a.order = order(p)',
                      'a.scale = p.get("softmax_scale")', 'a.workspace = p.view("workspace")',
                      'a.work_indptr = p.view("work_indptr")', 'partial_map, lse, layout, scale',
                      'm.def(csr,', 'm.def(work,', 'p.get("out_encoding")'):
            self.assertIn(field, header)
        for suffix, call in (("v32", "a.v32<T>()"), ("v32_fp8", "a.v32_fp8<Q, K, O>()"),
                             ("v40", "a.v40()")):
            self.assertIn(call, header)
            self.assertIn("std::sqrt(512.0)" if suffix == "v40" else "1.f / 24.f", header)
        self.assertNotIn("module_custom_all_reduce", header)

    def test_python_payload_matches_each_native_reader(self):
        # Compare the actual Python keyword sets with the native reader sites.
        # This detects a renamed/missing/duplicate field without compiling HIP.
        header = (ROOT / "csrc/pybind/hk_bridge_mla_pybind.cu").read_text(encoding="utf8")
        prefix, attention = header.split("void bind_attention(", 1)
        common, schedules = attention.split("if(work)", 1)
        work, csr = schedules.split("else", 1)
        csr, variants = csr.split("void v32(", 1)
        reduction = variants.split("void reduce_work_splits(", 1)[1]
        v40, options = self.v40()
        fp8 = self.m.MLAFP8(None, E4, None, None, buf(1), None, None)
        mixed = self.q, buf(3, P, 576, dtype=torch.float8_e4m3fn), self.out
        with patch.object(self.m, "_invoke") as invoke:
            for family, args, opts in (("v32", self.args, self.opts),
                                       ("v32_fp8", mixed, dict(self.opts, fp8=fp8)),
                                       ("v40", v40, options)):
                for kind, schedule in (("csr", self.csr), ("work", self.work)):
                    fn = getattr(self.m, f"hk_mla_{family}_{kind}")
                    fn(*args, **opts, **{kind: schedule})
            args, opts = self.reduce()
            self.m.hk_mla_reduce_work_splits(*args, **opts)
        self.assertEqual(invoke.call_count, 7)
        for invocation in invoke.call_args_list:
            entry, tensors, params = invocation.args
            if entry == "reduce_work_splits":
                reader = prefix + reduction
            else:
                variant, schedule = entry.rsplit("_", 1)
                reader = prefix + common + (csr if schedule == "csr" else work)
                reader += header.split("void " + variant + "(", 1)[1].split("\n}", 1)[0]
            keys = re.findall(r'(?:view|get)\("([a-z_]+)"', reader)
            self.assertCountEqual(keys, [*tensors, *params])
            self.assertIn("p.context()", reader)


if __name__ == "__main__":
    unittest.main()
