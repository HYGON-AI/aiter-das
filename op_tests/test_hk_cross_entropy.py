# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CE interface tests using real Torch CPU/Meta dispatch, without HIP or a JIT build."""

from contextlib import ExitStack
import importlib.util
import re
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import DEFAULT, Mock, call, patch

import torch


ROOT = Path(__file__).resolve().parents[1]
ENABLE = "AITER_ENABLE_HIPKITTENS"
CE = "module_hk_bridge_ce"
OPTIONS = dict(ignore_index=-(2**40), label_smoothing=0.125, z_loss=0.01)


def load_file(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tensors(device="meta", dtype=torch.bfloat16, labels=torch.int32, vocab=128256):
    return (
        torch.empty_strided((3, vocab), (vocab + 7, 1), device=device, dtype=dtype),
        torch.empty(3, device=device, dtype=labels),
        torch.empty(3, device=device, dtype=torch.float32),
        torch.empty(3, device=device, dtype=torch.float32),
    )


class SimulatedHCU(torch.Tensor):
    """CPU storage only. The mocked native consumer never dereferences tensors."""

    @property
    def is_cuda(self):
        return True

    @property
    def device(self):
        return torch.device("cuda", 2)


MOE = "module_hk_bridge_moe"
I, F, H = torch.int32, torch.float32, torch.float16


def buf(*shape, dtype=H):
    return torch.empty(shape, dtype=dtype, device="cpu").as_subclass(SimulatedHCU)


class BridgeCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.guard = load_file("_b.jit.utils.torch_guard", "aiter/jit/utils/torch_guard.py")
        jit, ops = ModuleType("_b.jit"), ModuleType("_b.ops")
        jit.core = None
        with patch.dict(sys.modules, {"_b.jit": jit, "_b.ops": ops, cls.guard.__name__: cls.guard}):
            def load(n):
                return load_file("_b.ops." + n, "aiter/ops/" + n + ".py")
            cls.b = ops._hk_bridge = load("_hk_bridge")
            cls.ce = load("hk_cross_entropy")
            cls.m = load("hk_moe")

    @classmethod
    def tearDownClass(cls):
        if cls.guard.aiter_lib is not None:
            cls.guard.aiter_lib._destroy()

    def setUp(self):
        self.b._modules.clear()
        self.core = self.b.core = Mock(AITER_REBUILD=0)
        self.core.__package__ = "_b.jit"
        both = ("gfx936", "gfx938")
        self.core._HK_BRIDGE_TARGETS = {CE: both, MOE: both}
        self.core._hk_bridge_skip_reason.return_value = None
        self.stream = SimpleNamespace(device=torch.device("cuda", 2), cuda_stream=91)
        self.core.get_configured_gfx.return_value = "native"
        self.core.get_gfx.return_value = "gfx938"
        self.ext = self.core.get_module.return_value
        self.ext.build_arch = "gfx938"
        self.props = Mock(gcnArchName="gfx938:xnack-")
        self.capture = Mock(return_value=False)
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(os.environ, {ENABLE: "1"}))
        self.device = stack.enter_context(patch.multiple(
            torch.cuda, device=DEFAULT, get_device_properties=Mock(return_value=self.props),
            is_current_stream_capturing=self.capture, current_stream=Mock(return_value=self.stream)
        ))["device"]

    def payload(self, op, file, start, stop="m.def("):
        text = (ROOT / "csrc" / file).read_text().split(start, 1)[1].split(stop, 1)[0]
        if file.endswith("ce_pybind.cu"):
            common, arms = text.split("if constexpr(Backward)")
            backward, forward = arms.split("} else {")
            text = common + (backward if op is self.ext.cross_entropy_bwd else forward)
        keys = re.findall(r'(?:p\[|\.view\(|\.get\(|, )"([a-z_]+)"', text)
        args = op.call_args.kwargs
        self.assertEqual(set(args), set(keys) | {"stream_ptr"})
        self.assertEqual(args["stream_ptr"], 91)
        return args


class TestBackward(BridgeCase):
    def setUp(self):
        super().setUp()
        self.op = self.ce.hk_cross_entropy_bwd
        self.grad, self.lse = buf(3, dtype=F), buf(3, dtype=F)
        self.x = buf(3, 10)[:, :8]
        self.args = self.grad, self.x, buf(3, dtype=I), self.lse, buf(3, 8)

    def test_both_directions_share_one_extension(self):
        self.ce.hk_cross_entropy_fwd(self.x, self.args[2], buf(3, dtype=F), self.lse, **OPTIONS)
        self.op(*self.args, **OPTIONS)
        self.ext.cross_entropy_fwd.assert_called_once()
        self.ext.cross_entropy_bwd.assert_called_once()
        self.core.get_module.assert_called_once_with(CE)

    def test_meta(self):
        for dt in (H, torch.bfloat16):
            x = torch.empty(3, 8, device="meta", dtype=dt)
            g = torch.empty(3, device="meta")
            self.assertIsNone(self.op(g, x, g.long(), g, torch.empty_like(x), **OPTIONS))
            with self.assertRaisesRegex(ValueError, "overlap"):
                self.op(g, x, g.long(), g, x, **OPTIONS)
        schema = torch.ops.aiter._hk_cross_entropy_bwd.default._schema
        self.assertEqual([a.name for a in schema.arguments if a.alias_info and a.alias_info.is_write], ["dx"])
        self.device.assert_not_called()

    def test_options_and_shapes(self):
        for k in OPTIONS:
            with self.assertRaises(TypeError):
                self.op(*self.args, **{n:v for n,v in OPTIONS.items() if n != k})
        for k,v in (("ignore_index", True), ("ignore_index", 2**63), ("label_smoothing", 1.),
                    ("z_loss", -1), ("z_loss", float("inf")), ("allow_inplace", 1)):
            with self.assertRaises(ValueError):
                self.op(*self.args, **{**OPTIONS, k:v})
        for i,v in [(1,self.x[:, ::2]), (2,self.grad), (0,self.grad[::2]), (4,self.x.float()),
                    (3,self.lse.as_subclass(torch.Tensor)), (4,self.x._neg_view())]:
            args = list(self.args)
            args[i] = v
            with self.assertRaises((TypeError, ValueError)):
                self.op(*args, **OPTIONS)
        self.device.assert_not_called()

    def test_alias_and_exact_inplace(self):
        for y, allow in [(self.x, False), (self.x.as_strided((3,8),(9,1)), True),
                         (self.x.as_strided((3,8),(10,1),1), True)]:
            with self.assertRaisesRegex(ValueError, "overlap"):
                self.op(*self.args[:4], y, **OPTIONS, allow_inplace=allow)
        for i in (0, 2, 3):
            args = list(self.args)
            args[i] = self.x[0, :6].view(args[i].dtype)
            with self.assertRaisesRegex(ValueError, "overlap"):
                self.op(*args[:4], self.x, **OPTIONS, allow_inplace=True)
        self.device.assert_not_called()
        self.op(*self.args[:4], self.x.view_as(self.x), **OPTIONS, allow_inplace=True)
        a = self.payload(self.ext.cross_entropy_bwd, "pybind/hk_bridge_ce_pybind.cu", "void cross_entropy(")
        self.assertTrue(a["allow_inplace"])
        self.core.get_module.assert_called_once_with(CE)

    def test_disabled_capture_and_cache(self):
        with patch.dict(os.environ, {ENABLE:"true"}), self.assertRaises(RuntimeError):
            self.op(*self.args, **OPTIONS)
        self.capture.return_value = True
        with self.assertRaisesRegex(RuntimeError, "warm up"):
            self.op(*self.args, **OPTIONS)
        self.core.get_module.assert_not_called()
        self.capture.return_value = False
        self.op(*self.args, **OPTIONS)
        self.ext.build_arch = "gfx936"
        with self.assertRaisesRegex(RuntimeError, "build_arch"):
            self.op(*self.args, **OPTIONS)
        self.ext.cross_entropy_bwd.assert_called_once()


class TestHKCrossEntropy(BridgeCase):
    def setUp(self):
        super().setUp()
        self.props.gcnArchName = self.ext.build_arch = self.core.get_gfx.return_value = "gfx936"
        self.op = self.ce.hk_cross_entropy_fwd
        self.inputs = tuple(t.as_subclass(SimulatedHCU) for t in tensors("cpu", vocab=32))

    def test_disabled_before_registration_or_device_access(self):
        with patch.object(self.ce, "_registered_fwd") as register:
            for switch in (None, "0", "true"):
                if switch is None:
                    os.environ.pop(ENABLE)
                else:
                    os.environ[ENABLE] = switch
                with self.assertRaisesRegex(RuntimeError, ENABLE):
                    self.op(*self.inputs, **OPTIONS)
            register.assert_not_called()
        self.device.assert_not_called()
        self.assertEqual(self.core.mock_calls, [])

    def test_options_are_explicit(self):
        for key in OPTIONS:
            opts = OPTIONS.copy()
            del opts[key]
            with self.assertRaisesRegex(TypeError, key):
                self.op(*self.inputs, **opts)
        for key, value in (
            ("ignore_index", 2**63), ("ignore_index", True),
            ("label_smoothing", -0.01), ("label_smoothing", 1.0),
            ("label_smoothing", float("nan")), ("z_loss", -1.0),
            ("z_loss", float("inf")),
        ):
            with self.assertRaises(ValueError):
                self.op(*self.inputs, **{**OPTIONS, key: value})
        self.device.assert_not_called()
        self.core.get_module.assert_not_called()

    def test_meta_dispatch_and_output_schema(self):
        for dtype in (torch.float16, torch.bfloat16):
            for labels in (torch.int32, torch.int64):
                args = tensors(dtype=dtype, labels=labels)
                self.assertIsNone(self.op(*args, **OPTIONS))
        schema = torch.ops.aiter._hk_cross_entropy_fwd.default._schema
        writes = [a.name for a in schema.arguments if a.alias_info and a.alias_info.is_write]
        self.assertEqual(writes, ["loss", "lse"])
        self.assertEqual(len(schema.returns), 0)
        self.device.assert_not_called()
        self.assertEqual(self.core.mock_calls, [])

    def test_layout_dtype_and_device_contracts(self):
        x, ids, loss, lse = tensors()
        for index, bad, error in (
            (0, x.float(), TypeError), (1, ids.float(), TypeError),
            (2, loss.half(), TypeError), (3, lse.half(), TypeError),
            (0, x[:, ::2], ValueError), (0, x[:1].expand_as(x), ValueError),
            (0, x[:, :0], ValueError), (1, ids[:2], ValueError),
            (2, loss.view(3, 1), ValueError), (3, lse.view(1, 3), ValueError),
            (3, loss, ValueError), (3, torch.empty(6, device="meta")[::2], ValueError),
            (2, torch.empty_like(loss, requires_grad=True), ValueError),
            (3, torch.empty(3, device="cpu"), ValueError),
        ):
            args = [x, ids, loss, lse]
            args[index] = bad
            with self.subTest(index=index, shape=bad.shape), self.assertRaises(error):
                self.op(*args, **OPTIONS)
        with self.assertRaisesRegex(ValueError, "HCU device"):
            self.op(*tensors("cpu", vocab=32), **OPTIONS)
        self.core.get_module.assert_not_called()

    def test_explicit_launch_and_warm_cache(self):
        for stream in (91, 0):
            self.stream.cuda_stream = stream
            self.assertIsNone(self.op(*self.inputs, **OPTIONS))
            kwargs = self.ext.cross_entropy_fwd.call_args.kwargs.copy()
            for key, expected in zip(("logits", "labels", "loss", "lse"), self.inputs):
                self.assertIs(kwargs.pop(key), expected)
            self.assertEqual(kwargs, dict(OPTIONS, stream_ptr=stream))
        self.assertEqual(self.core.get_module.call_args_list, [call(CE)])
        self.core.compile_ops.assert_not_called()
        self.core.build_module.assert_not_called()
        self.device.assert_called_with(torch.device("cuda", 2))
        os.environ[ENABLE] = "0"
        with self.assertRaisesRegex(RuntimeError, ENABLE):
            self.op(*self.inputs, **OPTIONS)
        with self.assertRaisesRegex(RuntimeError, ENABLE):
            torch.ops.aiter._hk_cross_entropy_fwd(*self.inputs, **OPTIONS)
        self.assertEqual(self.ext.cross_entropy_fwd.call_count, 2)

    def test_cold_jit_builds_only_ce(self):
        self.props.gcnArchName = self.ext.build_arch = self.core.get_gfx.return_value = "gfx938"
        self.core.get_module.side_effect = [ModuleNotFoundError(name=CE), self.ext]
        self.core.get_args_of_build.return_value = dict(
            skip_if=False, md_name="", hip_clang_path=None, torch_exclude=True
        )
        self.op(*self.inputs, **OPTIONS)
        self.assertEqual(self.core.get_module.call_args_list, [call(CE), call(CE)])
        self.core.build_module.assert_called_once_with(md_name=CE, torch_exclude=True)
        self.ext.cross_entropy_fwd.assert_called_once()

    def test_unrelated_import_failure_does_not_trigger_build(self):
        self.core.get_module.side_effect = ModuleNotFoundError(name="other_dependency")
        with self.assertRaises(ModuleNotFoundError):
            self.op(*self.inputs, **OPTIONS)
        self.core.build_module.assert_not_called()

    def test_cached_extension_must_match_device_and_export_ce(self):
        self.ext.build_arch = "gfx938"
        with self.assertRaisesRegex(RuntimeError, "AITER_JIT_DIR"):
            self.op(*self.inputs, **OPTIONS)
        self.ext.cross_entropy_fwd.assert_not_called()
        self.b._modules[CE, 2] = SimpleNamespace(build_arch="gfx936")
        with self.assertRaisesRegex(RuntimeError, "AITER_JIT_DIR"):
            self.op(*self.inputs, **OPTIONS)

    def test_reject_before_launch(self):
        self.capture.return_value = True
        with self.assertRaisesRegex(RuntimeError, "warm up"):
            self.op(*self.inputs, **OPTIONS)
        self.capture.return_value = False
        for arch in ("gfx938", "gfx946"):
            self.props.gcnArchName = arch
            with self.assertRaisesRegex(RuntimeError, "device"):
                self.op(*self.inputs, **OPTIONS)
        self.props.gcnArchName = "gfx936"
        self.core._hk_bridge_skip_reason.return_value = "missing bridge/train.cuh"
        with self.assertRaisesRegex(RuntimeError, "train.cuh"):
            self.op(*self.inputs, **OPTIONS)
        self.core.get_module.assert_not_called()
        self.core.build_module.assert_not_called()
        self.ext.cross_entropy_fwd.assert_not_called()

    def test_device_guard_restores_on_failure(self):
        self.ext.cross_entropy_fwd.side_effect = RuntimeError("launch failed")
        with self.assertRaisesRegex(RuntimeError, "launch failed"):
            self.op(*self.inputs, **OPTIONS)
        self.device.return_value.__exit__.assert_called_once()

    def test_forward_aliases_and_native_contract(self):
        x, ids, loss, lse = self.inputs
        for alias in (loss.view_as(loss), x[0, :6].view(F)):
            with self.assertRaisesRegex(ValueError, "overlap"):
                self.op(x, ids, loss, alias, **OPTIONS)
        self.ext.cross_entropy_fwd.assert_not_called()
        self.op(*self.inputs, **OPTIONS)
        self.payload(self.ext.cross_entropy_fwd, "pybind/hk_bridge_ce_pybind.cu", "void cross_entropy(")
        src = (ROOT / "csrc/pybind/hk_bridge_ce_pybind.cu").read_text()
        for call in ("cross_entropy", "cross_entropy_backward"):
            self.assertIn(f"hk_bridge::{call}<T,I>", src)
        self.assertEqual(src.count("v.finish()"), 2)
        for label in ("int", "int64_t"):
            self.assertIn(f"operator()<{label}>", src)


if __name__ == "__main__":
    unittest.main()
