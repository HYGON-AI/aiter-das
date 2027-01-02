# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU-only tests of JIT selection and the flags handed to the extension builder."""

import ctypes  # noqa: F401 - initialize sysconfig before mocking os.path.isfile
import importlib.util
import inspect
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, call, patch


CORE = Path(__file__).resolve().parents[1] / "aiter/jit/core.py"
CE, MLA, MOE = HK = ("module_hk_bridge_ce", "module_hk_bridge_mla", "module_hk_bridge_moe")
TARGETS = (("gfx936", (26, 10)), ("gfx938", (26, 4)))
ENABLE = "AITER_ENABLE_HIPKITTENS"
ROOT = "HIP_KITTENS_DAS_DIR"
FTZ = "-fgpu-flush-denormals-to-zero"
NO_FTZ = "-fno-gpu-flush-denormals-to-zero"
COERCE = "-mllvm -amdgpu-coerce-illegal-types=1"
LIMIT = "--gpu-max-threads-per-block=512"


class TestHipKittensJIT(unittest.TestCase):
    def setUp(self):
        self.git = shutil.which("git")
        env = patch.dict(
            os.environ, {"GPU_ARCHS": "gfx936", "AITER_JIT_DIR": "/unused"}, clear=True
        )
        env.start()
        self.addCleanup(env.stop)
        self.core = self.load_core()

    def load_core(self, source=None):
        # Load the real setup.py entry point without importing aiter, Torch or HIP.
        spec = importlib.util.spec_from_file_location("jit.core", CORE)
        core = importlib.util.module_from_spec(spec)
        with (
            patch.dict(sys.modules, {"cpp_extension": Mock(), "torch": None}),
            patch.object(sys, "path", sys.path.copy()),
            patch.object(Path, "glob", return_value=[]),
            patch("os.makedirs"),
        ):
            sys.modules.pop("chip_info", None)
            if source is None:
                spec.loader.exec_module(core)
            else:
                exec(compile(source, str(CORE), "exec"), vars(core))
        core.check_numa = Mock()
        core.importlib = Mock()
        core.mp_lock = Mock(side_effect=lambda **kw: kw["MainFunc"]())
        return core

    def enable(self, arch="gfx936"):
        os.environ.update({ENABLE: "1", ROOT: "/hk", "GPU_ARCHS": arch})
        self.core.get_gfx.cache_clear()

    def build_args(self, name):
        cfg = self.core.get_args_of_build(name)
        cfg["md_name"] = name
        # As in compile_ops, do not forward config-only keys to the builder.
        return {key: cfg[key] for key in inspect.signature(self.core.build_module).parameters}

    def bridge(self, arch="gfx938"):
        jit = ModuleType("_hk.jit")
        jit.core = self.core
        spec = importlib.util.spec_from_file_location(
            "_hk.ops._hk_bridge", CORE.parents[1] / "ops/_hk_bridge.py"
        )
        bridge = importlib.util.module_from_spec(spec)
        torch = MagicMock()
        with patch.dict(sys.modules, {"_hk.jit": jit, "torch": torch}):
            spec.loader.exec_module(bridge)
        self.cuda = torch.cuda
        self.cuda.get_device_properties.return_value.gcnArchName = arch + ":xnack-"
        self.cuda.is_current_stream_capturing.return_value = False
        self.device = SimpleNamespace(type="cuda", index=0)
        self.cuda.current_stream.side_effect = lambda device: SimpleNamespace(device=device, cuda_stream=1)
        return bridge

    def test_prebuild_never_aggregates_bridge(self):
        with patch.dict(sys.modules, {"torch": Mock()}):
            before = self.core.get_args_of_build("all")
            self.enable()
            with patch("os.path.isfile", side_effect=AssertionError("looked for H")):
                after = self.core.get_args_of_build("all")
        self.assertEqual(before, after)
        names = {item["md_name"] for item in after[0]}
        self.assertTrue(names.isdisjoint(HK))
        self.assertFalse(any("KITTENS" in f for f in after[1]["flags_extra_hip"]))
        self.assertNotIn("/hk", after[1]["extra_include"])

    def build_flags(
        self, name=CE, *, extra=(), host=(), reject=None, aicc=True, dtk=(26, 10)
    ):
        core = self.core
        core.get_hip_version = lambda: "6.3.0"
        core.detect_dtk_env = lambda: True
        core.get_dtk_version = lambda: dtk
        core._aicc_available = lambda: aicc
        core.executable_path = lambda _: "/bin/aicc" if aicc else "/bin/hipcc"
        core.hip_flag_checker = Mock(side_effect=lambda flag, *_: flag != reject)
        core.check_and_set_ninja_worker = Mock()
        with (
            patch.dict(sys.modules, {"torch": Mock()}),
            patch("os.path.isfile", return_value=True),
            patch("os.makedirs"),
            patch("os.remove"),
            patch("shutil.copy"),
            patch("shutil.which", return_value="/bin/aicc" if aicc else None),
        ):
            cfg = self.build_args(name)
            cfg["flags_extra_hip"].extend(extra)
            cfg["flags_extra_cc"].extend(host)
            if name in HK:
                self.assertTrue(cfg["torch_exclude"])
                root = os.environ[ROOT]
                self.assertEqual(
                    cfg["extra_include"], [root, os.path.join(root, "include")]
                )
                self.assertTrue(Path(cfg["srcs"][0]).is_file())
                self.assertEqual([Path(p).name for p in cfg["srcs"]],
                                 [name.removeprefix("module_") + "_pybind.cu"])
            core.build_module(**cfg)
        return core._jit_compile.call_args.kwargs["extra_cuda_cflags"]

    def test_driver_log_matches_probes_and_builder(self):
        self.enable()
        for aicc in (True, False):
            driver = "/bin/aicc" if aicc else "/bin/hipcc"
            with self.assertLogs(self.core.logger, "INFO") as logs:
                flags = self.build_flags(aicc=aicc)
            record = next(s for s in logs.output if "use_aicc=" in s)
            self.assertIn(f"driver={driver} realpath={os.path.realpath(driver)} ", record)
            self.assertIn(f"use_aicc={aicc}", record)
            self.assertEqual(LIMIT in flags, aicc)
            probes = self.core.hip_flag_checker.call_args_list
            self.assertEqual({call.args[2] for call in probes}, {driver})
            self.assertEqual(self.core._jit_compile.call_args.kwargs["hipcc_path"], driver)

    def test_module_flags(self):
        override = "--gpu-max-threads-per-block=256"
        conflicts = ("-mcode-object-version=6", "-fslp-vectorize")
        for arch, dtk in TARGETS:
            self.enable(arch)
            expected = self.build_flags(dtk=dtk)
            self.assertIn(f"-DKITTENS_{arch.upper()}", expected)
            self.assertIn(f"--offload-arch={arch}", expected)
            for name in HK:
                with self.subTest(arch=arch, name=name):
                    self.assertEqual(self.build_flags(name, dtk=dtk), expected)
                    with self.assertRaisesRegex(RuntimeError, NO_FTZ):
                        self.build_flags(name, dtk=dtk, reject=NO_FTZ)
                    for aicc in (True, False):
                        for version in ((26, 4), (26, 10)):
                            extra = (FTZ, NO_FTZ, override) + (conflicts if version == (26, 10) else ())
                            flags = self.build_flags(name, extra=extra, aicc=aicc, dtk=version)
                            self.assertFalse(set(flags).intersection((FTZ, *conflicts)))
                            self.assertEqual(flags.count(NO_FTZ), 1)
                            # Only aicc replaces a caller-specified thread limit.
                            self.assertEqual(flags.count(override), int(not aicc))
                            self.assertEqual(flags.count(LIMIT), int(aicc))
                            self.assertEqual(COERCE in flags, aicc)
                            for flag in ("-mcode-object-version=5", "-fno-slp-vectorize"):
                                self.assertEqual(flags.count(flag), int(version == (26, 10)))

    def test_required_flags_fail_closed(self):
        self.enable()
        for flag in (NO_FTZ, LIMIT, "-fno-slp-vectorize", "-DKITTENS_HCU"):
            with self.assertRaisesRegex(RuntimeError, flag):
                self.build_flags(reject=flag)
        for flag in (FTZ, NO_FTZ):
            with self.assertRaisesRegex(RuntimeError, "FTZ"):
                self.build_flags(host=[flag])
        with self.assertRaisesRegex(ValueError, "conflicting"):
            self.build_flags(extra=["-DKITTENS_GFX938"])
        os.environ["CK_CODE_OBJECT_VERSION"] = "6"
        with self.assertRaisesRegex(ValueError, "version 5"):
            self.build_flags()
        self.core._jit_compile.assert_not_called()

    def test_existing_modules_keep_their_flags(self):
        # Softmax already requests NO_FTZ in addition to the common FTZ flag.
        for name in ("module_softmax", "module_activation"):
            os.environ.pop(ENABLE, None)
            before = self.build_flags(name)
            self.enable()
            self.assertEqual(before, self.build_flags(name))
            self.assertIn(FTZ, before)
            self.assertEqual(NO_FTZ in before, name == "module_softmax")
            self.assertNotIn(LIMIT, before)
            self.assertNotIn("-fno-slp-vectorize", before)

    def test_pinned_module_builds(self):
        # Read both pinned files locally. No checkout, source generation or compiler.
        if not self.git:
            self.skipTest("needs local Git history")
        ref = "98df45f6ad585bd44233f83af9bc20d5a2b66016"
        git = [self.git, "--no-replace-objects", "cat-file"]
        opts = dict(cwd=CORE.parent, env={"GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": ""})
        if subprocess.run([*git, "-e", ref], **opts, capture_output=True).returncode:
            self.skipTest("baseline absent from local Git history")

        def pinned(file):
            return subprocess.check_output([*git, "blob", f"{ref}:aiter/jit/{file}"], **opts)

        config = "optCompilerConfig.json"
        data = pinned(config)
        base = self.load_core(pinned("core.py"))
        base.open = lambda *a, **k: io.BytesIO(data)
        old = json.loads(data)
        now = json.loads(CORE.with_name(config).read_bytes())
        self.assertEqual(len(old), 77)
        self.assertEqual(now.keys() - old.keys(), set(HK))
        self.assertEqual({n: now[n] for n in old}, old)

        def snapshot(core):
            core.get_gfx.cache_clear()
            core._jit_compile.reset_mock()
            core.subprocess = Mock()
            core.rename_cpp_to_cu = lambda src, *a, **k: list(src)
            with patch.object(self, "core", core), patch.dict(sys.modules, {"torch": Mock()}):
                result = {"all": core.get_args_of_build("all")}
                for name in old:
                    cfg = core.get_args_of_build(name)
                    self.build_flags(name, dtk=dtk)
                    result[name] = (cfg, core._jit_compile.call_args)
                self.assertEqual(core._jit_compile.call_count, len(old))
                return result

        for arch, dtk in TARGETS:
            self.enable(arch)
            del os.environ[ENABLE]
            reference = snapshot(base)
            self.assertEqual(snapshot(self.core), reference)
            os.environ[ENABLE] = "1"
            self.assertEqual(snapshot(base), reference)
            self.assertEqual(snapshot(self.core), reference)

    def test_header_closure(self):
        # Check each family independently, including headers that only the
        # gfx938 preprocessor branch includes, even on a half-precision call.
        groups = (
            (CE, "train", "loss common", "fp8 kernel activation matrix workspace"),
            (MLA, "mla", "kernel work decode matrix stream common workspace", "fp8 v40"),
            (MOE, "moe", "kernel grouped routing reorder common", "fp8"),
        )
        for arch, _ in TARGETS:
            self.enable(arch)
            for name, family, common, native in groups:
                files = common.split() + (native.split() if arch == "gfx938" else [])
                headers = ["include/kittens.cuh", "kernels/hcu/bridge/tensor.cuh",
                           f"kernels/hcu/bridge/{family}.cuh"]
                headers.extend(f"kernels/hcu/{family}/{f}.cuh" for f in files)
                paths = {os.path.join("/hk", h) for h in headers}
                with patch("os.path.isfile", return_value=True) as probe:
                    self.assertFalse(self.core.get_args_of_build(name)["skip_if"])
                self.assertEqual({c.args[0] for c in probe.call_args_list}, paths)
                for missing in paths:
                    with patch("os.path.isfile", side_effect=lambda p: p != missing):
                        self.assertTrue(self.core.get_args_of_build(name)["skip_if"], missing)
                        with self.assertRaisesRegex(ModuleNotFoundError, ROOT):
                            self.core.get_module(name)
        self.core.importlib.import_module.assert_not_called()

    def test_cache_rechecks(self):
        self.enable("gfx938")
        core = self.core
        with patch("os.path.isfile", return_value=True):
            for name in HK:
                ext = SimpleNamespace(build_arch="gfx938")
                core.importlib.import_module.return_value = ext
                self.assertIs(core.get_module(name), ext)
                with patch.dict(os.environ, {ENABLE: "0"}):
                    with self.assertRaisesRegex(ModuleNotFoundError, ENABLE):
                        core.get_module(name)
                with patch.dict(os.environ, {"GPU_ARCHS": "gfx936;gfx938"}):
                    with self.assertRaisesRegex(ModuleNotFoundError, "requires a single"):
                        core.get_module(name)
                ext.build_arch = "gfx936"
                with self.assertRaisesRegex(RuntimeError, "target mismatch"):
                    core.get_module(name)
        self.assertEqual(core.importlib.import_module.call_args_list, [call(n) for n in HK])
        core.mp_lock.assert_not_called()

    def test_native_arch_guards(self):
        csrc = CORE.parents[2] / "csrc"
        guard = (csrc / "include/hk_bridge_target.h").read_text()
        self.assertIn("defined(KITTENS_GFX936) == defined(KITTENS_GFX938)", guard)
        for n in ("936", "938"):
            self.assertIn(f"defined(KITTENS_GFX{n}) != defined(__gfx{n}__)", guard)
        for name in HK:
            src = (csrc / "pybind" / (name.removeprefix("module_") + "_pybind.cu")).read_text()
            self.assertIn(f"PYBIND11_MODULE({name}, m)", src)
            self.assertIn('m.attr("build_arch")', src)
            self.assertIn("#include <hk_bridge_target.h>", src)
            self.assertIn("#include <hk_bridge_tensor.h>", src)
            exports = {CE: {"cross_entropy_fwd", "cross_entropy_bwd"},
                       MLA: {"reduce_work_splits"},
                       MOE: {"topk", "permute", "grouped_gemm", "unpermute"}}
            self.assertEqual(set(re.findall(r'm\.def\("(\w+)"', src)), exports[name])
            if name == MLA:
                common, gated = src.split("PYBIND11_MODULE")[1].split("#ifdef KITTENS_GFX938")
                self.assertIn('"v32_csr", "v32_work"', common)
                self.assertNotIn("fp8", common)
                self.assertNotIn("v40", common)
                self.assertIn('"v32_fp8_csr", "v32_fp8_work"', gated)
                self.assertIn('"v40_csr", "v40_work"', gated)

    def test_disabled_does_not_probe_headers_device_or_extensions(self):
        core = self.core
        with (
            patch.object(core, "get_gfx", side_effect=AssertionError("queried target")),
            patch.object(core, "get_configured_gfx", side_effect=AssertionError("queried target")),
            patch("os.path.isfile", side_effect=AssertionError("looked for H")),
        ):
            launch = self.bridge().launch
            with patch.dict(sys.modules, {"torch": None}):
                disabled = [core.compile_ops(name)(lambda: None) for name in HK]
            for switch in (None, "0", "true"):
                if switch is not None:
                    os.environ.update({ENABLE: switch, ROOT: "/missing"})
                for name, op in zip(HK, disabled):
                    self.assertIsNone(op())
                    cfg = core.get_args_of_build(name)
                    self.assertTrue(cfg["skip_if"])
                    for key in ("srcs", "flags_extra_hip", "extra_include"):
                        self.assertEqual(cfg[key], [])
                    with self.assertRaisesRegex(RuntimeError, ENABLE):
                        launch(name, self.device)
                    with self.assertRaisesRegex(ModuleNotFoundError, ENABLE):
                        core.get_module(name)
                    with self.assertRaisesRegex(RuntimeError, ENABLE):
                        core.build_module(**self.build_args(name))
        self.cuda.device.assert_not_called()
        core.importlib.import_module.assert_not_called()
        core.mp_lock.assert_not_called()

    def test_arch_gate_precedes_header_lookup_and_jit(self):
        core = self.core
        os.environ["AITER_ENABLE_FP8"] = "1"
        for arch in ("gfx946", "gfx942", "gfx936;gfx938"):
            self.enable(arch)
            for name in HK:
                with patch("os.path.isfile", side_effect=AssertionError("looked for H")):
                    self.assertTrue(core.get_args_of_build(name)["skip_if"])
                    with self.assertRaisesRegex(ModuleNotFoundError, "requires a single"):
                        core.get_module(name)
                    with self.assertRaisesRegex(RuntimeError, "requires a single"):
                        core.build_module(**self.build_args(name))
        core.importlib.import_module.assert_not_called()
        core.mp_lock.assert_not_called()

    def test_missing_tree(self):
        self.enable("gfx938")
        del os.environ[ROOT]
        for name in HK:
            with self.assertRaisesRegex(ModuleNotFoundError, ROOT):
                self.core.get_module(name)
        self.core.importlib.import_module.assert_not_called()

    def test_cold_build_uses_only_requested_module(self):
        self.enable("gfx938")
        bridge = self.bridge()
        core = self.core
        core.build_module = Mock()
        for name in HK:
            ext = SimpleNamespace(build_arch="gfx938")
            core.importlib.import_module.side_effect = [ModuleNotFoundError(name=name), ext]
            with patch("os.path.isfile", return_value=True):
                bridge.launch(name, self.device)
                self.assertIs(bridge._modules[name, 0], ext)
        imports = core.importlib.import_module.call_args_list
        builds = core.build_module.call_args_list
        self.assertEqual(imports, [call(n) for n in HK for _ in range(2)])
        self.assertEqual([c.kwargs["md_name"] for c in builds], list(HK))
        self.assertTrue(all(c.kwargs["torch_exclude"] for c in builds))

    def test_invalid_requests_and_missing_dependencies_do_not_build(self):
        self.enable("gfx938")
        bridge = self.bridge()
        with self.assertRaisesRegex(ValueError, "unknown"):
            bridge.launch("unregistered", self.device)
        for device in (
            SimpleNamespace(type="cpu", index=0),
            SimpleNamespace(type="cuda", index=None),
        ):
            with self.assertRaisesRegex(ValueError, "indexed"):
                bridge.launch(MLA, device)
        self.cuda.device.assert_not_called()
        error = ModuleNotFoundError(name="other_dependency")
        self.core.importlib.import_module.side_effect = error
        with patch("os.path.isfile", return_value=True):
            with self.assertRaises(ModuleNotFoundError) as exc:
                bridge.launch(MLA, self.device)
        self.assertIs(exc.exception, error)
        self.core.importlib.import_module.assert_called_once_with(MLA)
        self.core.mp_lock.assert_not_called()

    def test_actual_arch_checked_even_on_warm_cache(self):
        self.enable("gfx938")
        bridge = self.bridge("gfx936")
        props = self.cuda.get_device_properties.return_value
        for name in HK:
            with self.assertRaisesRegex(RuntimeError, "gfx936"):
                bridge.launch(name, self.device)
        self.core.importlib.import_module.assert_not_called()
        for name in HK:
            props.gcnArchName = "gfx938:sramecc+"
            ext = SimpleNamespace(build_arch="gfx938")
            self.core.importlib.import_module.return_value = ext
            with patch("os.path.isfile", return_value=True):
                bridge.launch(name, self.device)
                self.assertIs(bridge._modules[name, 0], ext)
            with patch.dict(os.environ, {ENABLE: "0"}):
                with self.assertRaisesRegex(RuntimeError, ENABLE):
                    bridge.launch(name, self.device)
            with patch.dict(os.environ, {"GPU_ARCHS": "gfx936"}):
                with self.assertRaisesRegex(RuntimeError, "device"):
                    bridge.launch(name, self.device)
            ext.build_arch = "gfx936"
            with self.assertRaisesRegex(RuntimeError, "build_arch"):
                bridge.launch(name, self.device)
            props.gcnArchName = "gfx936"
            with self.assertRaisesRegex(RuntimeError, "gfx936"):
                bridge.launch(name, self.device)
        self.assertEqual(self.core.importlib.import_module.call_count, len(HK))
        self.core.mp_lock.assert_not_called()

    def test_capture_requires_per_device_warmup(self):
        self.enable("gfx938")
        bridge = self.bridge()
        capture = self.cuda.is_current_stream_capturing
        self.core.importlib.import_module.return_value.build_arch = "gfx938"
        other = SimpleNamespace(type="cuda", index=1)
        with patch("os.path.isfile", return_value=True):
            for name in HK:
                capture.return_value = True
                with self.assertRaisesRegex(RuntimeError, "warm up"):
                    bridge.launch(name, self.device)
                capture.return_value = False
                bridge.launch(name, self.device)
                capture.return_value = True
                bridge.launch(name, self.device)
                with self.assertRaisesRegex(RuntimeError, "warm up"):
                    bridge.launch(name, other)
        self.assertEqual(self.core.importlib.import_module.call_args_list, [call(n) for n in HK])


if __name__ == "__main__":
    unittest.main()
