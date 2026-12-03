#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""W4A8 moe_c numerical diagnostics; run only on an authorized GPU server.

Every case runs in its own process. Deliberately invalid legacy ABI inputs
are diagnostic cases, never a production execution path.
"""
import argparse
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


def entry_contract_checks():
    import importlib
    from unittest.mock import patch
    import torch

    moec = importlib.import_module("aiter.fused_moe_c")
    w1 = torch.zeros((2, 128, 128), device="cuda", dtype=torch.int8)
    w2 = torch.zeros((2, 256, 32), device="cuda", dtype=torch.int8)
    s1 = torch.ones((2, 128, 1), device="cuda", dtype=torch.float32)
    s2 = torch.ones((2, 256, 1), device="cuda", dtype=torch.float32)
    base = dict(hidden_states=torch.zeros((1, 256), device="cuda", dtype=torch.bfloat16),
                w1=w1, w2=w2, w1_scale=s1, w2_scale=s2,
                topk_weights=torch.ones((1, 2), device="cuda"),
                topk_ids=torch.zeros((1, 2), device="cuda", dtype=torch.int32),
                MODE1=11001104, MODE2=21201101, BM=16, use_int8_w4a8=True)
    invalid = [("situ_non_gated", ValueError, dict(activation="situ", is_gated=False))]
    for name, weight in (("w1", w1), ("w2", w2)):
        invalid += [(name + "_uint8", TypeError, {name: weight.view(torch.uint8)}),
                    (name + "_noncontiguous", TypeError, {name: weight.transpose(1, 2)})]
    for name, scale in (("w1_scale", s1), ("w2_scale", s2)):
        invalid += [(name + "_missing", TypeError, {name: None}),
                    (name + "_bf16", TypeError, {name: scale.bfloat16()})]
    passed = []
    with patch.object(moec, "invoke_fused_moe_kernel_marlin",
                      side_effect=AssertionError("invalid input reached GEMM")) as launch:
        for name, error_type, overrides in invalid:
            try:
                moec.fused_experts_impl_marlin(**dict(base, **overrides))
            except error_type:
                passed.append(name)
            else:
                raise AssertionError(f"{name} was accepted")
        assert not launch.called
    return passed


def worker(case):
    import importlib
    import torch
    import torch.nn.functional as F
    from dataclasses import replace
    from aiter import QuantType
    from aiter.fused_moe import fused_moe
    from aiter.fused_moe_layout import fused_moe_prepare_weights
    from aiter.fused_moe_router import FusedMoeProblem
    import aiter.fused_moe_router as router
    import aiter.ops.shuffle as shuffle
    moec = importlib.import_module("aiter.fused_moe_c")
    hip_probe = os.getenv("AITER_W4A8_TEST_HIP_QUANT_PROBE")
    hip_calls = []
    if hip_probe and case.get("quant_backend") == "auto":
        import importlib.util
        spec = importlib.util.spec_from_file_location("module_w4a8_quant_probe", hip_probe)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        def diagnostic_hip_quant(*args, **kwargs):
            hip_calls.append(list(args[1].shape))
            return module.dynamic_per_token_scaled_quant(*args, **kwargs)
        moec.dynamic_per_token_scaled_quant = diagnostic_hip_quant

    mode = case["mode"]
    dt = torch.bfloat16 if case.get("dtype", "bf16") == "bf16" else torch.float16
    m, e, n, k = (case.get(key, value) for key, value in
                   (("M", 64), ("E", 128), ("N", 640), ("K", 4096)))
    topk = min(8, e)
    gated = case.get("gated", True)
    n1 = 2*n if gated else n
    problem = FusedMoeProblem(arch=router_arch(), M=m, topk=topk, E=e,
        model_dim=k, inter_dim=n, dtype=case.get("dtype", "bf16"),
        q_dtype_a="int8", q_dtype_w="int4", quant_kind="w4a8",
        quant_type="per_token", local_E=e, g1u1=gated)
    if mode == "baseline_route":
        result = {"moe_c_match": router.BACKEND_REGISTRY["moe_c"].match(problem),
                  "raw_route": router.plan(problem).chained_backend}
        assert result == {"moe_c_match": False, "raw_route": "triton"}, result
        return dict(result, passed=True)
    if mode == "gates":
        rejected = {}
        for name, changed in (("ep", replace(problem, is_ep=True)),
                              ("zero_point", replace(problem, has_zp=True))):
            try:
                router.plan(changed)
            except NotImplementedError as exc:
                rejected[name] = str(exc)
        assert set(rejected) == {"ep", "zero_point"}, rejected
        assert not router.BACKEND_REGISTRY["moe_c"].match(replace(problem, block_shape=(0,64)))
        try:
            fused_moe_prepare_weights(
                torch.empty((2,256,128),device="cuda",dtype=torch.uint8),
                torch.empty((2,256,64),device="cuda",dtype=torch.uint8),
                quant_type=QuantType.per_Token,quant_dtype_a=torch.int8,
                w1_scale=torch.ones((2,256,4),device="cuda",dtype=dt),
                w2_scale=torch.ones((2,256,2),device="cuda",dtype=dt),
                dtype=dt,topk=2)
        except NotImplementedError as exc:
            rejected["groupwise"]=str(exc)
        assert "groupwise" in rejected, rejected
        assert not router.BACKEND_REGISTRY["moe_c"].match(
            replace(problem, activation="situ", g1u1=False))
        return {"passed": True, "rejected": rejected,
                "entry_contract_checks": entry_contract_checks()}

    torch.manual_seed(case.get("seed", 20261201))
    x = torch.randn((m,k), device="cuda", dtype=dt) / 10
    ids = torch.stack([torch.randperm(e,device="cuda")[:topk] for _ in range(m)]).to(torch.int32)
    tw = torch.softmax(torch.randn((m,topk), device="cuda", dtype=torch.float32), dim=-1)
    scdt = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[
        case.get("scale_dtype", "fp32")]

    def weights(rows, reduction):
        original = torch.randn((e,rows,reduction), device="cuda", dtype=dt) / 10
        scale = original.float().abs().amax(-1,keepdim=True).clamp_min(1e-5) / 7
        codes = torch.round(original.float()/scale).clamp(-8,7).to(torch.int8)
        nibble = codes.to(torch.uint8) & 15
        packed = ((nibble[...,0::2] << 4) | nibble[...,1::2]).contiguous()
        return codes, packed, scale.to(scdt).contiguous()

    q1, w1, s1 = weights(n1,k)
    q2, w2, s2 = weights(k,n)

    def metrics(actual, reference):
        a, b = actual.float().reshape(-1), reference.float().reshape(-1)
        finite = bool(torch.isfinite(a).all())
        close = torch.isclose(a,b,rtol=0.01,atol=0.1)
        error_ratio = float((~close).float().mean())
        cosine = float(F.cosine_similarity(a,b,dim=0)) if finite else None
        diff = (a-b).abs()
        return dict(finite=finite, error_ratio=error_ratio, cosine=cosine,
            max_abs=float(diff.max()) if finite else None,
            relative_l2=float((a-b).norm()/b.norm().clamp_min(1e-20)) if finite else None,
            passed=finite and cosine is not None and cosine>=0.99 and error_ratio<=0.03)

    def quant(value):
        f = value.float()
        maximum = f.abs().amax(-1,keepdim=True).clamp_min(1e-10)
        return torch.round(f*(127.0/maximum)).clamp(-127,127), maximum/127

    def golden():
        # Independent torch arithmetic: no moe_c, AITER or Triton helpers.
        first = torch.empty((m*topk,n1),device="cuda",dtype=dt)
        qx, sx = quant(x)
        a1 = qx*sx
        flat = ids.reshape(-1)
        routes = [torch.where(flat==expert)[0] for expert in range(e)]
        for expert, route in enumerate(routes):
            if route.numel():
                value = a1[route//topk] @ (q1[expert].float()*s1[expert].float()).t()
                first[route] = value.to(dt)
        act = ((F.silu(first[:,:n].float())*first[:,n:].float()) if gated else F.silu(first.float())).to(dt)
        qa, sa = quant(act)
        a2 = qa*sa
        second = torch.empty((m*topk,k),device="cuda",dtype=dt)
        for expert, route in enumerate(routes):
            if route.numel():
                value = a2[route] @ (q2[expert].float()*s2[expert].float()).t()
                second[route] = (value*tw.reshape(-1,1)[route]).to(dt)
        return second.reshape(m,topk,k).sum(1).to(dt), [first,second]

    reference, ref_stages = golden()
    stage_results = []
    abi = []
    original_invoke = moec.invoke_fused_moe_kernel_marlin
    signature = inspect.signature(original_invoke)

    def traced(*args, **kwargs):
        bound = signature.bind_partial(*args, **kwargs).arguments
        stage = int(bound["is_bottom"])
        abi.append(dict(stage=stage+1,weight_dtype=str(bound["B"].dtype),
            scale_dtype=str(bound["B_scale"].dtype),MODE=bound["config"]["MODE"],
            block_m=bound["config"]["BLOCK_SIZE_M"]))
        print("ABI_JSON="+json.dumps(abi[-1]),flush=True)
        out = original_invoke(*args, **kwargs)
        torch.cuda.synchronize()
        comparison = metrics(bound["C"],ref_stages[stage])
        stage_results.append(dict(stage=stage+1,**comparison))
        print("STAGE_JSON="+json.dumps(stage_results[-1]),flush=True)
        if mode=="legacy_scale" and stage==0 and not comparison["passed"]:
            raise RuntimeError("W4A8_LEGACY_SCALE_NUMERIC_FAILURE_GEMM1")
        return out
    moec.invoke_fused_moe_kernel_marlin = traced

    details = {}
    if mode in ("host", "legacy_byte", "legacy_scale", "reject_byte", "reject_scale"):
        fn = shuffle.wint4a8_gfx946_repack_shuffle if router_arch()=="gfx946" else shuffle.w4a8_moe_repack_shuffle
        p1, p2 = fn(w1.clone()), fn(w2.clone())
        if mode not in ("legacy_byte", "reject_byte"):
            p1, p2 = p1.view(torch.int8), p2.view(torch.int8)
        if case.get("cast_scale"):
            s1,s2=s1.float(),s2.float()
        divisor=case.get("scale_divisor",1.0)
        if divisor!=1.0:
            s1,s2=s1/divisor,s2/divisor
        try:
            out = moec.moe_c_fused_experts(x,p1,p2,tw,ids,activation="silu",
                use_int8_w4a8=True,w1_scale=s1,w2_scale=s2,
                global_num_experts=e,block_shape=None,is_gated=gated)
        except TypeError as exc:
            expected="INT8 byte view" if mode=="reject_byte" else "fp32 weight scales"
            if mode.startswith("reject_") and expected in str(exc):
                assert not stage_results
                return dict(passed=True,rejected=str(exc),stages=stage_results,abi=abi)
            raise
        if mode.startswith("reject_"):
            raise AssertionError("Invalid W4A8 ABI was accepted")
        landing = "moe_c-direct"
    else:
        before1, before2 = w1.clone(), w2.clone()
        kw = dict(quant_type=QuantType.per_Token,w1_scale=s1,w2_scale=s2,
            dtype=dt,topk=topk,activation="silu",quant_dtype_a=torch.int8,
            backend=case.get("backend","moe_c"))
        p1,p2,prepared = fused_moe_prepare_weights(w1,w2,**kw)
        again = fused_moe_prepare_weights(w1,w2,**kw)
        details.update(layout=prepared.layout, family=prepared.decision.family,
            scale1_dtype=str(prepared.w1_scale.dtype),
            scale2_dtype=str(prepared.w2_scale.dtype),
            raw_unchanged=bool(torch.equal(w1,before1) and torch.equal(w2,before2)),
            cache_hit=prepared is again[2])
        assert details["raw_unchanged"] and details["cache_hit"], details
        expected = "triton" if case.get("backend")=="triton" else "moe_c"
        if case.get("expect_backend"):
            expected=case["expect_backend"]
        assert prepared.decision.family==expected, details
        if expected=="moe_c":
            assert prepared.layout=="marlin", details
            assert prepared.w1_scale.dtype==torch.float32, details
            assert prepared.w2_scale.dtype==torch.float32, details
            details["scale_compensation"]=bool(
                torch.equal(prepared.w1_scale,s1.float()/16.0)
                and torch.equal(prepared.w2_scale,s2.float()/16.0))
            assert details["scale_compensation"], details
        seen=[]
        entry=router.BACKEND_REGISTRY[expected]
        def execute(ctx):
            seen.append(entry.name)
            return entry.execute(ctx)
        router.BACKEND_REGISTRY[expected]=router.BackendEntry(entry.name,entry.match,entry.lookup,execute)
        out=fused_moe(x,p1,p2,tw,ids,quant_type=QuantType.per_Token,
            quant_dtype_a=torch.int8,dtype=dt,activation="silu",prepared=prepared)
        landing=seen[-1] if seen else None
        assert landing==expected, (landing,expected)
    torch.cuda.synchronize()
    comparison=metrics(out,reference)
    if hip_probe and case.get("quant_backend") == "auto":
        assert len(hip_calls) == 2, hip_calls
        details.update(quantization_binding="isolated_current_production_object",
                       hip_quant_calls=hip_calls)
    return dict(comparison, landing=landing, stages=stage_results, abi=abi, quant_backend=os.getenv("AITER_PTQ_I8_BACKEND","auto"), **details)


def router_arch():
    from aiter.jit.utils.chip_info import get_gfx
    return get_gfx().split(";")[0].split(":")[0]


def cases_for(suite):
    base=dict(E=128,N=640,K=4096,dtype="bf16",M=64,scale_dtype="fp32")
    if suite=="baseline":
        return [dict(base,mode="baseline_route"),
                dict(base,mode="legacy_byte"),
                dict(base,mode="legacy_scale",scale_dtype="bf16",M=1),
                dict(base,mode="legacy_scale",scale_dtype="bf16",M=64),
                dict(base,mode="host",M=1),
                dict(base,mode="host",M=64)]
    if suite=="host_contract":
        return [dict(base,mode="host",M=1,scale_divisor=16.0),
                dict(base,mode="host",M=64,scale_divisor=16.0),
                dict(base,mode="host",M=64,scale_dtype="bf16",cast_scale=True,scale_divisor=16.0),
                dict(base,mode="host",M=64,dtype="fp16",E=256,N=256,K=7168,scale_divisor=16.0)]
    if suite=="smoke":
        return [dict(base,mode="fused",M=1),dict(base,mode="fused",M=64),
                dict(base,mode="fused",scale_dtype="bf16",M=64),dict(base,mode="gates")]
    cases=[]
    # (128,640,4096) and (256,512,4096) only have bf16 moe_c configs;
    # fp16 uses shapes with fp16 configs and checks Triton fallback on (128,640,4096).
    for e,n,k,dtype in ((128,640,4096,"bf16"),(256,512,4096,"bf16"),
                         (256,256,7168,"fp16"),(192,384,4096,"fp16")):
        for m in (1,64,1024):
            cases.append(dict(mode="fused",E=e,N=n,K=k,dtype=dtype,M=m,scale_dtype="fp32"))
    cases += [dict(base,mode="fused",scale_dtype=dtype) for dtype in ("bf16","fp16")]
    cases += [dict(base,mode="fused",backend="triton"),
              dict(mode="fused",E=8,N=128,K=256,dtype="fp16",M=64,
                   scale_dtype="fp32",backend="auto",expect_backend="triton"),
              dict(base,mode="gates"),
              dict(base,mode="fused",gated=False),
              dict(base,mode="fused",E=256,N=512,gated=False),
              dict(base,mode="fused",quant_backend="auto"),
              dict(base,mode="fused",dtype="fp16",E=256,N=256,K=7168,quant_backend="auto"),
              dict(base,mode="reject_byte"),
              dict(base,mode="reject_scale",scale_dtype="bf16"),
              dict(base,mode="fused",dtype="fp16",backend="auto",expect_backend="triton")]
    for case in cases:
        case["tags"] = (["nongated"] if case.get("gated") is False else
                        ["post_fix"] if case.get("quant_backend") == "auto"
                        or case["mode"].startswith("reject_")
                        or (case.get("backend") == "auto" and case.get("E") == 128
                            and case.get("dtype") == "fp16") else [])
    if suite in ("nongated", "post_fix"):
        return [case for case in cases if suite in case["tags"]]
    return cases


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case",help="JSON object for one isolated GPU case")
    parser.add_argument("--suite",choices=("baseline","host_contract","smoke","full","post_fix","nongated"),default="smoke")
    parser.add_argument("--output-dir",type=Path,default=Path("w4a8_moec_results"))
    args=parser.parse_args()
    if args.case:
        case=json.loads(args.case)
        started=time.monotonic()
        try:
            result=worker(case)
        except Exception as exc:
            traceback.print_exc()
            result=dict(passed=False,error_type=type(exc).__name__,error=str(exc))
        result.update(case=case,elapsed_s=time.monotonic()-started)
        print("RESULT_JSON="+json.dumps(result),flush=True)
        return 0 if result["passed"] else 1
    args.output_dir.mkdir(parents=True,exist_ok=True)
    results=[]
    for index,case in enumerate(cases_for(args.suite),1):
        name=f"{index:02d}_{case['mode']}_{case.get('dtype')}_E{case.get('E')}_N{case.get('N')}_M{case.get('M')}_{case.get('scale_dtype')}"
        path=args.output_dir/(name+".log")
        started=time.monotonic()
        output_text=""
        child_env=os.environ.copy()
        if case.get("quant_backend"):
            child_env["AITER_PTQ_I8_BACKEND"]=case["quant_backend"]
        try:
            with path.open("w") as output:
                completed=subprocess.run([sys.executable,"-u",str(Path(__file__).resolve()),
                    "--case",json.dumps(case)],stdout=output,stderr=subprocess.STDOUT,timeout=900,env=child_env)
            output_text=path.read_text(errors="replace")
            rows=[line[len("RESULT_JSON="):] for line in output_text.splitlines() if line.startswith("RESULT_JSON=")]
            result=json.loads(rows[-1]) if rows else dict(passed=False,error="child terminated before result",case=case)
            result["returncode"]=completed.returncode
        except subprocess.TimeoutExpired:
            result=dict(passed=False,error="900 second timeout",case=case,returncode=None)
        result.update(log=str(path),wall_s=time.monotonic()-started)
        if case["mode"]=="legacy_byte":
            result["expected_failure"]=True
            error=result.get("error","")
            result["verified"]="expected scalar type Char but found Byte" in error
        elif case["mode"]=="legacy_scale":
            result["expected_failure"]=True
            stages=[json.loads(line[len("STAGE_JSON="):]) for line in output_text.splitlines()
                    if line.startswith("STAGE_JSON=")]
            result["verified"]=not result["passed"] and any(not s["passed"] for s in stages)
        else:
            result["verified"]=bool(result["passed"])
        results.append(result)
        (args.output_dir/"results.json").write_text(json.dumps(results,indent=2))
        summary={k:result.get(k) for k in
            ("case","passed","verified","error","cosine","error_ratio","returncode","wall_s")}
        if summary["error"]:
            summary["error"]=summary["error"].splitlines()[0]
        print("CASE_SUMMARY="+json.dumps(summary),flush=True)
    passed=sum(r["verified"] for r in results)
    print(f"SUITE_SUMMARY {passed}/{len(results)} verified",flush=True)
    return 0 if passed==len(results) else 1


if __name__=="__main__":
    raise SystemExit(main())
