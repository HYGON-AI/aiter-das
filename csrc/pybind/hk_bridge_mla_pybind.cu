// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include <hk_bridge_target.h>
#include <hk_bridge_tensor.h>
#include <cmath>
#include "kernels/hcu/bridge/mla.cuh"

namespace {
using namespace aiter_hk;

inline hk_mla::lse_layout order(Args& p)
{
    // H bridge/mla.cuh:21,105 and mla/common.cuh:105 have different defaults.
    const auto s = p.get("lse_layout").cast<std::string>();
    if(s == "token_major") return hk_mla::lse_layout::token_major;
    if(s == "head_major") return hk_mla::lse_layout::head_major;
    throw py::value_error("unknown MLA LSE layout");
}

// H bridge/mla.cuh:32-53,61-100 selects work by work_indptr presence.
// Bind distinct functions and reject a missing work pointer before dispatch.
template<class Launch>
void bind_attention(py::module_& m, const char* csr, const char* work,
                    float expected_scale, Launch launch)
{
    auto run = [expected_scale, launch](const py::kwargs& kw, bool work) {
        Args p{kw, Args::MLA};
        hk_bridge::attention a{};
        a.ctx = p.context();
        a.order = order(p);
        a.scale = p.get("softmax_scale").cast<float>();
        if(*a.scale != expected_scale) throw py::value_error("wrong MLA scale");
        a.causal = p.get("causal").cast<bool>();
        a.indices = p.view("indices");
        a.last = p.view("last");
        a.lse = p.view("lse");
        if(work)
        {
            a.work_indptr = p.view("work_indptr");
            a.work_info = p.view("work_info");
            if(!a.work_indptr || !a.work_info) throw py::value_error("missing work schedule");
            a.split_output = p.view("split_output");
            a.split_lse = p.view("split_lse");
            a.window_left = a.window_right = -1;
            a.num_kv_splits = 0;
        }
        else
        {
            a.qo_indptr = p.view("qo_indptr");
            a.kv_indptr = p.view("kv_indptr");
            a.max_q = p.get("max_q").cast<int>();
            a.max_k = p.get("max_k").cast<int>();
            a.window_left = p.get("window_left").cast<int>();
            a.window_right = p.get("window_right").cast<int>();
            a.num_kv_splits = p.get("num_kv_splits").cast<int>();
            a.workspace = p.view("workspace");
            if(!a.workspace) throw py::value_error("missing preallocated CSR workspace");
        }
        launch(p, a);
    };
    m.def(csr, [run](py::kwargs kw) { run(kw, false); });
    m.def(work, [run](py::kwargs kw) { run(kw, true); });
}

void v32(Args& p, hk_bridge::attention& a)
{
    a.q = p.view("q");
    a.kv = p.view("kv");
    a.out = p.view("out");
    p.finish();
    narrow(a.q.type(), [&]<class T>() { a.v32<T>(); });
}

#ifdef KITTENS_GFX938
void v32_fp8(Args& p, hk_bridge::attention& a)
{
    a.q = p.view("q", p.get("q_encoding"));
    a.kv = p.view("kv", p.get("kv_encoding"));
    a.out = p.view("out", p.get("out_encoding"));
    a.q_scale = p.view("q_scale");
    a.kv_scale = p.view("kv_scale");
    a.v_scale = p.view("v_scale");
    a.out_scale = p.view("out_scale");
    p.finish();

    auto query = [&]<class Q>() {
        native_type(a.kv.type(), [&]<class K>() {
            auto output = [&]<class O>() { a.v32_fp8<Q, K, O>(); };
            if(a.out.type() == dtype::e4m3fn) output.template operator()<kittens::fp8e4m3>();
            else narrow(a.out.type(), output);
        });
    };
    if(a.q.type() == dtype::bf16 || a.q.type() == dtype::f16) narrow(a.q.type(), query);
    else native_type(a.q.type(), query);
}

// Packed NoPE only. A 584 B dsv4_gather_upconvert record cannot be reinterpreted.
void v40(Args& p, hk_bridge::attention& a)
{
    if(p.get("nope_format").cast<std::string>() != "ocp_e4m3fn_e8m0x14")
        throw py::value_error("invalid packed NoPE format");
    const py::str encoding("ocp_e4m3fn");
    a.q = p.view("q", encoding, true);
    a.kv = p.view("kv", encoding, true);
    a.query_rope = p.view("query_rope");
    a.kv_rope = p.view("kv_rope");
    a.out = p.view("out");
    a.sink = p.view("sink");
    p.finish();
    a.v40();
}
#endif

void reduce_work_splits(py::kwargs kw)
{
    Args p{kw, Args::MLA};
    auto ctx = p.context();
    auto layout = order(p);
    auto out = p.view("out", p.get("out_encoding"));
    auto partial = p.view("split_output");
    auto logs = p.view("split_lse");
    auto ptr = p.view("reduce_indptr");
    auto final_map = p.view("final_map");
    auto partial_map = p.view("partial_map");
    auto lse = p.view("lse");
    auto scale = p.view("out_scale");
    p.finish();
    // H bridge/mla.cuh:103-119. Never inherit the reduction LSE default.
    auto run = [&]<class T>() {
        hk_bridge::reduce_work_splits<T>(ctx, partial, logs, out, ptr, final_map,
                                          partial_map, lse, layout, scale);
    };
#ifdef KITTENS_GFX938
    if(out.type() == dtype::e4m3fn) return run.template operator()<kittens::fp8e4m3>();
#endif
    narrow(out.type(), run);
}
} // namespace

PYBIND11_MODULE(module_hk_bridge_mla, m)
{
    m.attr("build_arch") = aiter_hk::build_arch;
    bind_attention(m, "v32_csr", "v32_work", 1.f / 24.f, v32);
    m.def("reduce_work_splits", &reduce_work_splits);
#ifdef KITTENS_GFX938
    bind_attention(m, "v32_fp8_csr", "v32_fp8_work", 1.f / 24.f, v32_fp8);
    bind_attention(m, "v40_csr", "v40_work", static_cast<float>(1.0 / std::sqrt(512.0)), v40);
#endif
}
