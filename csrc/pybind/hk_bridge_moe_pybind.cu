// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include <hk_bridge_target.h>
#include <hk_bridge_tensor.h>
#include "kernels/hcu/bridge/moe.cuh"

namespace {
using namespace aiter_hk;

void payload(dtype t, auto f) {
#ifdef KITTENS_GFX938
    if(t == dtype::e4m3fn || t == dtype::e5m2) return native_type(t, f);
#endif
    if(t == dtype::i8) f.template operator()<kittens::int8>();
    else narrow(t, f);
}

void permute(py::kwargs p) {
    Args v{p};
    auto enc = v.get("encoding");
    auto x = v.view("hidden", enc), ids = v.view("topk_ids"), y = v.view("permuted", enc);
    auto offsets = v.view("expert_offsets"), map = v.view("row_map");
    auto ctx = v.context();
    v.finish();
    payload(x.type(), [&]<class T>() {
        hk_bridge::permute<T>(ctx, x, ids, y, offsets, map);
    });
}

void gemm(py::kwargs p) {
    Args v{p};
    using S = hk_moe::scaling;
    auto mode = v.get("scale_mode").cast<std::string>();
    S sc;
    if(mode == "none") sc = S::none;
    else if(mode == "T") sc = S::tensor;
    else if(mode == "R") sc = S::row;
    else if(mode == "B128") sc = S::block128;
    else if(mode == "G128") sc = S::group128;
    else throw py::value_error("invalid scale_mode");
    auto x = v.view("a", "a_encoding"), w = v.view("w", "w_encoding"), y = v.view("out");
    auto offsets = v.view("expert_offsets"), sx = v.view("scale_a"), sw = v.view("scale_b");
    auto swiglu = v.get("swiglu").cast<bool>(), column = v.get("column_a").cast<bool>();
    auto ctx = v.context();
    v.finish();
    payload(x.type(), [&]<class T>() {
        auto run = [&]<class D>() {
            hk_bridge::grouped_gemm<T,D>(ctx, x, w, offsets, y, swiglu, sc, sx, sw, column);
        };
        if constexpr(sizeof(T) == 1) narrow(y.type(), run);
        else run.template operator()<T>();
    });
}
} // namespace

PYBIND11_MODULE(module_hk_bridge_moe, m)
{
    m.attr("build_arch") = aiter_hk::build_arch;
    using namespace aiter_hk;
    m.def("topk", [](py::kwargs p) {
        Args v{p};
        auto x = v.view("logits");
        auto mode = v.get("mode").cast<std::string>();
        if(mode != "sigmoid" && mode != "softmax") throw py::value_error("invalid mode");
        auto ids = v.view("topk_ids"), weights = v.view("topk_weights"), bias = v.view("bias");
        bool norm = v.get("renormalize").cast<bool>();
        float scale = v.get("routed_scaling_factor").cast<float>();
        auto ctx = v.context();
        v.finish();
        auto run = [&]<class T>() {
            hk_bridge::topk<T>(ctx, x, ids, weights,
                mode == "sigmoid" ? hk_moe::routing::sigmoid : hk_moe::routing::softmax,
                norm, scale, bias);
        };
        if(x.type() == dtype::f32) run.template operator()<float>();
        else narrow(x.type(), run);
    });
    m.def("permute", &permute);
    m.def("grouped_gemm", &gemm);
    m.def("unpermute", [](py::kwargs p) {
        Args v{p};
        auto x = v.view("expert_out"), map = v.view("row_map");
        auto weights = v.view("topk_weights"), y = v.view("out");
        auto ctx = v.context();
        v.finish();
        narrow(x.type(), [&]<class T>() {
            hk_bridge::unpermute<T>(ctx, x, map, weights, y);
        });
    });
}
