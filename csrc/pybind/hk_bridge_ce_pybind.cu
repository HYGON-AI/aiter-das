// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include <hk_bridge_target.h>
#include <hk_bridge_tensor.h>
#include "kernels/hcu/bridge/train.cuh"

namespace {
using namespace aiter_hk;

template<bool Backward>
void cross_entropy(py::kwargs p)
{
    Args v{p, Args::CE};
    auto ctx = v.context();
    auto x = v.view("logits"), ids = v.view("labels"), lse = v.view("lse");
    hk_train::options opt{v.get("ignore_index").cast<int64_t>(),
                          v.get("label_smoothing").cast<float>(), v.get("z_loss").cast<float>()};
    narrow(x.type(), [&]<class T>() {
        auto run = [&]<class I>() {
            if constexpr(Backward) {
                auto grad = v.view("grad_loss"), dx = v.view("dx");
                // H train/loss.cuh:166-173 permits a matching pitch. Require opt-in too.
                auto src = p["logits"], dst = p["dx"];
                bool inplace = v.get("allow_inplace").cast<bool>();
                if(src.attr("data_ptr")().equal(dst.attr("data_ptr")()) &&
                   (!inplace || !src.attr("stride")().equal(dst.attr("stride")())))
                    throw py::value_error("invalid in-place gradient");
                v.finish();
                hk_bridge::cross_entropy_backward<T,I>(ctx, grad, x, ids, lse, dx, opt);
            } else {
                auto loss = v.view("loss");
                v.finish();
                hk_bridge::cross_entropy<T,I>(ctx, x, ids, loss, lse, opt);
            }
        };
        if(ids.type() == dtype::i32) run.template operator()<int>();
        else if(ids.type() == dtype::i64) run.template operator()<int64_t>();
        else throw py::type_error("expected INT32 or INT64 labels");
    });
}
} // namespace

PYBIND11_MODULE(module_hk_bridge_ce, m)
{
    m.attr("build_arch") = aiter_hk::build_arch;
    m.def("cross_entropy_fwd", &cross_entropy<false>);
    m.def("cross_entropy_bwd", &cross_entropy<true>);
}
