// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include <aiter_tensor.h>
#include <pybind11/pybind11.h>
#include <string>
#include "kernels/hcu/bridge/tensor.cuh"

namespace aiter_hk {
namespace py = pybind11;
using hk_bridge::dtype;
using hk_bridge::tensor;

static_assert(hk_bridge::tensor_like<aiter_tensor_t>);

// Borrow the live kwargs under the GIL. No shared pybind tensor class or cached pointers.
struct Args {
    enum Kind { MoE, CE, MLA };
    const py::kwargs& p;
    Kind kind = MoE;
    py::module_ torch = py::module_::import("torch");
    size_t used = 0;

    py::object get(const char* key) {
        if(!p.contains(key))
            throw py::type_error(std::string("missing argument: ") + key);
        ++used;
        return p[key];
    }

    void finish() const {
        if(used != p.size()) throw py::type_error("unexpected bridge arguments");
    }

    hk_bridge::context context() {
        return {.stream = reinterpret_cast<hipStream_t>(get("stream_ptr").cast<uintptr_t>()),
                .trusted_device_pointers = false};
    }

    tensor view(const char* key, const char* encoding) {
        return view(key, get(encoding));
    }

    tensor view(const char* key, py::handle encoding = py::none(), bool packed = false) {
        auto x = get(key);
        if(x.is_none()) {
            if(kind == CE || packed) throw py::type_error("missing required tensor");
            return {};
        }
        if(!py::isinstance(x, torch.attr("Tensor")) || !x.attr("is_cuda").cast<bool>() ||
           !x.attr("layout").is(torch.attr("strided")) || x.attr("is_neg")().cast<bool>())
            throw py::type_error("expected strided HCU tensor");
        // Only CE matrices admit padding. H train/loss.cuh validates the pitch.
        if((kind != CE || x.attr("dim")().cast<int>() == 1) &&
           !x.attr("is_contiguous")().cast<bool>())
            throw py::type_error("expected contiguous device tensor");
        aiter_tensor_t a{};
        auto dt = x.attr("dtype");
        dtype tag;
        // H bridge/tensor.cuh:16,42-44. AITER_DTYPE_fp8 alone is ambiguous.
        if(!encoding.is_none()) {
#ifdef KITTENS_GFX938
            auto fmt = py::cast<std::string>(encoding);
            if(fmt == "ocp_e4m3fn" && dt.is(torch.attr("float8_e4m3fn"))) tag = dtype::e4m3fn;
            else if(fmt == "ocp_e5m2" && dt.is(torch.attr("float8_e5m2"))) tag = dtype::e5m2;
            else throw py::type_error("invalid OCP encoding");
            a.dtype_ = AITER_DTYPE_fp8;
#else
            throw py::type_error("native FP8 requires gfx938");
#endif
        }
        else if(dt.is(torch.attr("float16")))  { a.dtype_=AITER_DTYPE_fp16; tag=dtype::f16; }
        else if(dt.is(torch.attr("bfloat16"))) { a.dtype_=AITER_DTYPE_bf16; tag=dtype::bf16; }
        else if(dt.is(torch.attr("float32")))  { a.dtype_=AITER_DTYPE_fp32; tag=dtype::f32; }
        else if(dt.is(torch.attr("int32")))    { a.dtype_=AITER_DTYPE_i32; tag=dtype::i32; }
        else if(kind != MLA && dt.is(torch.attr("int64")))    { a.dtype_=AITER_DTYPE_i64; tag=dtype::i64; }
        else if(kind == MoE && dt.is(torch.attr("int8")))     { a.dtype_=AITER_DTYPE_i8; tag=dtype::i8; }
        else throw py::type_error("invalid dtype or missing encoding");

        py::tuple dims = x.attr("shape"), strides = x.attr("stride")();
        if(dims.size() < 1 || dims.size() > (kind == CE ? 2 : 4) || dims.size() != strides.size())
            throw py::value_error("invalid rank");
        a.ndim = int(dims.size());
        for(int i=0; i<a.ndim; ++i) {
            a.shape[i] = dims[i].cast<int64_t>();
            a.strides[i] = strides[i].cast<int64_t>();
        }
        a.numel_ = x.attr("numel")().cast<size_t>();
        if(packed && (a.shape[a.ndim - 1] != 512 || !x.attr("_base").is_none() ||
                      x.attr("storage_offset")().cast<int64_t>() != 0 ||
                      x.attr("untyped_storage")().attr("nbytes")().cast<size_t>() != a.numel_))
            throw py::value_error("v4.0 requires dedicated packed NoPE storage");
        a.device_id = x.attr("get_device")().cast<int>();
        a.ptr = reinterpret_cast<void*>(x.attr("data_ptr")().cast<uintptr_t>());
        return tensor(a, [tag](AiterDtype){ return tag; });
    }
};

inline void narrow(dtype t, auto f) {
    if(t == dtype::bf16) f.template operator()<kittens::bf16>();
    else if(t == dtype::f16) f.template operator()<kittens::half>();
    else throw py::type_error("expected BF16 or FP16");
}
#ifdef KITTENS_GFX938
template<class F>
void native_type(dtype d, F run)
{
    if(d == dtype::e4m3fn) run.template operator()<kittens::fp8e4m3>();
    else if(d == dtype::e5m2) run.template operator()<kittens::fp8e5m2>();
    else throw py::type_error("expected OCP FP8");
}
#endif
} // namespace aiter_hk
