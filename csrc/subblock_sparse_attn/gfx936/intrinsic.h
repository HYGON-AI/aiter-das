// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include <hip/hip_runtime.h>
#include "../common/numeric_types.h"

namespace aiter::subblock_sparse::gfx936 {

extern __device__ __attribute__((const)) float __llvm_exp2_f32(float) __asm("llvm.exp2.f32");
extern __device__ __attribute__((const)) int64_t __builtin_hcu_mov_b64(int64_t) __asm("llvm.hcu.mov64");

template<typename DataType, int shfl_count = 2>
__forceinline__ __device__ void inline_buffer_load_dwordx4_lds(
    DataType* const shared_addr, const vec4_uint global_addr,
    const int& lds_offset, const int& gvOffset_s, const int& gvOffset_v) {
    int lds_addr = reinterpret_cast<size_t>(shared_addr) + (lds_offset << shfl_count);
    int offset_s = gvOffset_s << shfl_count;
    int offset_v = gvOffset_v << shfl_count;

    asm volatile(
        "s_mov_b32 m0, %1\n\t"
        "buffer_load_dwordx4 %0, %2, %3, offen offset:0 lds\n"
        :
        : "v"(offset_v), "s"(lds_addr), "s"(global_addr), "s"(offset_s)
        : "memory");
}

template<typename VEC>
__forceinline__ __device__ void inline_vgpr4_init_zero(VEC& dst) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx946__)
    asm ("v_mov_b64 %0, 0x0\n\t"
         "v_mov_b64 %1, 0x0\n\t"
        : "=v"(dst.u64[0]), "=v"(dst.u64[1])
        :);
#else
    asm ("v_mov_b32 %0, 0x0\n\t"
         "v_mov_b32 %1, 0x0\n\t"
         "v_mov_b32 %2, 0x0\n\t"
         "v_mov_b32 %3, 0x0\n\t"
        : "=v"(dst.f32[0]), "=v"(dst.f32[1]), "=v"(dst.f32[2]), "=v"(dst.f32[3])
        :);
#endif
}

template<typename dwordx2>
__forceinline__ __device__ void inline_ds_read2_b32_no_wait_bytes(
        const int& lds_offset, dwordx2& reg_val, const int offset1) {
    asm volatile(
        "ds_read2_b32 %0, %1 offset0:0 offset1:%2\n"
        : "=v"(reg_val)
        : "v"(lds_offset), "B"(offset1)
        : "memory");
}

template<typename VEC>
__forceinline__ __device__ void inlineasm_ds_write_b128(int lds_offset, VEC& data) {
    asm volatile(
        "ds_write_b128 %0, %1\n"
        :: "v"(lds_offset), "v"(data)
        : "memory");
}

inline __host__ __device__ bhalf_t inlineasm_float2bfloat16_nonan(const float f) {
    bhalf_t ret;
#if defined(__gfx938__)
    *(unsigned short*)&ret = __builtin_hcu_cvt_bf16_f32(f, false, false);
#else
    union {
        float fp32;
        unsigned int u32;
    } u = {f};

    u.u32 += 0x7fff + ((u.u32 >> 16) & 1);
    *(unsigned short*)&ret = (u.u32 >> 16);
#endif
    return ret;
}

inline __host__ __device__ unsigned short inlineasm_float2bfloat16_ushort_nonan(const float f) {
    bhalf_t ret = inlineasm_float2bfloat16_nonan(f);
    return *(unsigned short*)&ret;
}

template<class FromType, class ToType, bool Is_short=false,
         typename std::enable_if<std::is_same<FromType, float>::value && Is_short && std::is_same<ToType, BFloat16>::value, int>::type = 0>
__host__ __device__ unsigned short DownCast(const FromType& from_var) {
#if defined(__gfx928__) || defined(__gfx936__)
    return inlineasm_float2bfloat16_ushort_nonan(from_var);
#else
    bhalf_t ret = __float2bfloat16(from_var);
    return *(unsigned short*)&ret;
#endif
}

template<class FromType, class ToType, bool Is_short=false,
         typename std::enable_if<std::is_same<FromType, float>::value && !Is_short && std::is_same<ToType, BFloat16>::value, int>::type = 0>
__host__ __device__ BFloat16 DownCast(const float& from_var) {
    return inlineasm_float2bfloat16_nonan(from_var);
}

template<class FromType, class ToType>
inline __host__ __device__ auto DownCastPair(const vec2_Element<FromType>& source) {
    static_assert(std::is_same_v<FromType, float> && std::is_same_v<ToType, BFloat16>,
                  "Only FP32 to BF16 conversion is supported");

#if defined(__gfx938__) || defined(__gfx946__) || defined(__gfx92a__)
    auto result = __builtin_hcu_cvt_pk_bf16_f32(source[0], source[1], false);
    return *(vec2_Element<bhalf_t>*)(&result);
#else
    vec2_Element<bhalf_t> result;
    result[0] = inlineasm_float2bfloat16_ushort_nonan(source[0]);
    result[1] = inlineasm_float2bfloat16_ushort_nonan(source[1]);
    return result;
#endif
}

template<class FromType, class ToType>
inline __host__ __device__ auto DownCastPairNoPack(const FromType src0, const FromType src1) {
    static_assert(std::is_same_v<FromType, float> && std::is_same_v<ToType, BFloat16>,
                  "Only FP32 to BF16 conversion is supported");

#if defined(__gfx938__) || defined(__gfx946__) || defined(__gfx92a__)
    auto result = __builtin_hcu_cvt_pk_bf16_f32(src0, src1, false);
    return *(vec2_Element<bhalf_t>*)(&result);
#else
    vec2_Element<bhalf_t> result;
    result[0] = inlineasm_float2bfloat16_ushort_nonan(src0);
    result[1] = inlineasm_float2bfloat16_ushort_nonan(src1);
    return result;
#endif
}

}
