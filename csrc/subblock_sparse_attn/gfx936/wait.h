// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include <hip/hip_runtime.h>

namespace aiter::subblock_sparse::gfx936 {

template<bool Sync>
__device__ __forceinline__ void wait_buffer_data_arrived(int count = 0) {
    __builtin_amdgcn_sched_barrier(0);
    if constexpr (Sync) {
        asm volatile("s_waitcnt vmcnt(%0)\n\ts_barrier" :: "n"(count) : "memory");
    } else {
        asm volatile("s_waitcnt vmcnt(%0)" :: "n"(count) : "memory");
    }
    __builtin_amdgcn_sched_barrier(0);
}

template<const int COUNT>
__forceinline__ __device__ void buffer_load_lds_dwordx1_wait() {
    asm volatile(
        "s_waitcnt vmcnt(%0)\n\t"
        "s_barrier\n"
        :: "B"(COUNT)
        : "memory");
}

template<bool Sync>
__forceinline__ __device__ void wait_lds_data_arrived(const int wait_count=0) {
    __builtin_amdgcn_sched_barrier(0);
    if constexpr (Sync) {
        asm volatile(
            "s_waitcnt lgkmcnt(%0)\n\ts_barrier\n"
            :: "n"(wait_count) : "memory");
    } else {
        asm volatile(
            "s_waitcnt lgkmcnt(%0)\n"
            :: "n"(wait_count) : "memory");
    }
    __builtin_amdgcn_sched_barrier(0);
}

}
