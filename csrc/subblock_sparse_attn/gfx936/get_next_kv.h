// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "../bsa_fwd_params.h"
#include "utils.h"

namespace aiter::subblock_sparse::gfx936 {

template<typename Element>
__forceinline__ __device__ vec4_uint getNextKV936(
        const Element* tensor, int64_t token_stride, int64_t row_offset,
        uint32_t block_id, int64_t k_blocks, int64_t sequence_k) {
    int64_t block_stride = 64 * token_stride;
    asm("" : "+s"(block_stride));
    const int64_t offset = row_offset + uint64_t(block_id) * block_stride;
    auto descriptor = prepare_for_buffer_load<128>(tensor + offset);
    // The host guarantees contiguous D128 rows and a safe token stride for
    // partial blocks. Bound the final KV64 so missing rows load as zero,
    // preserving the padded-input semantics without allocating padded K/V.
    const int64_t tail = sequence_k & 63;
    if (tail != 0 && block_id == k_blocks - 1) {
        const uint64_t bytes = uint64_t(tail - 1) * token_stride * sizeof(Element) + 128 * sizeof(Element);
        descriptor[2] = bytes < 0x80000000ull ? bytes : 0x80000000ull;
    }
    return descriptor;
}

template<bool IsK, int Groups, typename Element>
__forceinline__ __device__ vec4_uint getNextKV936(
        const BsaFwdParams& params, const uint32_t (&ids)[Groups], int group, int64_t base) {
    static_assert(Groups == 4);
    const int64_t stride = IsK ? params.k_stride[1] : params.v_stride[1];
    const Element* ptr = reinterpret_cast<const Element*>(IsK ? params.k_ptr : params.v_ptr);
    return getNextKV936(ptr, stride, base, ids[group], params.num_k_blocks, params.seqlen_k);
}

__forceinline__ __device__ void load_kv_indices(
        const BsaFwdParams& params, int64_t row, int64_t slot, int64_t count,
        uint32_t (&ids)[4]) {
    const auto* first = params.index_ptr + row + slot * params.index_stride[3];
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const auto* address = slot + b < count ? first + b * params.index_stride[3] : first;
        ids[b] = __builtin_amdgcn_readfirstlane(*address);
    }
}

__forceinline__ __device__ void prefetch_kv_indices(
        const BsaFwdParams& params, int64_t row, int64_t slot, int64_t count,
        uint32_t (&pending)[4]) {
    const auto* first = params.index_ptr + row + slot * params.index_stride[3];
    __builtin_amdgcn_sched_barrier(0);
    if (params.index_stride[3] == 1 && slot + 4 <= count) {
        vec4_uint loaded;
        asm volatile("s_load_dwordx4 %0, %1, 0\n"
                     : "=s"(loaded) : "s"(first) : "memory");
        #pragma unroll
        for (int b = 0; b < 4; ++b) pending[b] = loaded[b];
    } else {
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const auto* address = slot + b < count ? first + b * params.index_stride[3] : first;
            asm volatile("s_load_dword %0, %1, 0\n"
                         : "=s"(pending[b]) : "s"(address) : "memory");
        }
    }
    __builtin_amdgcn_sched_barrier(0);
}

__forceinline__ __device__ void wait_kv_indices(uint32_t (&pending)[4]) {
    asm volatile("s_waitcnt lgkmcnt(0)\n"
                 : "+s"(pending[0]), "+s"(pending[1]), "+s"(pending[2]), "+s"(pending[3])
                 : : "memory");
    __builtin_amdgcn_sched_barrier(0);
}

}
