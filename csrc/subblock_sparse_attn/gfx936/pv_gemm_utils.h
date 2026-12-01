// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "utils.h"
#include "wait.h"

namespace aiter::subblock_sparse::gfx936 {

inline constexpr int kVStageRequests = 2;

template<int kHeadDimV, int kBlockM, int kBlockN, int WARP_M, int WARP_N,
         typename Element, bool Is_even_MN>
__forceinline__ __device__ void prefetch_v_to_lds(
        vec4_uint gV,
        Element* v_lds,
        int WARP_ID,
        int seqlen_v_stride,
        int max_seq_kv_offset = -1, int token_base = 0) {
    static_assert(WARP_N == 32, "gfx936 V prefetch expects a 32-key warp tile");
    static_assert(kBlockM % WARP_M == 0);
    static_assert(kBlockN >= 32 && kBlockN % 32 == 0);
    static_assert(kHeadDimV >= 32 && kHeadDimV % 32 == 0);
    static_assert(sizeof(Element) == 2);

    constexpr int WARP_NUM = kBlockM / WARP_M;
    constexpr int kVSliceKeys = 32;
    constexpr int kVTileElements = kVSliceKeys * 32;
    constexpr int kVTiles = kHeadDimV / 32;
    constexpr int kLoadsPerVTile = 2;
    constexpr int kTotalLoads = kVTiles * kLoadsPerVTile;
    constexpr bool kEvenWaveLoads = (kTotalLoads % WARP_NUM == 0);
    constexpr int kLoadsPerWave = (kTotalLoads + WARP_NUM - 1) / WARP_NUM;
    // One stage holds kVTiles * kVTileElements = 32 * kHeadDimV halves.

    const int lane_id = threadIdx.x & 63;
    const int lane_token_plain = (lane_id >> 2);
    // Matrix loads require unrotated [key16][head32] order.
    const int lane_token = (lane_token_plain & 3) + (lane_token_plain >> 2) * 8;
    // Each dwordx4 request covers 16 keys x 32 head dims.
    #pragma unroll
    for (int load_i = 0; load_i < kLoadsPerWave; ++load_i) {
        const int load_idx = WARP_ID + load_i * WARP_NUM;
        if constexpr (!kEvenWaveLoads) {
            if (load_idx >= kTotalLoads) {
                continue;
            }
        }
        const int head_tile = (load_idx >> 1);
        const int row_half = (load_idx & 1);
        int seqlen_pos = row_half * 4 + lane_token;
        int head_offset = head_tile * 32 + (lane_id & 3) * 8;
        int lds_offset = head_tile * kVTileElements + row_half * (32 * 16);

        if constexpr (not Is_even_MN) {
            seqlen_pos = min(seqlen_pos, max_seq_kv_offset - 1);
        }

        const int offset_v = (seqlen_pos + token_base) * seqlen_v_stride + head_offset;
        inline_buffer_load_dwordx4_lds<Element, 1>(v_lds, gV, lds_offset, 0, offset_v);
    }
    __builtin_amdgcn_sched_barrier(0);
}

template<typename Element>
__device__ __forceinline__ void load_v_stage(
        vec4_uint descriptor, Element* lds, int stage, int wave, int stride) {
    prefetch_v_to_lds<128, 64, 64, 16, 32, Element, true>(
        descriptor, lds + stage * 4096, wave, stride, -1, stage * 32);
}

template<int Pending, typename Element>
__device__ __forceinline__ void pv_gemm_stage(
        Element* lds, int stage, int lane,
        const union_vec2_f16x2<Element> probabilities[2][4], vec4_Accum<float> output[4][2]) {
    buffer_load_lds_dwordx1_wait<Pending>();
    const int base = int(reinterpret_cast<uintptr_t>(lds)) + stage * 8192 + (lane & 63) * 16;
    union_vec4_f16x2<Element> v[2][2];
    auto read = [&](int tile, int buffer) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int address = base + tile * 2048 + half * 1024;
            #if defined(__gfx936__)
            auto raw = __builtin_amdgcn_ds_read_m32x16f16_alt(
                (__attribute__((address_space(3))) __fp16*)address, short(0));
            v[buffer][half].f16x8 = __builtin_bit_cast(vec8_Element<Element>, raw);
            #endif
        }
    };
    __builtin_amdgcn_sched_barrier(0);
    read(0, 0);
    asm volatile("s_setprio 1");
    #pragma unroll
    for (int tile = 0; tile < 4; ++tile) {
        const int buffer = tile & 1;
        if (tile < 3) {
            read(tile + 1, buffer ^ 1);
            asm volatile("s_waitcnt lgkmcnt(2)" ::: "memory");
        } else {
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        }
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const auto p = probabilities[stage][half * 2].f16x4;
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                output[tile][n].f32 = mmac<Element, float>(p, v[buffer][half].f16x4[n], output[tile][n].f32);
            }
        }
    }
    asm volatile("s_setprio 0");
}

}
