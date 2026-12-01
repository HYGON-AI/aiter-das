// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "utils.h"
#include "wait.h"

namespace aiter::subblock_sparse::gfx936 {

inline constexpr int kKStageRequests = 2;

template<int kHeadDim, int kBlockM, int kBlockK, int WARP_M, typename Element, bool Is_even_MN>
__forceinline__ __device__ void prefetch_q_to_vgpr(
        vec4_uint gQ,
        Element* q_lds,
        vec4_Element<Element> q_reg[kHeadDim / kBlockK][2],
        int WARP_ID,
        int seqlen_q_stride,
        int max_seq_q_offset = -1) {

    static_assert(kHeadDim == 128 && kBlockM == 64 && WARP_M == 16);
    union_vec4_f16x2<Element> raw[4][1];

    static_assert(kBlockK == 32, "gfx936 Q prefetch requires kBlockK == 32");
    static_assert(WARP_M % 16 == 0, "gfx936 Q prefetch requires WARP_M % 16 == 0");
    static_assert(kBlockM % WARP_M == 0, "kBlockM must be divisible by WARP_M");
    static_assert(kHeadDim % kBlockK == 0, "kHeadDim must be divisible by kBlockK");
    static_assert(sizeof(Element) == 2, "gfx936 Q prefetch expects f16/bf16 elements");

    constexpr int WARP_NUM = kBlockM / WARP_M;

    int lane_id = threadIdx.x & 63; // lane id, 0-63
    const int lane_q_row = lane_id >> 2;
    const int lane_q_head_base = lane_id & 3;

    int stage_id = 0;
    int k_loop = 0;

    const int q_stage_base0 = stage_id * WARP_NUM * WARP_M * 32 + WARP_ID * WARP_M * 32;
    #pragma unroll
    for (int load_id = 0; load_id < WARP_M / 16; ++load_id) {
        int seqlen_pos = WARP_M * WARP_ID + load_id * 16 + lane_q_row;
        if constexpr (not Is_even_MN) {
            seqlen_pos = min(seqlen_pos, max_seq_q_offset - 1);
        }
        const int q_row_local = load_id * 16 + lane_q_row;
        const int lane_q_head = ((lane_q_head_base - (q_row_local >> 1)) & 3) * 8;
        const int offset_v = seqlen_pos * seqlen_q_stride + lane_q_head;
        const int lds_offset = q_stage_base0 + load_id * 32 * 16;
        inline_buffer_load_dwordx4_lds<Element, 1>(q_lds, gQ, lds_offset, 0, offset_v);
    }

    #pragma unroll
    for (k_loop = 1; k_loop < kHeadDim / kBlockK; k_loop++) {
        // Wait for prior DS reads before overwriting the Q stage.
        if (k_loop > 1) {
            wait_lds_data_arrived<false>(0);
        }
        stage_id ^= 1;
        const int q_stage_base = stage_id * WARP_NUM * WARP_M * 32 + WARP_ID * WARP_M * 32;
        const int offset_s = k_loop * kBlockK;
        #pragma unroll
        for (int load_id = 0; load_id < WARP_M / 16; ++load_id) {
            int seqlen_pos = WARP_M * WARP_ID + load_id * 16 + lane_q_row;
            if constexpr (not Is_even_MN) {
                seqlen_pos = min(seqlen_pos, max_seq_q_offset - 1);
            }
            const int q_row_local = load_id * 16 + lane_q_row;
            const int lane_q_head = ((lane_q_head_base - (q_row_local >> 1)) & 3) * 8;
            const int offset_v = seqlen_pos * seqlen_q_stride + lane_q_head;
            const int lds_offset = q_stage_base + load_id * 32 * 16;
            inline_buffer_load_dwordx4_lds<Element, 1>(q_lds, gQ, lds_offset, offset_s, offset_v);
        }

        int lds_offset = (stage_id ^ 1) * WARP_NUM * WARP_M * 32 + WARP_ID * WARP_M * 32;
        int lds_read_base = reinterpret_cast<size_t>(q_lds) + lds_offset * 2;
        #pragma unroll
        for (int min_tile_m = 0; min_tile_m < WARP_M / 16; min_tile_m++) {
            const int row_local = min_tile_m * 16 + (lane_id & 15);
            const int head_chunk = ((lane_id >> 4) + (row_local >> 1)) & 3;
            int lds_addr = lds_read_base + (row_local * 32 + head_chunk * 8) * 2;

            wait_buffer_data_arrived<false>(WARP_M / 16 * 2 - 1 - min_tile_m);

            __builtin_amdgcn_sched_barrier(0);
            asm volatile("ds_read_b128 %0, %1\n" : "=v"(raw[k_loop - 1][min_tile_m].f16x8) : "v"(lds_addr) : );
            __builtin_amdgcn_sched_barrier(0);
        }
    }

    int lds_offset = stage_id * WARP_NUM * WARP_M * 32 + WARP_ID * WARP_M * 32;
    int lds_read_base = reinterpret_cast<size_t>(q_lds) + lds_offset * 2;
    #pragma unroll
    for (int min_tile_m = 0; min_tile_m < WARP_M / 16; min_tile_m++) {
        const int row_local = min_tile_m * 16 + (lane_id & 15);
        const int head_chunk = ((lane_id >> 4) + (row_local >> 1)) & 3;
        int lds_addr = lds_read_base + (row_local * 32 + head_chunk * 8) * 2;

        wait_buffer_data_arrived<false>(WARP_M / 16 - 1 - min_tile_m);

        __builtin_amdgcn_sched_barrier(0);
        asm volatile("ds_read_b128 %0, %1\n" : "=v"(raw[k_loop - 1][min_tile_m].f16x8) : "v"(lds_addr) : );
        __builtin_amdgcn_sched_barrier(0);
    }

    wait_lds_data_arrived<true>();
    // Each f16x4 half is one 16x16x16 MMAC A fragment.
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        q_reg[i][0] = raw[i][0].f16x4[0];
        q_reg[i][1] = raw[i][0].f16x4[1];
    }
}

template<int kHeadDim, int kBlockN, int kBlockK, int WARP_NUM, int WARP_N, typename Element, bool Is_even_MN>
__forceinline__ __device__ void prefetch_k_to_lds(
        vec4_uint gK,
        Element* k_lds,
        int WARP_ID,
        int seqlen_k_stride,
        int max_seq_k_offset = -1, int token_base = 0) {
    static_assert(kBlockK == 32, "gfx936 K prefetch requires kBlockK == 32");
    static_assert(WARP_N == 32, "gfx936 K prefetch expects a 32-key warp tile");
    static_assert(kHeadDim == 128 && WARP_NUM == 4, "gfx936 D128 K prefetch uses four waves");
    static_assert(sizeof(Element) == 2, "gfx936 K prefetch expects f16/bf16 elements");
    static_assert(kBlockN >= 32 && kBlockN % 32 == 0, "kBlockN must contain whole 32-key slices");

    const int lane_id = threadIdx.x & 63;
    const int lane_seq_offset = (lane_id >> 2);
    const int lane_head_offset_base = (lane_id & 3);

    #pragma unroll
    for (int head_tile32 = WARP_ID >> 1; head_tile32 < kHeadDim / kBlockK; head_tile32 += 2) {
        const int key_tile = WARP_ID & 1;
        const int lane_head_offset = head_tile32 * 32 + ((lane_head_offset_base - (lane_seq_offset >> 2)) & 3) * 8;

        int seqlen_pos = key_tile * 4 + (lane_seq_offset >> 2) * 8 + (lane_seq_offset & 3);
        if constexpr (not Is_even_MN) {
            seqlen_pos = min(seqlen_pos, max_seq_k_offset - 1);
        }

        const int lds_offset = (head_tile32 * 4 + key_tile * 2) * 16 * 16;
        const int offset_v = (seqlen_pos + token_base) * seqlen_k_stride + lane_head_offset;
        inline_buffer_load_dwordx4_lds<Element, 1>(k_lds, gK, lds_offset, 0, offset_v);
    }
    __builtin_amdgcn_sched_barrier(0);
}

template<typename Element>
__device__ __forceinline__ void load_k_stage(
        vec4_uint descriptor, Element* lds, int stage, int wave, int stride) {
    // Keep the descriptor's original bound. The stage displacement is included
    // in the helper's checked vector offset, preserving tail zero filling.
    prefetch_k_to_lds<128, 64, 32, 4, 32, Element, true>(
        descriptor, lds + stage * 4096, wave, stride, -1, stage * 32);
}

template<typename Element, typename ElementAccum>
__forceinline__ __device__ void qk_mmac_fragment(
        const vec4_Element<Element> q_reg[4][2],
        const union_vec4_f16x2<Element> k_reg[2],
        vec4_Accum<ElementAccum> s_reg[2][4],
        int reduction_tile, int sequence_tile, int fragment) {

    #pragma unroll
    for (int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
        const int q_tile_id = reduction_tile;
        const int accumulator_id = fragment * 2;
        s_reg[sequence_tile][accumulator_id].f32 = mmac<Element, ElementAccum>(
            q_reg[q_tile_id][min_tile_k],
            vec4_Element<Element>{k_reg[fragment].f16x2[2 * min_tile_k][0],
                                 k_reg[fragment].f16x2[2 * min_tile_k][1],
                                 k_reg[fragment].f16x2[2 * min_tile_k + 1][0],
                                 k_reg[fragment].f16x2[2 * min_tile_k + 1][1]},
            s_reg[sequence_tile][accumulator_id].f32);

    }
    asm volatile("" : : "v"(s_reg[sequence_tile][fragment * 2].f32));
}

template<int Pending, typename Element>
__device__ __forceinline__ void qk_gemm_stage(
        Element* lds, int stage, int lane,
        const vec4_Element<Element> q[4][2], vec4_Accum<float> scores[2][4]) {
    buffer_load_lds_dwordx1_wait<Pending>();
    const int token = ((lane & 15) >> 2) + ((lane & 3) << 2);
    const int group = ((token >> 2) + (lane >> 4)) & 3;
    const int base = int(reinterpret_cast<uintptr_t>(lds)) + stage * 8192 + (token * 32 + group * 8) * 2;
    union_vec4_f16x2<Element> k[2][2];
    auto read = [&](int r, int buffer) {
        const int addr = base + r * 2048;
        asm volatile("ds_read_b128 %0, %1" : "=v"(k[buffer][0]) : "v"(addr));
        asm volatile("ds_read_b128 %0, %1 offset:1024" : "=v"(k[buffer][1]) : "v"(addr));
    };
    __builtin_amdgcn_sched_barrier(0);
    read(0, 0);
    asm volatile("s_setprio 1");
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        const int buffer = r & 1;
        read(r + 1, buffer ^ 1);
        asm volatile("s_waitcnt lgkmcnt(3)" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
        qk_mmac_fragment<Element, float>(q, k[buffer], scores, r, stage, 0);
        asm volatile("s_waitcnt lgkmcnt(2)" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
        qk_mmac_fragment<Element, float>(q, k[buffer], scores, r, stage, 1);
    }
    asm volatile("s_waitcnt lgkmcnt(1)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    qk_mmac_fragment<Element, float>(q, k[1], scores, 3, stage, 0);
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
    qk_mmac_fragment<Element, float>(q, k[1], scores, 3, stage, 1);
    asm volatile("s_setprio 0");
}

}
