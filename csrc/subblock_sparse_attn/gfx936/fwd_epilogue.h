// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include <hip/hip_runtime.h>
#include <cmath>
#include "../common/numeric_types.h"
#include "intrinsic.h"
#include "utils.h"
#include "wait.h"

namespace aiter::subblock_sparse::gfx936 {

template<int WARP_M, int kBlockK, int kHeadDimV, bool Is_dropout, typename ElementAccum>
__forceinline__ __device__ void fwd_epilugue_rescale_acco(
    vec4_Accum<ElementAccum> acc_o[(kHeadDimV / kBlockK) * ((WARP_M + 31) / 32) * (kBlockK / 32)][2],
    vec2_Accum<ElementAccum> lse[(WARP_M + 31) / 32],
    vec2_Accum<ElementAccum> scores_max[(WARP_M + 31) / 32],
    vec2_Accum<ElementAccum> scores_sum[(WARP_M + 31) / 32],
    const ElementAccum scale_softmax,
    const ElementAccum rp_dropout) {
    static_assert(WARP_M == 16, "gfx936 output accumulators use WAVE_M16");
    #pragma unroll
    for (int mi = 0; mi < ((WARP_M + 31) / 32); ++mi) {
        #pragma unroll
        for(int min_tile_m = 0; min_tile_m < WARP_M / 16; ++min_tile_m) {
            ElementAccum sum = scores_sum[mi].f32[min_tile_m];
            ElementAccum inv_sum = (sum == 0.f || sum != sum) ? 1.f : 1.f / sum;
            lse[mi].f32[min_tile_m] = (sum == 0.f || sum != sum) ? INFINITY : scores_max[mi].f32[min_tile_m] * scale_softmax + __logf(sum);
            ElementAccum scale = Is_dropout ? inv_sum * rp_dropout: inv_sum;
            __float2 scale_pair = {scale, scale};
            #pragma unroll
            for (int ni = 0; ni < (kBlockK / 32); ++ni) {
                #pragma unroll
                for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                    const int mmac_id = min_tile_n;
                    #pragma unroll
                    for(int pv_n_loop = 0; pv_n_loop < (kHeadDimV / kBlockK); ++pv_n_loop) {
                        const int pv_tile_id = pv_n_loop * ((WARP_M + 31) / 32) * (kBlockK / 32) + ni * ((WARP_M + 31) / 32) + mi;
                        #if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx946__) || defined(__gfx92a__)
                            for(int vec_id = 0; vec_id < 2; ++vec_id) {
                                acc_o[pv_tile_id][mmac_id].u64[vec_id] = __builtin_hcu_pk_mul_f32(
                                    acc_o[pv_tile_id][mmac_id].u64[vec_id],
                                    scale_pair
                                );
                            }
                        #else
                            for(int vec_id = 0; vec_id < 4; ++vec_id) {
                                acc_o[pv_tile_id][mmac_id].f32[vec_id] *= scale;
                            }
                        #endif
                    }
                }
            }
        }
    }
}

template<int WARP_M, bool Is_even_MN, bool SplitD, bool Is_Interleaved, typename ElementAccum>
__forceinline__ __device__ void fwd_epilogue_store_lse(
    vec2_Accum<ElementAccum> lse[(WARP_M + 31) / 32],
    void *softmax_lse_ptr,
    int row_offset_lse,
    int warp_id,
    int lane_id,
    int headdim_split_id,
    int seqlen_q_limit) {

    ElementAccum * gLSE = reinterpret_cast<ElementAccum*>(softmax_lse_ptr) + row_offset_lse;
    #if (DEBUG_LEVEL >= 1)
        ElementAccum * scores_sum_ptr = reinterpret_cast<ElementAccum*>(scores_sum_ptr) + row_offset_lse;
        ElementAccum * scores_max_ptr = reinterpret_cast<ElementAccum*>(scores_max_ptr) + row_offset_lse;
    #endif
    const bool write_lse = SplitD > 1 ? (lane_id >> 4) == 0 and headdim_split_id == 0: (lane_id >> 4) == 0;
    if (write_lse) {
        #pragma unroll
        for (int mi = 0; mi < ((WARP_M + 31) / 32); ++mi) {
            #pragma unroll
            for(int min_tile_m = 0; min_tile_m < WARP_M / 16; ++min_tile_m) {
                const int row = Is_Interleaved
                    ? warp_id * WARP_M + mi * 32 + (lane_id & 15) + min_tile_m * 16
                    : warp_id * WARP_M + mi * 32 + (lane_id & 15) * (WARP_M / 16) + min_tile_m;
                if constexpr (Is_even_MN) {
                    gLSE[row] = lse[mi].f32[min_tile_m];
                    #if (DEBUG_LEVEL >= 1)
                        scores_sum_ptr[row] = scores_sum[mi].f32[min_tile_m];
                        scores_max_ptr[row] = scores_max[mi].f32[min_tile_m];
                    #endif
                } else {
                    if (row < seqlen_q_limit) {
                        gLSE[row] = lse[mi].f32[min_tile_m];
                        #if (DEBUG_LEVEL >= 1)
                            scores_sum_ptr[row] = scores_sum[mi].f32[min_tile_m];
                            scores_max_ptr[row] = scores_max[mi].f32[min_tile_m];
                        #endif
                    }
                }
            }
        }
    }
}

// Matrix-load V changes which output columns each accumulator component owns.
// Repack only the final output in existing LDS, following the peer epilogue.
template<typename Element>
__device__ __forceinline__ void fwd_epilogue_store_output_gfx936(
        Element* out, vec4_Accum<float> acc[4][2],
        int wave, int lane, int stride, int valid, Element* lds) {
    const int row = lane & 15;
    const int head_pair = lane >> 4;
    #pragma unroll
    for (int tile = 0; tile < 4; ++tile) {
        Element* scratch = lds + wave * 1024 + (tile & 1) * 512;
        union_vec4_f16x2<Element> bits;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            bits.f16x2[i] = DownCastPairNoPack<float, Element>(acc[tile][0].f32[i], acc[tile][1].f32[i]);
        }
        const int write = (row * 16 + head_pair * 4) * 4;
        inlineasm_ds_write_b128(int(reinterpret_cast<uintptr_t>(scratch)) + write, bits.f32);
        wait_lds_data_arrived<false>(0);
        const int word = (lane >> 2) * 16 + (lane & 3);
        union_vec2_f16x2<Element> lo, hi;
        inline_ds_read2_b32_no_wait_bytes(int(reinterpret_cast<uintptr_t>(scratch)) + word * 4, lo.u64, 4);
        inline_ds_read2_b32_no_wait_bytes(int(reinterpret_cast<uintptr_t>(scratch)) + (word + 8) * 4, hi.u64, 4);
        wait_lds_data_arrived<false>(0);
        const vec4_uint data = {uint32_t(lo.i32[0]), uint32_t(lo.i32[1]), uint32_t(hi.i32[0]), uint32_t(hi.i32[1])};
        const int global_row = wave * 16 + (lane >> 2);
        if (global_row < valid) {
            *reinterpret_cast<vec4_uint*>(out + global_row * stride + tile * 32 + (lane & 3) * 8) = data;
        }
    }
}

}
