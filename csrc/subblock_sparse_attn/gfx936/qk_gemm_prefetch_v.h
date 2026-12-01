// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "get_next_kv.h"
#include "qk_gemm_utils.h"
#include "pv_gemm_utils.h"

namespace aiter::subblock_sparse::gfx936 {

template<int Groups, bool PruneQK = false, typename Element>
__device__ __forceinline__ void qk_gemm_prefetch_v(
        const BsaFwdParams& params, const uint32_t (&ids)[Groups], int64_t k_base, int64_t v_base,
        Element* lds, const vec4_Element<Element> q_reg[4][2],
        vec4_Accum<float> scores[Groups * 2][4], int wave, int k_stride, int v_stride, int active_groups) {
    const int lane = threadIdx.x & 63;
    __syncthreads();
    #pragma unroll
    for (int group = 0; group < Groups; ++group) {
        #pragma unroll
        for (int tile = 0; tile < 2; ++tile) {
            #pragma unroll
            for (int fragment = 0; fragment < 4; fragment += 2)
                inline_vgpr4_init_zero(scores[group * 2 + tile][fragment]);
        }
        if constexpr (PruneQK) {
            // Inactive slots become -inf in the original BN256 mask below.
            // Their QK products are unused. Keep softmax and every PV update
            // in the original order, including the zero-probability slots.
            if (group >= active_groups) continue;
        }
        auto gK = getNextKV936<true, Groups, Element>(params, ids, group, k_base);
        // K0 is already prefetched. Load K1 while consuming K0.
        load_k_stage<Element>(gK, lds, 1, wave, k_stride);
        qk_gemm_stage<kKStageRequests>(lds, 0, lane, q_reg, scores + group * 2);
        __syncthreads();
        if (group + 1 < Groups && (!PruneQK || group + 1 < active_groups)) {
            auto next = getNextKV936<true, Groups, Element>(params, ids, group + 1, k_base);
            load_k_stage<Element>(next, lds, 0, wave, k_stride);
            qk_gemm_stage<kKStageRequests>(lds, 1, lane, q_reg, scores + group * 2);
            __syncthreads();
        } else {
            qk_gemm_stage<0>(lds, 1, lane, q_reg, scores + group * 2);
        }
    }
    auto gV = getNextKV936<false, Groups, Element>(params, ids, 0, v_base);
    load_v_stage<Element>(gV, lds, 0, wave, v_stride);
}

}
