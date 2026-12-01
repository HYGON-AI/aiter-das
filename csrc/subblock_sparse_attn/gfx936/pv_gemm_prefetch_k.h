// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "get_next_kv.h"
#include "qk_gemm_utils.h"
#include "pv_gemm_utils.h"

namespace aiter::subblock_sparse::gfx936 {

template<int Groups, typename Element>
__device__ __forceinline__ void pv_gemm_prefetch_k(
        const BsaFwdParams& params, const uint32_t (&ids)[Groups], int64_t v_base,
        Element* v_lds, const union_vec2_f16x2<Element> probabilities[Groups * 2][4],
        vec4_Accum<float> output[4][2], int wave, int stride,
        bool prefetch_next_k, const uint32_t (&pending_index)[Groups], int64_t k_base) {
    const int lane = threadIdx.x & 63;
    __syncthreads();
    #pragma unroll
    for (int group = 0; group < Groups; ++group) {
        auto gV = getNextKV936<false, Groups, Element>(params, ids, group, v_base);
        // V0 is already prefetched. Load V1 while consuming V0.
        load_v_stage<Element>(gV, v_lds, 1, wave, stride);
        pv_gemm_stage<kVStageRequests>(v_lds, 0, lane, probabilities + group * 2, output);
        __syncthreads();
        if (group + 1 < Groups) {
            auto next = getNextKV936<false, Groups, Element>(params, ids, group + 1, v_base);
            load_v_stage<Element>(next, v_lds, 0, wave, stride);
            pv_gemm_stage<kVStageRequests>(v_lds, 1, lane, probabilities + group * 2, output);
            __syncthreads();
        } else if (prefetch_next_k) {
            auto next_k = getNextKV936(reinterpret_cast<const Element*>(params.k_ptr),
                params.k_stride[1], k_base, __builtin_amdgcn_readfirstlane(pending_index[0]), params.num_k_blocks, params.seqlen_k);
            load_k_stage<Element>(next_k, v_lds, 0, wave, static_cast<int>(params.k_stride[1]));
            pv_gemm_stage<kKStageRequests>(v_lds, 1, lane, probabilities + group * 2, output);
        } else {
            pv_gemm_stage<0>(v_lds, 1, lane, probabilities + group * 2, output);
        }
    }
}

}
