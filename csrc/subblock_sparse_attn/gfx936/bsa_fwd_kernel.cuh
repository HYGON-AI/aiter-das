// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include <hip/hip_runtime.h>
#include <type_traits>
#include "../bsa_fwd_params.h"
#include "../common/bsa_fwd_prologue.h"
#include "bsa_kernel_traits.h"
#include "get_next_kv.h"
#include "qk_gemm_utils.h"
#include "qk_gemm_prefetch_v.h"
#include "pv_gemm_prefetch_k.h"
#include "softmax.h"
#include "fwd_epilogue.h"

namespace aiter::subblock_sparse::gfx936 {

template<typename KernelTraits, bool HasBlockSizes, bool HasVariableBlockNums, bool ReturnLSE>
__device__ void compute_bsa_1rowblock(const BsaFwdParams& params, int64_t batch, int64_t head,
                                int64_t q_block, int wave_id) {
    constexpr int BN = KernelTraits::kBlockN;
    constexpr int Groups = BN / 64;
    using Element = typename KernelTraits::Element;
    using index_t = int64_t;
    extern __shared__ Element smem[];
    const int valid_q = min(int64_t(64), params.seqlen_q - q_block * 64);
    index_t q_stride, k_stride, v_stride, o_stride;
    index_t q_offset, k_offset, v_offset, o_offset;
    fwd_prologue_compute_offset<64>(q_stride, k_stride, v_stride, o_stride,
        q_offset, k_offset, v_offset, o_offset, batch, head, q_block, params);

    float* lse_row = nullptr;
    if constexpr (ReturnLSE) {
        const index_t offset = batch * params.lse_stride[0] + head * params.lse_stride[1]
            + q_block * 64 * params.lse_stride[2];
        lse_row = params.lse_ptr + offset;
    }
    index_t count = params.block_sparse_num;
    if constexpr (HasVariableBlockNums) {
        count = __builtin_amdgcn_readfirstlane(params.block_nums_ptr[
            batch * params.nums_stride[0] + head * params.nums_stride[1] + q_block * params.nums_stride[2]]);
    }
    if (count <= 0) {
        auto* out = reinterpret_cast<Element*>(params.o_ptr) + o_offset;
        for (int i = threadIdx.x; i < valid_q * 128; i += blockDim.x) {
            out[(i / 128) * o_stride + i % 128] = Element(0.0f);
        }
        if constexpr (ReturnLSE) {
            if (threadIdx.x < valid_q) {
                lse_row[threadIdx.x * params.lse_stride[2]] = -INFINITY;
            }
        }
        return;
    }

    vec2_Accum<float> scores_max[1], scores_sum[1];
    vec4_Accum<float> acc_o[4][2];
    attention_initialize<4, 1, 1, 1, float>(scores_max, scores_sum, acc_o);

    vec4_Element<Element> q_reg[4][2];
    auto gQ = prepare_for_buffer_load<128>(reinterpret_cast<const Element*>(params.q_ptr) + q_offset);
    prefetch_q_to_vgpr<128, 64, 32, 16, Element, false>(gQ, smem, q_reg, wave_id, q_stride, valid_q);
    const index_t row = batch * params.index_stride[0] + head * params.index_stride[1]
                        + q_block * params.index_stride[2];
    uint32_t selected_ids[Groups];
    load_kv_indices(params, row, 0, count, selected_ids);
    auto first_k = getNextKV936<true, Groups, Element>(params, selected_ids, 0, k_offset);
    load_k_stage<Element>(first_k, smem, 0, wave_id, k_stride);

    using Slot = std::conditional_t<HasVariableBlockNums, uint32_t, index_t>;
    for (Slot start = 0; start < count; start += Groups) {
        vec4_Accum<float> scores[BN / 32][4];
        if (start + Groups > count) {
            qk_gemm_prefetch_v<Groups, true>(params, selected_ids, k_offset, v_offset,
                smem, q_reg, scores, wave_id, k_stride, v_stride, int(count - start));
        } else {
            qk_gemm_prefetch_v<Groups, false>(params, selected_ids, k_offset, v_offset,
                smem, q_reg, scores, wave_id, k_stride, v_stride, Groups);
        }

        vec4_uint pending_vector;
        uint32_t pending_index[Groups];
        if (start + Groups < count) prefetch_index_vector(params, row, start + Groups, count, pending_vector);

        if (start + Groups >= count) {
            #pragma unroll
            for (int group = 0; group < Groups; ++group) {
                int size = start + group < count ? 64 : 0;
                if constexpr (HasBlockSizes) {
                    if (start + group < count && selected_ids[group] == params.num_k_blocks - 1)
                        size = __builtin_amdgcn_readfirstlane(params.block_sizes_ptr[index_t(selected_ids[group]) * params.sizes_stride]);
                }
                if (size < 64) apply_mask_gfx936(scores + group * 2, size);
            }
        }

        softmax_rescale_o<false, true, vec4_Accum<float>, vec2_Accum<float>, 128, 32, 16, BN, false>(
            scores, scores_max, scores_sum, acc_o, params.softmax_scale * 1.4426950408889634f);
        union_vec2_f16x2<Element> probabilities[BN / 32][4];
        convert_pk_type<16, BN, Element, float>(probabilities, scores);

        if (start + Groups < count) {
            wait_index_vector(pending_vector);
            #pragma unroll
            for (int i = 0; i < Groups; ++i) pending_index[i] = pending_vector[i];
        }
        pv_gemm_prefetch_k<Groups>(params, selected_ids, v_offset, smem, probabilities, acc_o,
                          wave_id, v_stride, start + Groups < count, pending_index, k_offset);

        if (start + Groups < count) {
            asm volatile("" : "+s"(pending_index[0]), "+s"(pending_index[1]),
                         "+s"(pending_index[2]), "+s"(pending_index[3]) : : "memory");
            #pragma unroll
            for (int b = 0; b < Groups; ++b) selected_ids[b] = __builtin_amdgcn_readfirstlane(pending_index[b]);
        }
    }

    __syncthreads();
    vec2_Accum<float> lse[1];
    fwd_epilugue_rescale_acco<16, 32, 128, false, float>(acc_o, lse, scores_max, scores_sum, params.softmax_scale, 1.0f);
    int lane = threadIdx.x & 63;
    asm volatile("" : "+v"(lane));
    lane &= 63;
    if constexpr (ReturnLSE) {
        fwd_epilogue_store_lse<16, false, false, false, float>(lse, lse_row, 0, wave_id, lane, 0, valid_q);
    }
    auto* out = reinterpret_cast<Element*>(params.o_ptr) + o_offset;
    fwd_epilogue_store_output_gfx936<Element>(out, acc_o, wave_id, lane, o_stride, valid_q, smem);
}

template<typename KernelTraits, bool HasBlockSizes, bool HasVariableBlockNums, bool ReturnLSE>
__global__ void __launch_bounds__(KernelTraits::kNThreads, 1) bsa_fwd_kernel_gfx936(BsaFwdParams params) {
    static_assert(KernelTraits::kNWarps == KernelTraits::kBlockM / KernelTraits::kWaveM,
                  "each wave must own one Q row tile");
    static_assert(KernelTraits::kBlockM == 64 && KernelTraits::kBlockN == 256,
                  "gfx936 uses a fixed BM64/BN256 compute tile");
    static_assert(KernelTraits::kSparseBlockN == 64, "BSA routing uses 64-token blocks");
    const int64_t q_block = blockIdx.x;
    const int64_t head = blockIdx.y;
    const int64_t batch = blockIdx.z;
    const int wave_id_vec = threadIdx.x / KernelTraits::kWaveSize;
    const int wave_id = __builtin_amdgcn_readfirstlane(wave_id_vec);
    compute_bsa_1rowblock<KernelTraits, HasBlockSizes, HasVariableBlockNums, ReturnLSE>(params, batch, head, q_block, wave_id);
}

}
