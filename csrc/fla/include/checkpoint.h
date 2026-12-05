// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once

#include <cstdint>

#include "block_info.h"
#include "utils.h"

namespace FLA_NAMESPACE {

struct CheckpointTarget
{
    int chunk = -1;
    float *destination = nullptr;
};

template <typename Traits, typename Params>
__device__ __forceinline__ CheckpointTarget
resolve_fp32_checkpoint(const Params &params, const int i_nh)
{
    CheckpointTarget target;
    if constexpr (Traits::Store_checkpoint) {
        const int sequence = i_nh / params.H;
        const int head = i_nh - sequence * params.H;
        BlockInfo<Traits::Is_varlen, typename Traits::VarlenIndexT> binfo(
            params, sequence);
        const int64_t offset = params.checkpoint_offset_i64
            ? reinterpret_cast<const int64_t *>(params.checkpoint_offsets)[sequence]
            : reinterpret_cast<const int32_t *>(params.checkpoint_offsets)[sequence];
        int64_t slot = sequence;
        if (params.checkpoint_indices != nullptr) {
            slot = params.checkpoint_index_i64
                ? reinterpret_cast<const int64_t *>(params.checkpoint_indices)[sequence]
                : reinterpret_cast<const int32_t *>(params.checkpoint_indices)[sequence];
        }
        const bool valid =
            offset > 0 && offset < binfo.actual_seqlen() &&
            (offset % Traits::kBlockT == 0) &&
            slot >= 0 && slot < params.checkpoint_rows &&
            (params.checkpoint_indices == nullptr || slot > params.null_state_index);
        target.chunk = valid ? int(offset / Traits::kBlockT) : -1;
        // Do not form an out-of-bounds pointer for invalid indices.
        target.destination = valid
            ? params.checkpoint_state + slot * params.checkpoint_stride +
                  int64_t(head) * Traits::kHeadDimV * Traits::kHeadDimK
            : nullptr;
        // Resolve all added metadata before entering the original hand-counted
        // VMEM pipeline. Explicit operands prevent sinking either load across
        // the fence; the memory clobber prevents recurrence loads crossing it.
        asm volatile(""
                     :
                     : "v"(target.chunk),
                       "v"(reinterpret_cast<uintptr_t>(target.destination))
                     : "memory");
        if constexpr (Traits::Checkpoint_full_barrier) {
            wait_all_and_barrier();
        } else {
            wait_vmcnt<0>();
        }
    }
    return target;
}

template <typename Traits, typename Params, int Slots>
__device__ __forceinline__ void
export_fp32_checkpoint(
    const Params &params,
    const CheckpointTarget &checkpoint,
    const int chunk,
    const int v_begin,
    const fla_f32x2 (&state)[Slots])
{
    if constexpr (Traits::Store_checkpoint) {
        if (chunk == checkpoint.chunk) {
            const int lane = threadIdx.x & 63;
            const int k = (threadIdx.x / 64) * 32 + (lane & 15) * 2;
#pragma unroll
            for (int s = 0; s < Slots; ++s) {
                const int v = v_begin + (lane >> 4) + s * 4;
                if (v < params.V) {
                    float *destination =
                        checkpoint.destination + int64_t(v) * params.K + k;
                    if constexpr (Traits::Checkpoint_pair_store) {
                        // Padded rows need not preserve float2 alignment.
                        if ((reinterpret_cast<uintptr_t>(destination) & 7) == 0) {
                            *reinterpret_cast<fla_f32x2 *>(destination) = state[s];
                        } else {
                            destination[0] = state[s][0];
                            destination[1] = state[s][1];
                        }
                    } else {
                        destination[0] = state[s][0];
                        destination[1] = state[s][1];
                    }
                }
            }
            // Existing hand-scheduled VMEM age proofs assume the original
            // instruction stream. Drain the additional stores only at the
            // selected boundary before entering that stream.
            if constexpr (Traits::Checkpoint_full_barrier) {
                wait_all_and_barrier();
            } else {
                wait_vmcnt<0>();
            }
        }
    }
}

}  // namespace FLA_NAMESPACE
