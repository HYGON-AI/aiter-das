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

template <typename Traits, int Slots>
__device__ __forceinline__ void
export_fp32_checkpoint(
    const CheckpointTarget &checkpoint,
    const int chunk,
    const int v_begin,
    const fla_f32x2 (&state)[Slots])
{
    if constexpr (Traits::Store_checkpoint) {
        static_assert(Slots * 4 == Traits::kBlockV,
                      "checkpoint state slots must match kBlockV");
        static_assert((Traits::kHeadDimK & 1) == 0,
                      "checkpoint export assumes even kHeadDimK");
        if (chunk == checkpoint.chunk) {
            const int lane = threadIdx.x & 63;
            const int k = (threadIdx.x / 64) * 32 + (lane & 15) * 2;
            const int v0 = v_begin + (lane >> 4);
            float *row_base = checkpoint.destination +
                static_cast<int64_t>(v0) * Traits::kHeadDimK + k;
            typedef fla_f32x2 fla_f32x2_align4
                __attribute__((__may_alias__, __aligned__(4)));
            static_assert(alignof(fla_f32x2_align4) == alignof(float),
                          "checkpoint pair store must not require 8-byte alignment");
#pragma unroll
            for (int s = 0; s < Slots; ++s) {
                if constexpr ((Traits::kHeadDimV % Traits::kBlockV) != 0) {
                    if (v0 + s * 4 >= Traits::kHeadDimV) {
                        continue;
                    }
                }
                // Store f32x2 by value with 4-byte alignment so odd-padded row
                // strides need no per-slot alignment branch while keeping
                // state[s] as an unaddressed <2 x float> vector (preserving
                // baseline FMA/pk_fma codegen and bit-exact outputs).
                *reinterpret_cast<fla_f32x2_align4 *>(
                    row_base + s * 4 * Traits::kHeadDimK) = state[s];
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
