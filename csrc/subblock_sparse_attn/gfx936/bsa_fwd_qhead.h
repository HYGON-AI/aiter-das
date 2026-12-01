// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once
#include "../bsa_fwd_params.h"
#include <c10/hip/HIPException.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <atomic>

namespace aiter::subblock_sparse::gfx936 {

inline constexpr int64_t kQheadMinSeqlen = 48 * 1024;

template<typename Kernel>
int64_t qhead_cohort(Kernel kernel, int threads, size_t smem_bytes) {
    // Cache hardware capacity only. Scheduling depends on Q length, never on
    // index contents, density, head count or an estimated cache working set.
    static std::atomic<int64_t> cohorts[64]{};
    int device = 0;
    C10_HIP_CHECK(hipGetDevice(&device));
    if (device < 0 || device >= 64) return 0;
    const auto cached = cohorts[device].load(std::memory_order_acquire);
    if (cached > 0) return cached;

    hipDeviceProp_t props{};
    C10_HIP_CHECK(hipGetDeviceProperties(&props, device));
    int active = 0;
    C10_HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(
        &active, kernel, threads, smem_bytes));
    const int64_t cohort = 2 * int64_t(props.multiProcessorCount) * active;
    if (cohort > 0) cohorts[device].store(cohort, std::memory_order_release);
    return cohort;
}

inline BsaFwdParams qhead_slice(const BsaFwdParams& p, int64_t batch,
                              int64_t head, int64_t q_begin, int64_t q_blocks) {
    BsaFwdParams part = p;
    const int64_t kv_head = p.num_kv_heads == 1 ? 0 : head;
    part.q_ptr = static_cast<const uint16_t*>(p.q_ptr) + batch * p.q_stride[0]
        + head * p.q_stride[2] + q_begin * 64 * p.q_stride[1];
    part.k_ptr = static_cast<const uint16_t*>(p.k_ptr) + batch * p.k_stride[0]
        + kv_head * p.k_stride[2];
    part.v_ptr = static_cast<const uint16_t*>(p.v_ptr) + batch * p.v_stride[0]
        + kv_head * p.v_stride[2];
    part.o_ptr = static_cast<uint16_t*>(p.o_ptr) + batch * p.o_stride[0]
        + head * p.o_stride[2] + q_begin * 64 * p.o_stride[1];
    part.index_ptr += batch * p.index_stride[0] + head * p.index_stride[1]
        + q_begin * p.index_stride[2];
    if (p.block_nums_ptr) {
        part.block_nums_ptr += batch * p.nums_stride[0] + head * p.nums_stride[1]
            + q_begin * p.nums_stride[2];
    }
    if (p.lse_ptr) {
        part.lse_ptr += batch * p.lse_stride[0] + head * p.lse_stride[1]
            + q_begin * 64 * p.lse_stride[2];
    }
    part.batch = 1;
    part.num_heads = 1;
    part.num_kv_heads = 1;
    part.num_q_blocks = q_blocks;
    part.seqlen_q = std::min(q_blocks * 64, p.seqlen_q - q_begin * 64);
    return part;
}

} // namespace aiter::subblock_sparse::gfx936
