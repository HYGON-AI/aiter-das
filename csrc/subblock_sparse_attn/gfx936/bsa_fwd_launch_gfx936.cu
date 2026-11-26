// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

// Keep gfx936 matrix-load intrinsics out of the gfx938 device pass.
#if defined(__gfx936__) || !defined(__HIP_DEVICE_COMPILE__)
#ifndef AITER_HIP_KERNEL_LAUNCH_CHECK
#if defined(C10_CUDA_KERNEL_LAUNCH_CHECK)
#define AITER_HIP_KERNEL_LAUNCH_CHECK() C10_CUDA_KERNEL_LAUNCH_CHECK()
#elif defined(C10_HIP_KERNEL_LAUNCH_CHECK)
#define AITER_HIP_KERNEL_LAUNCH_CHECK() C10_HIP_KERNEL_LAUNCH_CHECK()
#else
#define AITER_HIP_KERNEL_LAUNCH_CHECK() C10_HIP_CHECK(hipGetLastError())
#endif
#endif

#include "../bsa_fwd_launch.h"
#include "bsa_fwd_kernel.cuh"
#include "bsa_fwd_qhead.h"
#include <c10/hip/HIPException.h>

namespace aiter::subblock_sparse {

void run_bsa_fwd_gfx936(const BsaFwdParams& params, hipStream_t stream) {
    using KernelTraits = gfx936::BsaFwdGfx936Traits<__hip_bfloat16>;
    const dim3 grid(static_cast<unsigned int>(params.num_q_blocks), static_cast<unsigned int>(params.num_heads), static_cast<unsigned int>(params.batch));
    const dim3 block(KernelTraits::kNThreads);

    auto launch = [&](auto sizes_tag, auto nums_tag, auto lse_tag) {
        constexpr bool HasBlockSizes = decltype(sizes_tag)::value;
        constexpr bool HasVariableBlockNums = decltype(nums_tag)::value;
        constexpr bool ReturnLSE = decltype(lse_tag)::value;
        auto kernel = gfx936::bsa_fwd_kernel_gfx936<KernelTraits, HasBlockSizes, HasVariableBlockNums, ReturnLSE>;
        if (params.seqlen_q < gfx936::kQheadMinSeqlen) {
            hipLaunchKernelGGL(kernel, grid, block, KernelTraits::kSmemBytes, stream, params);
            return;
        }
        const int64_t cohort = gfx936::qhead_cohort(
            kernel, KernelTraits::kNThreads, KernelTraits::kSmemBytes);
        if (cohort <= 0) {
            hipLaunchKernelGGL(kernel, grid, block, KernelTraits::kSmemBytes, stream, params);
            return;
        }
        const int64_t groups = std::max<int64_t>(1, params.num_q_blocks / cohort);
        const int64_t q_step = (params.num_q_blocks + groups - 1) / groups;
        for (int64_t batch = 0; batch < params.batch; ++batch) {
            for (int64_t head = 0; head < params.num_heads; ++head) {
                for (int64_t qb = 0; qb < params.num_q_blocks; qb += q_step) {
                    const int64_t blocks = std::min(q_step, params.num_q_blocks - qb);
                    const auto part = gfx936::qhead_slice(params, batch, head, qb, blocks);
                    const dim3 part_grid(static_cast<unsigned int>(blocks), 1, 1);
                    hipLaunchKernelGGL(kernel, part_grid, block, KernelTraits::kSmemBytes, stream, part);
                }
            }
        }
    };

    auto dispatch_lse = [&](auto sizes_tag, auto nums_tag) {
        if (params.lse_ptr != nullptr) {
            launch(sizes_tag, nums_tag, std::true_type{});
        } else {
            launch(sizes_tag, nums_tag, std::false_type{});
        }
    };

    auto dispatch_nums = [&](auto sizes_tag) {
        if (params.block_nums_ptr != nullptr) {
            dispatch_lse(sizes_tag, std::true_type{});
        } else {
            dispatch_lse(sizes_tag, std::false_type{});
        }
    };

    if (params.block_sizes_ptr != nullptr) {
        dispatch_nums(std::true_type{});
    } else {
        dispatch_nums(std::false_type{});
    }
    AITER_HIP_KERNEL_LAUNCH_CHECK();
}
}

#endif // __gfx936__ || !__HIP_DEVICE_COMPILE__
