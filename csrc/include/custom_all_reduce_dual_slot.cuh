// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// Included inside namespace aiter, after the shared CAR epilogue helpers.
#pragma once

constexpr int kDualSlotMaxBlocks = 128;
constexpr uint32_t kDualSlotDefaultPollLimit = 1073741824u;

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_HCU__) || defined(USE_ROCM)
constexpr int kDualSlotWaveSize = 64;
#else
constexpr int kDualSlotWaveSize = 32;
#endif

struct alignas(128) DualSlotSignal
{
    alignas(128) uint32_t start[kDualSlotMaxBlocks][2];
    alignas(128) uint32_t generation[kDualSlotMaxBlocks];
    alignas(128) uint32_t fail_flag;
};
static_assert(alignof(DualSlotSignal) == 128);

struct DualSlotPeers
{
    DualSlotSignal* signal[2];
    uint4* stage[2];
    size_t slot_packs;
    int epoch_width;
};

inline size_t dual_slot_scratch_bytes(int world_size)
{
    return world_size == 2 ? sizeof(DualSlotSignal) : 0;
}

#if defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_HCU__) || defined(USE_ROCM))
template <int Control, int RowMask = 15>
DINLINE float dual_slot_dpp(float value)
{
    const int bits = __float_as_int(value);
    return __int_as_float(__builtin_amdgcn_update_dpp(bits, bits, Control, RowMask, 15, true));
}

DINLINE void dual_slot_publish_wave_sum(float* partials, float value, int lane, int wid)
{
    value += dual_slot_dpp<280>(value);
    value += dual_slot_dpp<276>(value);
    value += dual_slot_dpp<274>(value);
    value += dual_slot_dpp<273>(value);
    value += dual_slot_dpp<322, 10>(value);
    value += dual_slot_dpp<323>(value);
    if(lane == kDualSlotWaveSize - 1)
        partials[wid] = value;
}

DINLINE void dual_slot_publish_wave_max(float* partials, float value, int lane, int wid)
{
    value = fmaxf(value, dual_slot_dpp<280>(value));
    value = fmaxf(value, dual_slot_dpp<276>(value));
    value = fmaxf(value, dual_slot_dpp<274>(value));
    value = fmaxf(value, dual_slot_dpp<273>(value));
    value = fmaxf(value, dual_slot_dpp<322, 10>(value));
    value = fmaxf(value, dual_slot_dpp<323>(value));
    if(lane == kDualSlotWaveSize - 1)
        partials[wid] = value;
}

template <bool Maximum>
DINLINE float dual_slot_reduce_partials(const float* partials, int lane, int num_waves)
{
    float value = (lane < num_waves) ? partials[lane] : 0.f;
#pragma unroll
    for(int step = 8; step > 0; step >>= 1)
    {
        const float peer = __shfl_xor(value, step, kDualSlotWaveSize);
        if constexpr(Maximum)
            value = fmaxf(value, peer);
        else
            value += peer;
    }
    return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(value), 0));
}
#else
DINLINE void dual_slot_publish_wave_sum(float* partials, float value, int lane, int wid)
{
#pragma unroll
    for(int mask = kDualSlotWaveSize / 2; mask > 0; mask >>= 1)
        value += __shfl_xor(value, mask, kDualSlotWaveSize);
    if(lane == 0)
        partials[wid] = value;
}

DINLINE void dual_slot_publish_wave_max(float* partials, float value, int lane, int wid)
{
#pragma unroll
    for(int mask = kDualSlotWaveSize / 2; mask > 0; mask >>= 1)
        value = fmaxf(value, __shfl_xor(value, mask, kDualSlotWaveSize));
    if(lane == 0)
        partials[wid] = value;
}

template <bool Maximum>
DINLINE float dual_slot_reduce_partials(const float* partials, int lane, int num_waves)
{
    float value = (lane < num_waves) ? partials[lane] : 0.f;
#pragma unroll
    for(int step = 16; step > 0; step >>= 1)
    {
        const float peer = __shfl_xor(value, step, kDualSlotWaveSize);
        if constexpr(Maximum)
            value = fmaxf(value, peer);
        else
            value += peer;
    }
    return __shfl(value, 0, kDualSlotWaveSize);
}
#endif

template <bool SingleIdlePass = false>
DINLINE bool dual_slot_publish(const DualSlotPeers& peers,
                               int rank,
                               uint32_t gen,
                               uint32_t poll_limit,
                               bool trap_on_timeout)
{
    const unsigned slot = gen & 1u;
    const unsigned epoch_width = static_cast<unsigned>(peers.epoch_width);
    DualSlotSignal* __restrict__ self_sig = peers.signal[rank];
    if(gridDim.x < epoch_width)
    {
        if constexpr(SingleIdlePass)
        {
            const unsigned idle = gridDim.x + blockIdx.x + threadIdx.x * gridDim.x;
            if(idle < epoch_width)
            {
                __atomic_store_n(&self_sig->generation[idle], gen, __ATOMIC_RELAXED);
                __atomic_store_n(&self_sig->start[idle][slot], gen, __ATOMIC_RELAXED);
            }
        }
        else
        {
            const unsigned stride = gridDim.x * blockDim.x;
            for(unsigned idle = gridDim.x + blockIdx.x + threadIdx.x * gridDim.x;
                idle < epoch_width;
                idle += stride)
            {
                __atomic_store_n(&self_sig->generation[idle], gen, __ATOMIC_RELAXED);
                __atomic_store_n(&self_sig->start[idle][slot], gen, __ATOMIC_RELAXED);
            }
        }
    }
    __threadfence_system();
    __syncthreads();
    __shared__ uint32_t s_timed_out;
    if(threadIdx.x == 0)
    {
        const int b = static_cast<int>(blockIdx.x);
        uint32_t* __restrict__ self_start = &self_sig->start[b][slot];
        uint32_t timed_out = 0u;
        s_timed_out = 0u;
        __atomic_store_n(&peers.signal[1 - rank]->start[b][slot], gen, __ATOMIC_RELEASE);
        uint32_t polls = 0u;
        while(__atomic_load_n(self_start, __ATOMIC_ACQUIRE) != gen)
        {
            if(++polls >= poll_limit)
            {
                __atomic_store_n(&self_sig->fail_flag, 1u, __ATOMIC_RELEASE);
                __threadfence_system();
                if(trap_on_timeout)
                    __builtin_trap();
                s_timed_out = 1u;
                timed_out = 1u;
                break;
            }
#if defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_HCU__) || defined(USE_ROCM))
            if((polls & 1023u) == 0u)
                __builtin_amdgcn_s_sleep(1);
#endif
        }
        if(!timed_out)
        {
            __atomic_store_n(&self_sig->generation[b], gen, __ATOMIC_RELAXED);
        }
    }
    __syncthreads();
    return s_timed_out == 0u;
}

constexpr int kDualSlotFixedHidden = 5120;
constexpr int kDualSlotFixedPacks = kDualSlotFixedHidden / 8;

template <typename T, typename OutT, bool GEMMA_NORM, int FixedPacks = 0>
__global__ void __launch_bounds__(FixedPacks == 0 ? 1024 : FixedPacks)
fused_ar_rms_dual_slot_kernel(DualSlotPeers peers,
                              int rank,
                              const T* __restrict__ input,
                              const T* __restrict__ residual_inp,
                              T* __restrict__ residual_out,
                              OutT* __restrict__ output,
                              const T* __restrict__ weight,
                              float* __restrict__ scale_out,
                              int m,
                              int hidden_dim,
                              float eps,
                              T* __restrict__ bf16_output,
                              uint32_t poll_limit,
                              bool trap_on_timeout)
{
    constexpr int pack_size = 16 / sizeof(T);
    using P = opus::vector_t<T, pack_size>;
    using A = opus::vector_t<opus::fp32_t, pack_size>;

    static_assert(FixedPacks % kDualSlotWaveSize == 0);
    const int n_packs = FixedPacks == 0 ? hidden_dim / pack_size : FixedPacks;
    const int width = FixedPacks == 0 ? hidden_dim : FixedPacks * pack_size;
    const bool active = FixedPacks != 0 || static_cast<int>(threadIdx.x) < n_packs;
    const int col_offset = static_cast<int>(threadIdx.x) * pack_size;

    uint32_t gen =
        1u + __atomic_load_n(&peers.signal[rank]->generation[blockIdx.x], __ATOMIC_RELAXED);
    if(gen == 0u)
        gen = 1u;
    const size_t slot_offset = static_cast<size_t>(gen & 1u) * peers.slot_packs;
    P* __restrict__ local_stage = reinterpret_cast<P*>(peers.stage[rank] + slot_offset);
    const P* __restrict__ remote_stage =
        reinterpret_cast<const P*>(peers.stage[1 - rank] + slot_offset);
    const P* __restrict__ inp_packs = reinterpret_cast<const P*>(input);

    P first_own{};
    if(active)
    {
        const size_t first_pack_idx =
            static_cast<size_t>(blockIdx.x) * static_cast<size_t>(n_packs) +
            static_cast<size_t>(threadIdx.x);
        first_own = inp_packs[first_pack_idx];
        local_stage[first_pack_idx] = first_own;
        for(int row = static_cast<int>(blockIdx.x) + static_cast<int>(gridDim.x); row < m;
            row += static_cast<int>(gridDim.x))
        {
            const size_t pack_idx = static_cast<size_t>(row) * static_cast<size_t>(n_packs) +
                                    static_cast<size_t>(threadIdx.x);
            local_stage[pack_idx] = inp_packs[pack_idx];
        }
    }

    // Do not issue weight/residual loads before publish: __threadfence_system()
    // waits for all pending global loads (vmcnt(0)) before releasing start.
    if(!dual_slot_publish<FixedPacks >= kDualSlotMaxBlocks>(
           peers, rank, gen, poll_limit, trap_on_timeout))
        return;

    P weight_p{};
    if(active)
        weight_p = *reinterpret_cast<const P*>(weight + col_offset);

    const int lane = static_cast<int>(threadIdx.x) & (kDualSlotWaveSize - 1);
    const int wid = static_cast<int>(threadIdx.x) / kDualSlotWaveSize;
    constexpr int fixed_waves = FixedPacks / kDualSlotWaveSize;
    const int num_waves = FixedPacks == 0 ? static_cast<int>(blockDim.x) / kDualSlotWaveSize
                                        : fixed_waves;
    const float inv_hidden = 1.0f / static_cast<float>(width);

    __shared__ float s_sums[FixedPacks == 0 ? 32 : fixed_waves];
    __shared__ float s_maxs[FixedPacks == 0 ? 32 : fixed_waves];

    for(int row = static_cast<int>(blockIdx.x); row < m; row += static_cast<int>(gridDim.x))
    {
        const size_t pack_idx = static_cast<size_t>(row) * static_cast<size_t>(n_packs) +
                                static_cast<size_t>(threadIdx.x);
        const size_t elem_idx = static_cast<size_t>(row) * static_cast<size_t>(width) +
                                static_cast<size_t>(col_offset);

        A acc{};
        A weighted{};
        float local_sq = 0.f;
        float local_max = 0.f;

        if(active)
        {
            const bool is_first = (row == static_cast<int>(blockIdx.x));
            const P own = is_first ? first_own : inp_packs[pack_idx];
            const P peer = remote_stage[pack_idx];
            const P res = *reinterpret_cast<const P*>(residual_inp + elem_idx);
            // Keep deterministic rank order matching the 1-stage fused path.
            const P& first = (rank == 0) ? own : peer;
            const P& second = (rank == 0) ? peer : own;
            P res_vec;
#pragma unroll
            for(int v = 0; v < pack_size; ++v)
            {
                const float reduced =
                    upcast_s(downcast_s<T>(upcast_s(first[v]) + upcast_s(second[v])));
                const float sum = reduced + upcast_s(res[v]);
                acc[v] = sum;
                res_vec[v] = downcast_s<T>(sum);
                local_sq += sum * sum;
                if constexpr(std::is_same_v<OutT, int8_t>)
                {
                    float wv = upcast_s(weight_p[v]);
                    if constexpr(GEMMA_NORM)
                        wv += 1.0f;
                    const float prod = sum * wv;
                    weighted[v] = prod;
                    local_max = fmaxf(local_max, fabsf(prod));
                }
            }
            *reinterpret_cast<P*>(residual_out + elem_idx) = res_vec;
        }

        if constexpr(std::is_same_v<T, OutT>)
        {
            dual_slot_publish_wave_sum(s_sums, local_sq, lane, wid);
            __syncthreads();
            const float total_sq = dual_slot_reduce_partials<false>(s_sums, lane, num_waves);
            const float rms_scale = rsqrtf(total_sq * inv_hidden + eps);
            if(active)
            {
                P out_pack;
#pragma unroll
                for(int v = 0; v < pack_size; ++v)
                {
                    float wv = upcast_s(weight_p[v]);
                    if constexpr(GEMMA_NORM)
                        wv += 1.0f;
                    out_pack[v] = downcast_s<T>(acc[v] * rms_scale * wv);
                }
                *reinterpret_cast<P*>(output + elem_idx) = out_pack;
            }
        }
        else
        {
            // Single-barrier fused DPP variance + weighted absmax reduction for INT8.
            dual_slot_publish_wave_sum(s_sums, local_sq, lane, wid);
            dual_slot_publish_wave_max(s_maxs, local_max, lane, wid);
            __syncthreads();
            const float total_sq = dual_slot_reduce_partials<false>(s_sums, lane, num_waves);
            const float total_max = dual_slot_reduce_partials<true>(s_maxs, lane, num_waves);
            const float rms_scale = rsqrtf(total_sq * inv_hidden + eps);
            const float amax = isnan(rms_scale) ? 0.f : (total_max * rms_scale);
            const float scale = (amax == 0.f) ? 1.f : (amax / 127.f);
            if(threadIdx.x == 0)
                scale_out[row] = scale;

            if(active)
            {
                const bool fast_finite = isfinite(amax) && amax > 0.f;
                if(bf16_output != nullptr)
                {
                    P bf16_pack;
#pragma unroll
                    for(int v = 0; v < pack_size; ++v)
                        bf16_pack[v] = downcast_s<T>(weighted[v] * rms_scale);
                    *reinterpret_cast<P*>(bf16_output + elem_idx) = bf16_pack;
                }
                opus::vector_t<int8_t, pack_size> q_pack;
                if(fast_finite)
                {
                    const float q_mul = 127.f / total_max;
#pragma unroll
                    for(int v = 0; v < pack_size; ++v)
                    {
                        const float val = weighted[v];
                        if(isnan(val))
                            q_pack[v] = 0;
                        else
                            q_pack[v] = static_cast<int8_t>(
                                fminf(fmaxf(nearbyintf(val * q_mul), -127.f), 127.f));
                    }
                }
                else
                {
                    A normed;
#pragma unroll
                    for(int v = 0; v < pack_size; ++v)
                        normed[v] = weighted[v] * rms_scale;
                    q_pack = packQuantInt8<pack_size>(normed, scale);
                }
                *reinterpret_cast<opus::vector_t<int8_t, pack_size>*>(output + elem_idx) = q_pack;
            }
        }

        if(row + static_cast<int>(gridDim.x) < m)
            __syncthreads();
    }
}
