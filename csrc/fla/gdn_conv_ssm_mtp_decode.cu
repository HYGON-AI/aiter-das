// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
//
// Pure-HIP Non-Temporal float4 Fused GDN MTP Decode:
//   Stage 1: Q/K causal_conv1d_update + SiLU + L2Norm*scale
//   Stage 2: V causal_conv1d_update + SSM recurrence (non-temporal float4 SSM state load/store
//            to bypass L1/L2 and prevent 105-168 MB FP32 SSM state from thrashing gfx936 8 MB L2)
//   Stage 3: In-place L2-hot RMSNormGated

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cmath>

namespace {

constexpr int kDimK = 128;
constexpr int kDimV = 128;
constexpr int kConvWidth = 4;
constexpr int kMaxMtpTokens = 8;
constexpr int kDtBiasNone = -1;
constexpr int kDtBiasFloat32 = 0;
constexpr int kDtBiasBFloat16 = 1;
constexpr int kDtBiasFloat16 = 2;

struct alignas(8) bf16x4 {
    uint16_t v[4];
};

struct ConvSsmMtpStrides {
    int64_t raw_qkv_row;
    int64_t conv_slot;
    int64_t conv_dim;
    int64_t conv_tok;
    int64_t conv_w_dim;
    int64_t conv_w_width;
    int64_t a_row;
    int64_t b_row;
    int64_t gate_row;
    int64_t ssm_slot;
};

__device__ __forceinline__ float bf16_bits_to_float(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint16_t float_to_bf16_bits_rne(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

__device__ __forceinline__ float fp16_bits_to_float(uint16_t bits) {
    __half h;
    *reinterpret_cast<uint16_t*>(&h) = bits;
    return __half2float(h);
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float exact_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float fast_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(__expf(x));
}

__device__ __forceinline__ float subwave32_reduce_sum(float val) {
    val += __shfl_down(val, 16, 32);
    val += __shfl_down(val, 8, 32);
    val += __shfl_down(val, 4, 32);
    val += __shfl_down(val, 2, 32);
    val += __shfl_down(val, 1, 32);
    return val;
}

__device__ __forceinline__ float subwave32_allreduce_sum(float val) {
    val += __shfl_xor(val, 16, 32);
    val += __shfl_xor(val, 8, 32);
    val += __shfl_xor(val, 4, 32);
    val += __shfl_xor(val, 2, 32);
    val += __shfl_xor(val, 1, 32);
    return val;
}

__device__ __forceinline__ float wave64_allreduce_sum(float val) {
    val += __shfl_xor(val, 32, 64);
    val += __shfl_xor(val, 16, 64);
    val += __shfl_xor(val, 8, 64);
    val += __shfl_xor(val, 4, 64);
    val += __shfl_xor(val, 2, 64);
    val += __shfl_xor(val, 1, 64);
    return val;
}

using floatx4 = float __attribute__((ext_vector_type(4)));

template <typename StateT>
__device__ __forceinline__ float4 load_state4(const StateT* ptr);

template <>
__device__ __forceinline__ float4 load_state4<float>(const float* ptr) {
    floatx4 v = __builtin_nontemporal_load(reinterpret_cast<const floatx4*>(ptr));
    return make_float4(v[0], v[1], v[2], v[3]);
}

template <>
__device__ __forceinline__ float4 load_state4<uint16_t>(const uint16_t* ptr) {
    bf16x4 raw = *reinterpret_cast<const bf16x4*>(ptr);
    return make_float4(
        bf16_bits_to_float(raw.v[0]),
        bf16_bits_to_float(raw.v[1]),
        bf16_bits_to_float(raw.v[2]),
        bf16_bits_to_float(raw.v[3]));
}

template <typename StateT>
__device__ __forceinline__ void store_state4(StateT* ptr, float4 val);

template <>
__device__ __forceinline__ void store_state4<float>(float* ptr, float4 val) {
    floatx4 v = {val.x, val.y, val.z, val.w};
    __builtin_nontemporal_store(v, reinterpret_cast<floatx4*>(ptr));
}

template <>
__device__ __forceinline__ void store_state4<uint16_t>(uint16_t* ptr, float4 val) {
    bf16x4 raw;
    raw.v[0] = float_to_bf16_bits_rne(val.x);
    raw.v[1] = float_to_bf16_bits_rne(val.y);
    raw.v[2] = float_to_bf16_bits_rne(val.z);
    raw.v[3] = float_to_bf16_bits_rne(val.w);
    *reinterpret_cast<bf16x4*>(ptr) = raw;
}

__device__ __forceinline__ float load_dt_bias(const void* dt_bias, int head, int dt_bias_type) {
    if (dt_bias == nullptr || dt_bias_type == kDtBiasNone) {
        return 0.0f;
    }
    if (dt_bias_type == kDtBiasBFloat16) {
        return bf16_bits_to_float(static_cast<const uint16_t*>(dt_bias)[head]);
    }
    if (dt_bias_type == kDtBiasFloat16) {
        return fp16_bits_to_float(static_cast<const uint16_t*>(dt_bias)[head]);
    }
    return static_cast<const float*>(dt_bias)[head];
}

struct MtpReqInfo {
    int bos;
    int num_tokens;
    int accepted;
    int tok_off;
    int conv_slot;
    int source_slot;
    bool valid_range;
    bool valid;
};

__device__ __forceinline__ MtpReqInfo resolve_mtp_request(
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ num_accepted_tokens,
    int req,
    int L,
    int state_indices_width,
    int conv_state_len,
    int max_query_len,
    int num_conv_slots,
    int num_ssm_slots) {
    MtpReqInfo info{};
    const int bos = cu_seqlens[req];
    const int eos = cu_seqlens[req + 1];
    const int num_tokens = eos - bos;
    info.bos = bos;
    info.num_tokens = num_tokens;
    info.valid_range = (bos >= 0 && eos <= L && num_tokens > 0);
    if (!info.valid_range || num_tokens > max_query_len || num_tokens > kMaxMtpTokens) {
        info.valid = false;
        return info;
    }
    const int conv_slot = state_indices[req * state_indices_width];
    const int accepted = (num_accepted_tokens != nullptr) ? num_accepted_tokens[req] : 1;
    const int source_slot = (state_indices_width == 1)
        ? conv_slot
        : ((accepted > 0 && accepted <= state_indices_width)
               ? state_indices[req * state_indices_width + accepted - 1]
               : 0);
    const int tok_off = (accepted > 0) ? (accepted - 1) : 0;
    info.accepted = accepted;
    info.tok_off = tok_off;
    info.conv_slot = conv_slot;
    info.source_slot = source_slot;
    info.valid = (conv_slot > 0 && conv_slot < num_conv_slots) &&
                 (source_slot > 0 && source_slot < num_ssm_slots) &&
                 (accepted > 0 && tok_off + 2 < conv_state_len);
    return info;
}

template <bool HAS_BIAS, bool APPLY_SILU>
__launch_bounds__(128, 8)
__global__ void gdn_mtp_conv1d_qk_prep_kernel(
    const uint16_t* __restrict__ raw_qkv,
    uint16_t* __restrict__ conv_state,
    const uint16_t* __restrict__ conv_weight,
    const uint16_t* __restrict__ conv_bias,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ num_accepted_tokens,
    float* __restrict__ ws_q_norm,
    float* __restrict__ ws_k_norm,
    int L,
    int HK,
    int state_indices_width,
    int conv_state_len,
    int max_query_len,
    int num_conv_slots,
    int num_ssm_slots,
    float scale,
    ConvSsmMtpStrides strides) {
    const int head_slot = blockIdx.x;
    const int req = blockIdx.y;
    const int c_local = threadIdx.x;
    const int wave_id = c_local >> 6;
    const int lane = c_local & 63;

    const int is_k = (head_slot >= HK) ? 1 : 0;
    const int hk = is_k ? (head_slot - HK) : head_slot;
    const int ch = head_slot * kDimK + c_local;

    const MtpReqInfo info = resolve_mtp_request(
        state_indices, cu_seqlens, num_accepted_tokens,
        req, L, state_indices_width, conv_state_len, max_query_len,
        num_conv_slots, num_ssm_slots);
    if (!info.valid) {
        return;
    }

    const int bos = info.bos;
    const int num_tokens = info.num_tokens;
    const int tok_off = info.tok_off;

    uint16_t* cs_base = conv_state
        + static_cast<int64_t>(info.conv_slot) * strides.conv_slot
        + static_cast<int64_t>(ch) * strides.conv_dim;

    uint16_t buf_bits[3 + kMaxMtpTokens];
    buf_bits[0] = cs_base[static_cast<int64_t>(tok_off + 0) * strides.conv_tok];
    buf_bits[1] = cs_base[static_cast<int64_t>(tok_off + 1) * strides.conv_tok];
    buf_bits[2] = cs_base[static_cast<int64_t>(tok_off + 2) * strides.conv_tok];
    float col0 = bf16_bits_to_float(buf_bits[0]);
    float col1 = bf16_bits_to_float(buf_bits[1]);
    float col2 = bf16_bits_to_float(buf_bits[2]);

    for (int t = 0; t < num_tokens; ++t) {
        buf_bits[3 + t] = raw_qkv[static_cast<int64_t>(bos + t) * strides.raw_qkv_row + ch];
    }

    const int total_buf = 3 + num_tokens;
    const int write_len = (2 + num_tokens <= conv_state_len) ? (2 + num_tokens) : conv_state_len;
    const int buf_start = total_buf - write_len;
    for (int i = 0; i < write_len; ++i) {
        cs_base[static_cast<int64_t>(i) * strides.conv_tok] = buf_bits[buf_start + i];
    }

    const int64_t w_base = static_cast<int64_t>(ch) * strides.conv_w_dim;
    const float w0 = bf16_bits_to_float(conv_weight[w_base + 0 * strides.conv_w_width]);
    const float w1 = bf16_bits_to_float(conv_weight[w_base + 1 * strides.conv_w_width]);
    const float w2 = bf16_bits_to_float(conv_weight[w_base + 2 * strides.conv_w_width]);
    const float w3 = bf16_bits_to_float(conv_weight[w_base + 3 * strides.conv_w_width]);
    const float bias_val = HAS_BIAS ? bf16_bits_to_float(conv_bias[ch]) : 0.0f;

    __shared__ float s_wave_sq[2];
    const float out_scale = is_k ? 1.0f : scale;
    float* dst_base = is_k ? ws_k_norm : ws_q_norm;

    for (int t = 0; t < num_tokens; ++t) {
        const float xt = bf16_bits_to_float(buf_bits[3 + t]);
        float acc = bias_val + col0 * w0 + col1 * w1 + col2 * w2 + xt * w3;
        col0 = col1;
        col1 = col2;
        col2 = xt;
        if constexpr (APPLY_SILU) {
            acc = exact_silu(acc);
        }
        const float y = bf16_bits_to_float(float_to_bf16_bits_rne(acc));
        float wsq = wave64_allreduce_sum(y * y);
        if (lane == 0) {
            s_wave_sq[wave_id] = wsq;
        }
        __syncthreads();
        const float total_sq = s_wave_sq[0] + s_wave_sq[1];
        const float norm_v = y * rsqrtf(total_sq + 1.0e-6f) * out_scale;
        dst_base[(static_cast<int64_t>(bos + t) * HK + hk) * kDimK + c_local] = norm_v;
        __syncthreads();
    }
}

template <typename StateT, int ValueHeadsPerKeyHead, bool HAS_BIAS, bool APPLY_SILU>
__launch_bounds__(256, 4)
__global__ void gdn_mtp_conv1d_v_ssm_v32_nt_kernel(
    const uint16_t* __restrict__ raw_qkv,
    uint16_t* __restrict__ conv_state,
    const uint16_t* __restrict__ conv_weight,
    const uint16_t* __restrict__ conv_bias,
    const float* __restrict__ ws_q_norm,
    const float* __restrict__ ws_k_norm,
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    const float* __restrict__ a_log,
    const void* __restrict__ dt_bias,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ num_accepted_tokens,
    StateT* __restrict__ ssm_state,
    uint16_t* __restrict__ out,
    int L,
    int HK,
    int HV,
    int state_indices_width,
    int conv_state_len,
    int max_query_len,
    int num_conv_slots,
    int num_ssm_slots,
    int dt_bias_type,
    ConvSsmMtpStrides strides) {
    constexpr int kChunkV = 32;
    constexpr int kRowsPerSubWarp = 4;

    const int v_tile = blockIdx.x;
    const int value_head = blockIdx.y;
    const int req = blockIdx.z;
    const int v_tile_base = v_tile * kChunkV;

    const int tid = threadIdx.x;
    const int sub_warp = tid >> 5;
    const int sub_lane = tid & 31;

    const MtpReqInfo info = resolve_mtp_request(
        state_indices, cu_seqlens, num_accepted_tokens,
        req, L, state_indices_width, conv_state_len, max_query_len,
        num_conv_slots, num_ssm_slots);
    if (!info.valid) {
        if (info.valid_range) {
            for (int t = sub_warp; t < info.num_tokens; t += 8) {
                const int token = info.bos + t;
                const int64_t out_offset =
                    (static_cast<int64_t>(token) * HV + value_head) * kDimV + v_tile_base + sub_lane;
                out[out_offset] = 0;
            }
        }
        return;
    }

    const int bos = info.bos;
    const int num_tokens = info.num_tokens;
    const int tok_off = info.tok_off;
    const int conv_slot = info.conv_slot;
    const int source_slot = info.source_slot;

    const int key_head = value_head / ValueHeadsPerKeyHead;

    __shared__ float shared_q[kMaxMtpTokens][kDimK];
    __shared__ float shared_k[kMaxMtpTokens][kDimK];
    __shared__ uint16_t shared_v[kMaxMtpTokens][kChunkV];
    __shared__ float shared_decay[kMaxMtpTokens];
    __shared__ float shared_beta[kMaxMtpTokens];

    if (sub_warp < num_tokens) {
        const int t = sub_warp;
        const int token = bos + t;
        const int k_base = sub_lane * 4;
        const int64_t qk_off = (static_cast<int64_t>(token) * HK + key_head) * kDimK + k_base;
        *reinterpret_cast<float4*>(&shared_q[t][k_base]) =
            *reinterpret_cast<const float4*>(ws_q_norm + qk_off);
        *reinterpret_cast<float4*>(&shared_k[t][k_base]) =
            *reinterpret_cast<const float4*>(ws_k_norm + qk_off);

        if (sub_lane == 0) {
            const float a_val = bf16_bits_to_float(a[static_cast<int64_t>(token) * strides.a_row + value_head]);
            const float b_val = bf16_bits_to_float(b[static_cast<int64_t>(token) * strides.b_row + value_head]);
            const float g = -__expf(a_log[value_head]) *
                            fast_softplus(a_val + load_dt_bias(dt_bias, value_head, dt_bias_type));
            shared_decay[t] = __expf(g);
            shared_beta[t] = fast_sigmoid(b_val);
        }
    }

    const int v_conv_subwarp = (num_tokens < 8) ? 7 : 0;
    if (sub_warp == v_conv_subwarp) {
        const int ch = 2 * HK * kDimK + value_head * kDimV + v_tile_base + sub_lane;

        uint16_t* cs_base = conv_state
            + static_cast<int64_t>(conv_slot) * strides.conv_slot
            + static_cast<int64_t>(ch) * strides.conv_dim;

        uint16_t buf_bits[3 + kMaxMtpTokens];
        buf_bits[0] = cs_base[static_cast<int64_t>(tok_off + 0) * strides.conv_tok];
        buf_bits[1] = cs_base[static_cast<int64_t>(tok_off + 1) * strides.conv_tok];
        buf_bits[2] = cs_base[static_cast<int64_t>(tok_off + 2) * strides.conv_tok];
        float col0 = bf16_bits_to_float(buf_bits[0]);
        float col1 = bf16_bits_to_float(buf_bits[1]);
        float col2 = bf16_bits_to_float(buf_bits[2]);

        for (int t = 0; t < num_tokens; ++t) {
            buf_bits[3 + t] = raw_qkv[static_cast<int64_t>(bos + t) * strides.raw_qkv_row + ch];
        }

        const int total_buf = 3 + num_tokens;
        const int write_len = (2 + num_tokens <= conv_state_len) ? (2 + num_tokens) : conv_state_len;
        const int buf_start = total_buf - write_len;
        for (int i = 0; i < write_len; ++i) {
            cs_base[static_cast<int64_t>(i) * strides.conv_tok] = buf_bits[buf_start + i];
        }

        const int64_t w_base = static_cast<int64_t>(ch) * strides.conv_w_dim;
        const float w0 = bf16_bits_to_float(conv_weight[w_base + 0 * strides.conv_w_width]);
        const float w1 = bf16_bits_to_float(conv_weight[w_base + 1 * strides.conv_w_width]);
        const float w2 = bf16_bits_to_float(conv_weight[w_base + 2 * strides.conv_w_width]);
        const float w3 = bf16_bits_to_float(conv_weight[w_base + 3 * strides.conv_w_width]);
        const float bias_val = HAS_BIAS ? bf16_bits_to_float(conv_bias[ch]) : 0.0f;

        for (int t = 0; t < num_tokens; ++t) {
            const float xt = bf16_bits_to_float(buf_bits[3 + t]);
            float acc = bias_val + col0 * w0 + col1 * w1 + col2 * w2 + xt * w3;
            col0 = col1;
            col1 = col2;
            col2 = xt;
            if constexpr (APPLY_SILU) {
                acc = exact_silu(acc);
            }
            shared_v[t][sub_lane] = float_to_bf16_bits_rne(acc);
        }
    }
    __syncthreads();

    const int k_base = sub_lane * 4;
    const int v_local_base = sub_warp * kRowsPerSubWarp;
    const int v_base = v_tile_base + v_local_base;
    const StateT* source_state =
        ssm_state + static_cast<int64_t>(source_slot) * strides.ssm_slot +
        static_cast<int64_t>(value_head) * (kDimV * kDimK);

    float4 h[kRowsPerSubWarp];
    #pragma unroll
    for (int r = 0; r < kRowsPerSubWarp; ++r) {
        h[r] = load_state4<StateT>(source_state + static_cast<int64_t>(v_base + r) * kDimK + k_base);
    }

    for (int t = 0; t < num_tokens; ++t) {
        const float4 q4 = *reinterpret_cast<const float4*>(&shared_q[t][k_base]);
        const float4 k4 = *reinterpret_cast<const float4*>(&shared_k[t][k_base]);
        const float decay = shared_decay[t];
        const float beta = shared_beta[t];

        const int dest_slot = (state_indices_width == 1)
            ? conv_slot
            : ((t < state_indices_width) ? state_indices[req * state_indices_width + t] : 0);
        const bool should_store =
            (dest_slot > 0 && dest_slot < num_ssm_slots) &&
            (state_indices_width > 1 || t == num_tokens - 1);
        StateT* dest_state = should_store
            ? (ssm_state + static_cast<int64_t>(dest_slot) * strides.ssm_slot +
               static_cast<int64_t>(value_head) * (kDimV * kDimK))
            : nullptr;

        float dot_hk[kRowsPerSubWarp];
        #pragma unroll
        for (int r = 0; r < kRowsPerSubWarp; ++r) {
            h[r].x *= decay;
            h[r].y *= decay;
            h[r].z *= decay;
            h[r].w *= decay;
            float d = (h[r].x * k4.x + h[r].z * k4.z) + (h[r].y * k4.y + h[r].w * k4.w);
            dot_hk[r] = subwave32_allreduce_sum(d);
        }

        #pragma unroll
        for (int r = 0; r < kRowsPerSubWarp; ++r) {
            const float v_val = bf16_bits_to_float(shared_v[t][v_local_base + r]);
            const float delta = (v_val - dot_hk[r]) * beta;
            h[r].x += delta * k4.x;
            h[r].y += delta * k4.y;
            h[r].z += delta * k4.z;
            h[r].w += delta * k4.w;
        }

        if (dest_state != nullptr) {
            #pragma unroll
            for (int r = 0; r < kRowsPerSubWarp; ++r) {
                store_state4<StateT>(dest_state + static_cast<int64_t>(v_base + r) * kDimK + k_base, h[r]);
            }
        }

        bf16x4 out4;
        #pragma unroll
        for (int r = 0; r < kRowsPerSubWarp; ++r) {
            float dq = (h[r].x * q4.x + h[r].z * q4.z) + (h[r].y * q4.y + h[r].w * q4.w);
            dq = subwave32_reduce_sum(dq);
            out4.v[r] = float_to_bf16_bits_rne(dq);
        }
        if (sub_lane == 0) {
            const int64_t out_off =
                (static_cast<int64_t>(bos + t) * HV + value_head) * kDimV + v_base;
            *reinterpret_cast<bf16x4*>(out + out_off) = out4;
        }
    }
}

template <bool SigmoidGate>
__launch_bounds__(256, 4)
__global__ void gdn_mtp_rmsnorm_gated_inplace_kernel(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ output_gate,
    const void* __restrict__ norm_weight,
    int total_rows,
    int HV,
    int64_t gate_row_stride,
    bool norm_weight_is_bf16,
    float norm_eps) {
    const int tid = threadIdx.x;
    const int sub_warp = tid >> 5;
    const int sub_lane = tid & 31;
    const int row = blockIdx.x * 8 + sub_warp;
    if (row >= total_rows) {
        return;
    }

    const int token = row / HV;
    const int hv = row % HV;
    const int v_off = sub_lane * 4;
    const int64_t out_base = static_cast<int64_t>(row) * kDimV + v_off;

    const bf16x4 y_raw = *reinterpret_cast<const bf16x4*>(out + out_base);
    float yv[4];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        yv[i] = bf16_bits_to_float(y_raw.v[i]);
        sum_sq += yv[i] * yv[i];
    }
    sum_sq = subwave32_allreduce_sum(sum_sq);

    if (sum_sq == 0.0f) {
        bf16x4 z = {{0, 0, 0, 0}};
        *reinterpret_cast<bf16x4*>(out + out_base) = z;
        return;
    }

    const float rstd = rsqrtf(sum_sq * (1.0f / static_cast<float>(kDimV)) + norm_eps);
    const int64_t gate_base =
        static_cast<int64_t>(token) * gate_row_stride + static_cast<int64_t>(hv) * kDimV + v_off;
    const bf16x4 g_raw = *reinterpret_cast<const bf16x4*>(output_gate + gate_base);

    bf16x4 out_pack;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float g_in = bf16_bits_to_float(g_raw.v[i]);
        const float gate = SigmoidGate ? fast_sigmoid(g_in) : exact_silu(g_in);
        const float nw = norm_weight_is_bf16
            ? bf16_bits_to_float(static_cast<const uint16_t*>(norm_weight)[v_off + i])
            : static_cast<const float*>(norm_weight)[v_off + i];
        out_pack.v[i] = float_to_bf16_bits_rne(yv[i] * rstd * nw * gate);
    }
    *reinterpret_cast<bf16x4*>(out + out_base) = out_pack;
}

}  // namespace

extern "C" {

int gdn_conv_ssm_mtp_nt_launch(
    const void* raw_qkv_ptr,
    void* conv_state_ptr,
    const void* conv_weight_ptr,
    const void* conv_bias_ptr,
    const void* a_ptr,
    const void* b_ptr,
    const void* a_log_ptr,
    const void* dt_bias_ptr,
    const void* state_indices_ptr,
    const void* cu_seqlens_ptr,
    const void* num_accepted_ptr,
    void* ssm_state_ptr,
    const void* output_gate_ptr,
    const void* norm_weight_ptr,
    void* ws_q_norm_ptr,
    void* ws_k_norm_ptr,
    void* out_ptr,
    int num_requests,
    int L,
    int HK,
    int HV,
    int sidx_w,
    int conv_state_len,
    int mql,
    int num_conv_slots,
    int num_ssm_slots,
    int has_bias,
    int apply_silu,
    int ssm_is_fp32,
    int dt_bias_type,
    int nw_is_bf16,
    int use_sigmoid,
    float scale,
    float norm_eps,
    int64_t raw_qkv_row,
    int64_t conv_slot,
    int64_t conv_dim,
    int64_t conv_tok,
    int64_t conv_w_dim,
    int64_t conv_w_width,
    int64_t a_row,
    int64_t b_row,
    int64_t gate_row,
    int64_t ssm_slot,
    void* stream_ptr) {
    if (num_requests <= 0 || L <= 0) return 0;
    if (HK <= 0 || HV <= 0 || HV % HK != 0) return -1;
    const int ratio = HV / HK;
    if (ratio != 1 && ratio != 2 && ratio != 3 && ratio != 4 && ratio != 8) return -1;
    if (mql < 1 || mql > kMaxMtpTokens || conv_state_len < (kConvWidth - 1)) return -2;

    const ConvSsmMtpStrides strides{
        raw_qkv_row, conv_slot, conv_dim, conv_tok,
        conv_w_dim, conv_w_width, a_row, b_row, gate_row, ssm_slot,
    };

    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    const uint16_t* qkv_p = reinterpret_cast<const uint16_t*>(raw_qkv_ptr);
    uint16_t* cs_p = reinterpret_cast<uint16_t*>(conv_state_ptr);
    const uint16_t* cw_p = reinterpret_cast<const uint16_t*>(conv_weight_ptr);
    const uint16_t* bias_p = reinterpret_cast<const uint16_t*>(conv_bias_ptr);
    const uint16_t* a_p = reinterpret_cast<const uint16_t*>(a_ptr);
    const uint16_t* b_p = reinterpret_cast<const uint16_t*>(b_ptr);
    const float* alog_p = reinterpret_cast<const float*>(a_log_ptr);
    const int32_t* sidx_p = reinterpret_cast<const int32_t*>(state_indices_ptr);
    const int32_t* cu_p = reinterpret_cast<const int32_t*>(cu_seqlens_ptr);
    const int32_t* acc_p = reinterpret_cast<const int32_t*>(num_accepted_ptr);
    const uint16_t* gate_p = reinterpret_cast<const uint16_t*>(output_gate_ptr);
    float* wsq_p = reinterpret_cast<float*>(ws_q_norm_ptr);
    float* wsk_p = reinterpret_cast<float*>(ws_k_norm_ptr);
    uint16_t* out_p = reinterpret_cast<uint16_t*>(out_ptr);

    dim3 qk_grid(2 * HK, num_requests);
    dim3 qk_block(128);
    if (has_bias && apply_silu) {
        hipLaunchKernelGGL((gdn_mtp_conv1d_qk_prep_kernel<true, true>), qk_grid, qk_block, 0, stream,
            qkv_p, cs_p, cw_p, bias_p, sidx_p, cu_p, acc_p, wsq_p, wsk_p,
            L, HK, sidx_w, conv_state_len, mql, num_conv_slots, num_ssm_slots, scale, strides);
    } else if (!has_bias && apply_silu) {
        hipLaunchKernelGGL((gdn_mtp_conv1d_qk_prep_kernel<false, true>), qk_grid, qk_block, 0, stream,
            qkv_p, cs_p, cw_p, bias_p, sidx_p, cu_p, acc_p, wsq_p, wsk_p,
            L, HK, sidx_w, conv_state_len, mql, num_conv_slots, num_ssm_slots, scale, strides);
    } else if (has_bias && !apply_silu) {
        hipLaunchKernelGGL((gdn_mtp_conv1d_qk_prep_kernel<true, false>), qk_grid, qk_block, 0, stream,
            qkv_p, cs_p, cw_p, bias_p, sidx_p, cu_p, acc_p, wsq_p, wsk_p,
            L, HK, sidx_w, conv_state_len, mql, num_conv_slots, num_ssm_slots, scale, strides);
    } else {
        hipLaunchKernelGGL((gdn_mtp_conv1d_qk_prep_kernel<false, false>), qk_grid, qk_block, 0, stream,
            qkv_p, cs_p, cw_p, bias_p, sidx_p, cu_p, acc_p, wsq_p, wsk_p,
            L, HK, sidx_w, conv_state_len, mql, num_conv_slots, num_ssm_slots, scale, strides);
    }

    dim3 ssm_grid(4, HV, num_requests);
    dim3 ssm_block(256);

#define LAUNCH_V_SSM(STATE_T, RATIO, HB, AS)                                              \
    hipLaunchKernelGGL(                                                                   \
        (gdn_mtp_conv1d_v_ssm_v32_nt_kernel<STATE_T, RATIO, HB, AS>),                     \
        ssm_grid, ssm_block, 0, stream,                                                   \
        qkv_p, cs_p, cw_p, bias_p, wsq_p, wsk_p, a_p, b_p, alog_p, dt_bias_ptr,           \
        sidx_p, cu_p, acc_p, reinterpret_cast<STATE_T*>(ssm_state_ptr), out_p,            \
        L, HK, HV, sidx_w, conv_state_len, mql, num_conv_slots, num_ssm_slots,            \
        dt_bias_type, strides)

#define DISPATCH_BIAS_SILU(STATE_T, RATIO)                                                \
    if (has_bias && apply_silu)       { LAUNCH_V_SSM(STATE_T, RATIO, true, true); }       \
    else if (!has_bias && apply_silu) { LAUNCH_V_SSM(STATE_T, RATIO, false, true); }      \
    else if (has_bias && !apply_silu) { LAUNCH_V_SSM(STATE_T, RATIO, true, false); }      \
    else                              { LAUNCH_V_SSM(STATE_T, RATIO, false, false); }

#define DISPATCH_STATE(RATIO)                                                             \
    if (ssm_is_fp32) { DISPATCH_BIAS_SILU(float, RATIO); }                                \
    else             { DISPATCH_BIAS_SILU(uint16_t, RATIO); }

    switch (ratio) {
        case 1: DISPATCH_STATE(1); break;
        case 2: DISPATCH_STATE(2); break;
        case 3: DISPATCH_STATE(3); break;
        case 4: DISPATCH_STATE(4); break;
        default: DISPATCH_STATE(8); break;
    }
#undef DISPATCH_STATE
#undef DISPATCH_BIAS_SILU
#undef LAUNCH_V_SSM

    const int total_rows = L * HV;
    dim3 norm_grid((total_rows + 7) / 8);
    if (use_sigmoid) {
        hipLaunchKernelGGL(
            (gdn_mtp_rmsnorm_gated_inplace_kernel<true>),
            norm_grid, ssm_block, 0, stream,
            out_p, gate_p, norm_weight_ptr, total_rows, HV, gate_row,
            nw_is_bf16 != 0, norm_eps);
    } else {
        hipLaunchKernelGGL(
            (gdn_mtp_rmsnorm_gated_inplace_kernel<false>),
            norm_grid, ssm_block, 0, stream,
            out_p, gate_p, norm_weight_ptr, total_rows, HV, gate_row,
            nw_is_bf16 != 0, norm_eps);
    }
    return 0;
}

}  // extern "C"


#include "gdn_conv_ssm_mtp_decode.h"
#include <ATen/hip/HIPContext.h>
#include <cmath>

namespace aiter {
namespace fla {

torch::Tensor fused_gdn_conv_ssm_mtp_decode(
    const torch::Tensor& raw_qkv,
    torch::Tensor& conv_state,
    const torch::Tensor& conv_weight,
    const std::optional<torch::Tensor>& conv_bias,
    const torch::Tensor& a,
    const torch::Tensor& b,
    const torch::Tensor& a_log,
    const std::optional<torch::Tensor>& dt_bias,
    const torch::Tensor& state_indices,
    const torch::Tensor& cu_seqlens,
    const std::optional<torch::Tensor>& num_accepted_tokens,
    torch::Tensor& ssm_state,
    const torch::Tensor& output_gate,
    const torch::Tensor& norm_weight,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t max_query_len,
    bool apply_silu,
    bool use_sigmoid_gate,
    double scale,
    double norm_eps,
    const std::optional<torch::Tensor>& out,
    const std::optional<torch::Tensor>& ws_q_norm,
    const std::optional<torch::Tensor>& ws_k_norm)
{
    TORCH_CHECK(num_k_heads > 0 && num_v_heads > 0 && num_v_heads % num_k_heads == 0,
                "num_k_heads and num_v_heads must be positive with num_v_heads divisible by num_k_heads");
    const int64_t head_ratio = num_v_heads / num_k_heads;
    TORCH_CHECK(head_ratio == 1 || head_ratio == 2 || head_ratio == 3 ||
                    head_ratio == 4 || head_ratio == 8,
                "num_v_heads / num_k_heads must be in {1, 2, 3, 4, 8}, got ", head_ratio);
    TORCH_CHECK(max_query_len >= 1 && max_query_len <= kMaxMtpTokens,
                "max_query_len must be in [1, ", kMaxMtpTokens, "], got ", max_query_len);

    const int64_t conv_dim_sz = (2 * num_k_heads + num_v_heads) * kDimK;
    TORCH_CHECK(raw_qkv.is_cuda() && raw_qkv.scalar_type() == at::kBFloat16 &&
                    raw_qkv.dim() == 2 && raw_qkv.size(1) == conv_dim_sz && raw_qkv.stride(1) == 1,
                "raw_qkv must be 2D CUDA bfloat16 [L, (2*HK + HV)*128] with contiguous last dim");
    const int64_t L = raw_qkv.size(0);

    TORCH_CHECK(conv_state.is_cuda() && conv_state.scalar_type() == at::kBFloat16 &&
                    conv_state.dim() == 3 && conv_state.size(0) >= 1,
                "conv_state must be 3D CUDA bfloat16 [num_slots, D, state_len] or [num_slots, state_len, D]");
    TORCH_CHECK(conv_weight.is_cuda() && conv_weight.scalar_type() == at::kBFloat16 &&
                    conv_weight.dim() == 2 && conv_weight.size(0) == conv_dim_sz &&
                    conv_weight.size(1) == kConvWidth,
                "conv_weight must be 2D CUDA bfloat16 [D, 4]");
    TORCH_CHECK(a.is_cuda() && a.scalar_type() == at::kBFloat16 && a.dim() == 2 &&
                    a.size(0) == L && a.size(1) == num_v_heads && a.stride(1) == 1,
                "a must be 2D CUDA bfloat16 [L, HV] with contiguous last dim");
    TORCH_CHECK(b.is_cuda() && b.scalar_type() == at::kBFloat16 && b.dim() == 2 &&
                    b.size(0) == L && b.size(1) == num_v_heads && b.stride(1) == 1,
                "b must be 2D CUDA bfloat16 [L, HV] with contiguous last dim");
    TORCH_CHECK(a_log.is_cuda() && a_log.is_contiguous() && a_log.scalar_type() == at::kFloat &&
                    a_log.dim() == 1 && a_log.size(0) == num_v_heads,
                "a_log must be 1D contiguous CUDA float32 [HV]");
    TORCH_CHECK(cu_seqlens.is_cuda() && cu_seqlens.is_contiguous() &&
                    cu_seqlens.scalar_type() == at::kInt && cu_seqlens.dim() == 1 &&
                    cu_seqlens.size(0) >= 1,
                "cu_seqlens must be 1D contiguous CUDA int32 [num_reqs + 1]");
    const int64_t num_requests = cu_seqlens.size(0) - 1;

    TORCH_CHECK(state_indices.is_cuda() && state_indices.is_contiguous() &&
                    state_indices.scalar_type() == at::kInt &&
                    (state_indices.dim() == 1 || state_indices.dim() == 2) &&
                    state_indices.size(0) >= num_requests,
                "state_indices must be contiguous CUDA int32 [num_reqs] or [num_reqs, width]");
    const int64_t sidx_w = state_indices.dim() == 2 ? state_indices.size(1) : 1;
    if (state_indices.dim() == 2) {
        TORCH_CHECK(sidx_w >= max_query_len,
                    "2D state_indices width (", sidx_w, ") must be >= max_query_len (",
                    max_query_len, ")");
    }

    TORCH_CHECK(ssm_state.is_cuda() && ssm_state.dim() == 4 &&
                    (ssm_state.scalar_type() == at::kFloat || ssm_state.scalar_type() == at::kBFloat16) &&
                    ssm_state.size(0) >= 1 && ssm_state.size(1) == num_v_heads &&
                    ssm_state.size(2) == kDimV && ssm_state.size(3) == kDimK &&
                    ssm_state.stride(1) == kDimV * kDimK && ssm_state.stride(2) == kDimK &&
                    ssm_state.stride(3) == 1 && (ssm_state.stride(0) % 4 == 0),
                "ssm_state must be 4D CUDA float32/bfloat16 [slots, HV, 128, 128] with contiguous inner dims");
    const size_t ssm_align = (ssm_state.scalar_type() == at::kFloat) ? alignof(floatx4) : alignof(bf16x4);
    TORCH_CHECK((reinterpret_cast<uintptr_t>(ssm_state.data_ptr()) % ssm_align) == 0,
                "ssm_state base pointer must be ", ssm_align, "-byte aligned");

    TORCH_CHECK(output_gate.is_cuda() && output_gate.scalar_type() == at::kBFloat16 &&
                    (output_gate.dim() == 2 || output_gate.dim() == 3) &&
                    output_gate.size(0) == L && (output_gate.stride(0) % 4 == 0) &&
                    (reinterpret_cast<uintptr_t>(output_gate.data_ptr()) % alignof(bf16x4)) == 0,
                "output_gate must be 2D/3D CUDA bfloat16 [L, HV*128] or [L, HV, 128]");
    if (output_gate.dim() == 2) {
        TORCH_CHECK(output_gate.size(1) == num_v_heads * kDimV && output_gate.stride(1) == 1,
                    "2D output_gate must have shape [L, HV*128] with contiguous last dim");
    } else {
        TORCH_CHECK(output_gate.size(1) == num_v_heads && output_gate.size(2) == kDimV &&
                        output_gate.stride(1) == kDimV && output_gate.stride(2) == 1,
                    "3D output_gate must have shape [L, HV, 128] with contiguous inner dims");
    }

    TORCH_CHECK(norm_weight.is_cuda() && norm_weight.is_contiguous() &&
                    (norm_weight.scalar_type() == at::kFloat || norm_weight.scalar_type() == at::kBFloat16) &&
                    norm_weight.dim() == 1 && norm_weight.size(0) == kDimV,
                "norm_weight must be 1D contiguous CUDA float32 or bfloat16 [128]");

    // Auto-detect conv_state layout: DS [slots, D, state_len] vs SD [slots, state_len, D]
    int64_t conv_state_len = 0;
    int64_t conv_dim_stride = 0;
    int64_t conv_tok_stride = 0;
    if (conv_state.size(1) == conv_dim_sz) {
        conv_state_len  = conv_state.size(2);
        conv_dim_stride = conv_state.stride(1);
        conv_tok_stride = conv_state.stride(2);
    } else {
        TORCH_CHECK(conv_state.size(2) == conv_dim_sz,
                    "conv_state must have dim size ", conv_dim_sz, " on dim 1 or dim 2");
        conv_state_len  = conv_state.size(1);
        conv_dim_stride = conv_state.stride(2);
        conv_tok_stride = conv_state.stride(1);
    }

    const bool has_acc = num_accepted_tokens.has_value() && num_accepted_tokens->defined();
    const void* acc_ptr = nullptr;
    if (has_acc) {
        TORCH_CHECK(num_accepted_tokens->is_cuda() && num_accepted_tokens->is_contiguous() &&
                        num_accepted_tokens->scalar_type() == at::kInt &&
                        num_accepted_tokens->dim() == 1 &&
                        num_accepted_tokens->size(0) >= num_requests,
                    "num_accepted_tokens must be 1D contiguous CUDA int32 [num_reqs]");
        acc_ptr = num_accepted_tokens->data_ptr();
    }

    const int64_t min_conv_state_len =
        (has_acc || state_indices.dim() == 2) ? (kConvWidth - 1 + max_query_len - 1) : (kConvWidth - 1);
    TORCH_CHECK(conv_state_len >= min_conv_state_len,
                "conv_state length (", conv_state_len, ") must be >= ", min_conv_state_len,
                " (W-1=", kConvWidth - 1, ", max_query_len=", max_query_len, ")");

    const int has_bias = (conv_bias.has_value() && conv_bias->defined()) ? 1 : 0;
    const void* bias_ptr = nullptr;
    if (has_bias) {
        TORCH_CHECK(conv_bias->is_cuda() && conv_bias->is_contiguous() &&
                        conv_bias->scalar_type() == at::kBFloat16 &&
                        conv_bias->dim() == 1 && conv_bias->size(0) == conv_dim_sz,
                    "conv_bias must be 1D contiguous CUDA bfloat16 [D]");
        bias_ptr = conv_bias->data_ptr();
    }

    int dt_bias_type = kDtBiasNone;
    const void* dt_bias_ptr = nullptr;
    if (dt_bias.has_value() && dt_bias->defined()) {
        TORCH_CHECK(dt_bias->is_cuda() && dt_bias->is_contiguous() &&
                        dt_bias->dim() == 1 && dt_bias->size(0) == num_v_heads,
                    "dt_bias must be 1D contiguous CUDA [HV]");
        dt_bias_ptr = dt_bias->data_ptr();
        if (dt_bias->scalar_type() == at::kFloat) {
            dt_bias_type = kDtBiasFloat32;
        } else if (dt_bias->scalar_type() == at::kBFloat16) {
            dt_bias_type = kDtBiasBFloat16;
        } else if (dt_bias->scalar_type() == at::kHalf) {
            dt_bias_type = kDtBiasFloat16;
        } else {
            TORCH_CHECK(false, "dt_bias must be float32, bfloat16, or float16");
        }
    }

    torch::Tensor out_t;
    if (out.has_value() && out->defined()) {
        TORCH_CHECK(out->is_cuda() && out->is_contiguous() &&
                        out->scalar_type() == at::kBFloat16 && out->dim() == 3 &&
                        out->size(0) == L && out->size(1) == num_v_heads && out->size(2) == kDimV,
                    "out must be contiguous CUDA bfloat16 [L, HV, 128]");
        out_t = *out;
    } else {
        out_t = torch::empty({L, num_v_heads, kDimV}, raw_qkv.options());
    }

    torch::Tensor wsq_t;
    if (ws_q_norm.has_value() && ws_q_norm->defined()) {
        TORCH_CHECK(ws_q_norm->is_cuda() && ws_q_norm->is_contiguous() &&
                        ws_q_norm->scalar_type() == at::kFloat && ws_q_norm->dim() == 3 &&
                        ws_q_norm->size(0) == L && ws_q_norm->size(1) == num_k_heads &&
                        ws_q_norm->size(2) == kDimK,
                    "ws_q_norm must be contiguous CUDA float32 [L, HK, 128]");
        wsq_t = *ws_q_norm;
    } else {
        wsq_t = torch::empty({L, num_k_heads, kDimK}, raw_qkv.options().dtype(at::kFloat));
    }

    torch::Tensor wsk_t;
    if (ws_k_norm.has_value() && ws_k_norm->defined()) {
        TORCH_CHECK(ws_k_norm->is_cuda() && ws_k_norm->is_contiguous() &&
                        ws_k_norm->scalar_type() == at::kFloat && ws_k_norm->dim() == 3 &&
                        ws_k_norm->size(0) == L && ws_k_norm->size(1) == num_k_heads &&
                        ws_k_norm->size(2) == kDimK,
                    "ws_k_norm must be contiguous CUDA float32 [L, HK, 128]");
        wsk_t = *ws_k_norm;
    } else {
        wsk_t = torch::empty({L, num_k_heads, kDimK}, raw_qkv.options().dtype(at::kFloat));
    }

    const float eff_scale = scale > 0.0 ? static_cast<float>(scale) : (1.0f / std::sqrt(128.0f));
    const int64_t gate_row = output_gate.stride(0);
    hipStream_t stream = at::hip::getCurrentHIPStream().stream();

    const int rc = gdn_conv_ssm_mtp_nt_launch(
        raw_qkv.data_ptr(),
        conv_state.data_ptr(),
        conv_weight.data_ptr(),
        bias_ptr,
        a.data_ptr(),
        b.data_ptr(),
        a_log.data_ptr(),
        dt_bias_ptr,
        state_indices.data_ptr(),
        cu_seqlens.data_ptr(),
        acc_ptr,
        ssm_state.data_ptr(),
        output_gate.data_ptr(),
        norm_weight.data_ptr(),
        wsq_t.data_ptr(),
        wsk_t.data_ptr(),
        out_t.data_ptr(),
        static_cast<int>(num_requests),
        static_cast<int>(L),
        static_cast<int>(num_k_heads),
        static_cast<int>(num_v_heads),
        static_cast<int>(sidx_w),
        static_cast<int>(conv_state_len),
        static_cast<int>(max_query_len),
        static_cast<int>(conv_state.size(0)),
        static_cast<int>(ssm_state.size(0)),
        has_bias,
        apply_silu ? 1 : 0,
        ssm_state.scalar_type() == at::kFloat ? 1 : 0,
        dt_bias_type,
        norm_weight.scalar_type() == at::kBFloat16 ? 1 : 0,
        use_sigmoid_gate ? 1 : 0,
        eff_scale,
        static_cast<float>(norm_eps),
        raw_qkv.stride(0),
        conv_state.stride(0),
        conv_dim_stride,
        conv_tok_stride,
        conv_weight.stride(0),
        conv_weight.stride(1),
        a.stride(0),
        b.stride(0),
        gate_row,
        ssm_state.stride(0),
        reinterpret_cast<void*>(stream));
    TORCH_CHECK(rc == 0, "gdn_conv_ssm_mtp_nt_launch failed with code ", rc);

    hipError_t err = hipGetLastError();
    TORCH_CHECK(err == hipSuccess,
                "fused_gdn_conv_ssm_mtp_decode HIP launch failed: ",
                hipGetErrorString(err));
    return out_t;
}

}  // namespace fla
}  // namespace aiter
