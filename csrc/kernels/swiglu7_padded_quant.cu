// SPDX-License-Identifier: MIT
// Modifications Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include <ATen/MemoryOverlap.h>
#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <c10/hip/HIPException.h>
#include <torch/extension.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <vector>

namespace aiter {
namespace {

typedef uint32_t v4u32 __attribute__((ext_vector_type(4)));
static __device__ __forceinline__ float bf16_high_to_f32(uint32_t w) {
    return __uint_as_float(w & 0xffff0000u);
}

static __device__ __forceinline__ float bf16_u16_to_f32(uint16_t b) {
    return __uint_as_float(((uint32_t)b) << 16);
}

static __device__ __forceinline__ uint16_t f32_to_bf16_u16(float v) {
    if (v != v) return 0x7fc0u;
    uint32_t u = __float_as_uint(v);
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7fffu + lsb) >> 16);
}

static __device__ __forceinline__ uint32_t pack4_i8_nan(float v0, float v1, float v2, float v3, float factor) {
    float r0 = nearbyintf(v0 * factor);
    float r1 = nearbyintf(v1 * factor);
    float r2 = nearbyintf(v2 * factor);
    float r3 = nearbyintf(v3 * factor);
    int8_t q0 = (r0 == r0) ? (int8_t)fminf(fmaxf(r0, -127.0f), 127.0f) : (int8_t)(-128);
    int8_t q1 = (r1 == r1) ? (int8_t)fminf(fmaxf(r1, -127.0f), 127.0f) : (int8_t)(-128);
    int8_t q2 = (r2 == r2) ? (int8_t)fminf(fmaxf(r2, -127.0f), 127.0f) : (int8_t)(-128);
    int8_t q3 = (r3 == r3) ? (int8_t)fminf(fmaxf(r3, -127.0f), 127.0f) : (int8_t)(-128);
    return (uint32_t)(uint8_t)q0
        | ((uint32_t)(uint8_t)q1 << 8)
        | ((uint32_t)(uint8_t)q2 << 16)
        | ((uint32_t)(uint8_t)q3 << 24);
}

// BF16 has only 65536 bit patterns. Compute the gate term once with the
// same FP32 math as the unfused path, including its NaN and infinity behavior.
__global__ void __launch_bounds__(256)
init_swiglu7_asig_lut_kernel(float* __restrict__ lut) {
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= 65536u) return;
    float a = bf16_u16_to_f32((uint16_t)idx);
    a = (a == a) ? fminf(a, 7.0f) : a;
    float denom = 1.0f + expf(-1.702f * a);
    float sig = __fdiv_rn(1.0f, denom);
    lut[idx] = a * sig;
}

struct GateTable {
    std::once_flag initialized;
    torch::Tensor values;
};

const float* gate_table(const torch::Tensor& x, hipStream_t stream) {
    static std::vector<GateTable> tables([] {
        int count;
        C10_HIP_CHECK(hipGetDeviceCount(&count));
        return count;
    }());
    auto& table = tables.at(x.get_device());
    std::call_once(table.initialized, [&] {
        hipStreamCaptureStatus capture;
        C10_HIP_CHECK(hipStreamIsCapturing(stream, &capture));
        TORCH_CHECK(capture == hipStreamCaptureStatusNone,
                    "warm up swiglu7_padded_quant before graph capture");
        int wave_size;
        C10_HIP_CHECK(hipDeviceGetAttribute(&wave_size, hipDeviceAttributeWarpSize, x.get_device()));
        TORCH_CHECK(wave_size == 64, "swiglu7_padded_quant requires 64-lane waves");
        auto values = torch::empty({65536}, x.options().dtype(at::kFloat));
        init_swiglu7_asig_lut_kernel<<<256, 256, 0, stream>>>(values.data_ptr<float>());
        C10_HIP_CHECK(hipGetLastError());
        // Publish only after every stream on this device can read the table.
        C10_HIP_CHECK(hipStreamSynchronize(stream));
        table.values = std::move(values);
    });
    return table.values.data_ptr<float>();
}

static __device__ __forceinline__ float wave_max(float v) {
#if defined(__gfx936__)
    uint32_t u = __float_as_uint(v);
    u = __float_as_uint(fmaxf(__uint_as_float(u), __uint_as_float(__builtin_amdgcn_mov_dpp(u, 0xB1, 0xf, 0xf, true))));
    u = __float_as_uint(fmaxf(__uint_as_float(u), __uint_as_float(__builtin_amdgcn_mov_dpp(u, 0x4E, 0xf, 0xf, true))));
    u = __float_as_uint(fmaxf(__uint_as_float(u), __uint_as_float(__builtin_amdgcn_mov_dpp(u, 0x141, 0xf, 0xf, true))));
    u = __float_as_uint(fmaxf(__uint_as_float(u), __uint_as_float(__builtin_amdgcn_mov_dpp(u, 0x140, 0xf, 0xf, true))));
    v = __uint_as_float(u);
    v = fmaxf(v, __shfl_xor(v, 16));
    v = fmaxf(v, __shfl_xor(v, 32));
    return v;
#else
    #pragma unroll
    for (int offset = 32; offset >= 1; offset >>= 1) {
        v = fmaxf(v, __shfl_xor(v, offset));
    }
    return v;
#endif
}

static __device__ __forceinline__ float swiglu7_finish_elem(
    float asig, uint32_t packed_pair, float inv
) {
    float b = bf16_high_to_f32(packed_pair);
    b = (b == b) ? fminf(fmaxf(b, -7.0f), 7.0f) : b;
    uint16_t bf16 = f32_to_bf16_u16(asig * (b + 1.0f));
    return bf16_u16_to_f32(bf16) * inv;
}

// Stage frequently used positive and negative BF16 gate values in 16 KiB of LDS.
// Reuse that window across 16 rows and read cold values from the device table.
template <int THREADS, int MAX_ITERS, int ROWS_PER_CTA>
__global__ void __launch_bounds__(THREADS, 2)
swiglu7_padded_quant_kernel(
    const uint16_t* __restrict__ X,
    const float* __restrict__ Inv,
    const float* __restrict__ AsigLut,
    int8_t* __restrict__ Q,
    float* __restrict__ Scale,
    int64_t M,
    int64_t in_cols,
    int64_t valid_cols,
    int64_t out_cols
) {
    constexpr uint32_t HOT_BASE = 0x3a00u;
    constexpr uint32_t HOT_LEN = 2048u;
    constexpr int NW = THREADS >> 6;
    __shared__ __align__(16) float s_lut[HOT_LEN * 2];         // 16,384 bytes
    __shared__ float smem_max[ROWS_PER_CTA][NW]; // 512 bytes -> 16,896B <= 32 KiB (2 CTAs/CU LDS)

    const int tid = threadIdx.x;
    const int wave_id = tid >> 6;
    const int lane = tid & 63;

    const float4* __restrict__ pos_src = reinterpret_cast<const float4*>(AsigLut + HOT_BASE);
    const float4* __restrict__ neg_src = reinterpret_cast<const float4*>(AsigLut + (0x8000u | HOT_BASE));
    float4* s_pos = reinterpret_cast<float4*>(s_lut);
    float4* s_neg = reinterpret_cast<float4*>(s_lut + HOT_LEN);
    #pragma unroll
    for (int i = tid; i < (int)(HOT_LEN >> 2); i += THREADS) {
        s_pos[i] = pos_src[i];
        s_neg[i] = neg_src[i];
    }
    __syncthreads();

    const int valid_quads = (int)(valid_cols >> 2);
    const int out_quads = (int)(out_cols >> 2);
    const int64_t row_base = (int64_t)blockIdx.x * ROWS_PER_CTA;

    for (int rb = 0; rb < ROWS_PER_CTA; ++rb) {
        const int64_t row = row_base + rb;
        if (row >= M) break;

        const uint16_t* __restrict__ x_row = X + row * in_cols;
        int8_t* __restrict__ q_row = Q + row * out_cols;

        float z0[MAX_ITERS], z1[MAX_ITERS], z2[MAX_ITERS], z3[MAX_ITERS];
        float local_max = 0.0f;

        #pragma unroll
        for (int it = 0; it < MAX_ITERS; ++it) {
            const int q_idx = it * THREADS + tid;
            if (q_idx < valid_quads) {
                v4u32 xv = __builtin_nontemporal_load(reinterpret_cast<const v4u32*>(x_row + (int64_t)q_idx * 8));
                float4 iv = *reinterpret_cast<const float4*>(Inv + (int64_t)q_idx * 4);

                const uint32_t u0 = xv[0] & 0xffffu;
                const uint32_t u1 = xv[1] & 0xffffu;
                const uint32_t u2 = xv[2] & 0xffffu;
                const uint32_t u3 = xv[3] & 0xffffu;
                const uint32_t o0 = (u0 & 0x7fffu) - HOT_BASE;
                const uint32_t o1 = (u1 & 0x7fffu) - HOT_BASE;
                const uint32_t o2 = (u2 & 0x7fffu) - HOT_BASE;
                const uint32_t o3 = (u3 & 0x7fffu) - HOT_BASE;
                const bool h0 = (o0 < HOT_LEN);
                const bool h1 = (o1 < HOT_LEN);
                const bool h2 = (o2 < HOT_LEN);
                const bool h3 = (o3 < HOT_LEN);

                float as0 = s_lut[h0 ? (((u0 >> 15) << 11) | o0) : 0u];
                float as1 = s_lut[h1 ? (((u1 >> 15) << 11) | o1) : 0u];
                float as2 = s_lut[h2 ? (((u2 >> 15) << 11) | o2) : 0u];
                float as3 = s_lut[h3 ? (((u3 >> 15) << 11) | o3) : 0u];

                if (__builtin_expect(!(h0 && h1 && h2 && h3), 0)) {
                    if (!h0) as0 = AsigLut[u0];
                    if (!h1) as1 = AsigLut[u1];
                    if (!h2) as2 = AsigLut[u2];
                    if (!h3) as3 = AsigLut[u3];
                }

                float v0 = swiglu7_finish_elem(as0, xv[0], iv.x);
                float v1 = swiglu7_finish_elem(as1, xv[1], iv.y);
                float v2 = swiglu7_finish_elem(as2, xv[2], iv.z);
                float v3 = swiglu7_finish_elem(as3, xv[3], iv.w);
                z0[it] = v0; z1[it] = v1; z2[it] = v2; z3[it] = v3;
                float m0 = fmaxf((v0 == v0) ? fabsf(v0) : 0.0f, (v1 == v1) ? fabsf(v1) : 0.0f);
                float m1 = fmaxf((v2 == v2) ? fabsf(v2) : 0.0f, (v3 == v3) ? fabsf(v3) : 0.0f);
                local_max = fmaxf(local_max, fmaxf(m0, m1));
            }
        }

        local_max = wave_max(local_max);
        if (lane == 0) smem_max[rb][wave_id] = local_max;
        __syncthreads();

        float maximum = smem_max[rb][0];
        #pragma unroll
        for (int w = 1; w < NW; ++w) {
            maximum = fmaxf(maximum, smem_max[rb][w]);
        }
        double denom = (maximum > 0.0f) ? (double)maximum : 1.0;
        float factor = (maximum > 0.0f) ? (float)(127.0 / denom) : 0.0f;
        if (tid == 0) {
            Scale[row] = (float)((double)maximum / 127.0);
        }

        #pragma unroll
        for (int it = 0; it < MAX_ITERS; ++it) {
            int q_idx = it * THREADS + tid;
            if (q_idx < out_quads) {
                uint32_t out_u32 = 0u;
                if (q_idx < valid_quads) {
                    out_u32 = pack4_i8_nan(z0[it], z1[it], z2[it], z3[it], factor);
                }
                __builtin_nontemporal_store(out_u32, reinterpret_cast<uint32_t*>(q_row + (int64_t)q_idx * 4));
            }
        }
    }
}

} // namespace

void swiglu7_padded_quant(
    torch::Tensor x,
    torch::Tensor inverse,
    torch::Tensor q,
    torch::Tensor scale,
    int64_t valid_cols,
    int64_t out_cols
) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.is_contiguous(),
                "x must be contiguous GPU BF16 2D");
    TORCH_CHECK(inverse.is_cuda() && inverse.scalar_type() == at::kFloat && inverse.dim() == 1 && inverse.is_contiguous(),
                "inverse must be contiguous GPU FP32 1D");
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kChar && q.dim() == 2 && q.is_contiguous(),
                "q must be contiguous GPU INT8 2D");
    TORCH_CHECK(scale.is_cuda() && scale.scalar_type() == at::kFloat && scale.dim() == 1 && scale.is_contiguous(),
                "scale must be contiguous GPU FP32 1D");
    int64_t m = x.size(0);
    int64_t in_cols = x.size(1);
    TORCH_CHECK(valid_cols > 0 && out_cols >= valid_cols && valid_cols <= in_cols / 2, "invalid col sizes");
    TORCH_CHECK(inverse.size(0) == out_cols && q.size(0) == m && q.size(1) == out_cols && scale.size(0) == m, "shape mismatch");
    TORCH_CHECK((valid_cols & 3) == 0 && (out_cols & 3) == 0 && (in_cols & 7) == 0 && out_cols <= 12288,
                "vec4 kernel requires col alignment and out_cols <= 12288");
    TORCH_CHECK((((uintptr_t)x.data_ptr()) & 15) == 0 && (((uintptr_t)inverse.data_ptr()) & 15) == 0 && (((uintptr_t)q.data_ptr()) & 3) == 0,
                "alignment check failed");
    TORCH_CHECK(x.device() == q.device() && x.device() == inverse.device() && x.device() == scale.device(),
                "all tensors must be on the same device");
    at::assert_no_overlap(q, x);
    at::assert_no_overlap(q, inverse);
    at::assert_no_overlap(scale, x);
    at::assert_no_overlap(scale, inverse);
    at::assert_no_overlap(q, scale);
    TORCH_CHECK(m <= std::numeric_limits<int32_t>::max(), "too many rows");
    if (m == 0) return;

    const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(device_of(x));
    hipStream_t stream = at::hip::getCurrentHIPStream();
    const float* lut = gate_table(x, stream);
    constexpr int ROWS_PER_CTA = 16;
    dim3 grid((unsigned)((m + ROWS_PER_CTA - 1) / ROWS_PER_CTA));
    const uint16_t* xp = reinterpret_cast<const uint16_t*>(x.data_ptr());
    const float* invp = inverse.data_ptr<float>();
    int8_t* qp = q.data_ptr<int8_t>();
    float* sp = scale.data_ptr<float>();
    if (out_cols <= 8192) {
        swiglu7_padded_quant_kernel<512, 4, ROWS_PER_CTA><<<grid, dim3(512), 0, stream>>>(xp, invp, lut, qp, sp, m, in_cols, valid_cols, out_cols);
    } else {
        swiglu7_padded_quant_kernel<512, 6, ROWS_PER_CTA><<<grid, dim3(512), 0, stream>>>(xp, invp, lut, qp, sp, m, in_cols, valid_cols, out_cols);
    }
    C10_HIP_CHECK(hipGetLastError());
}

} // namespace aiter

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("swiglu7_padded_quant", &aiter::swiglu7_padded_quant,
          pybind11::arg("x"), pybind11::arg("inverse"), pybind11::arg("q"),
          pybind11::arg("scale"), pybind11::arg("valid_cols"), pybind11::arg("out_cols"));
}
