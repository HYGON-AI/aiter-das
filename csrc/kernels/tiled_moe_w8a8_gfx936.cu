// SPDX-License-Identifier: MIT
// Modifications Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPException.h>
#include <cstring>

#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPStream.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

// The wave64 layouts and matrix instructions in this backend target gfx936.
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)
namespace aiter {

static void check_device(const torch::Tensor& first, std::initializer_list<torch::Tensor> rest) {
    TORCH_CHECK(first.is_cuda(), "expected a GPU tensor");
    for (const auto& tensor : rest)
        TORCH_CHECK(tensor.device() == first.device(), "all tensors must be on the same GPU");
    const char* arch = at::cuda::getDeviceProperties(first.get_device())->gcnArchName;
    TORCH_CHECK(std::strncmp(arch, "gfx936", 6) == 0 && (arch[6] == ':' || arch[6] == 0),
                "this kernel is specialized for gfx936");
}


typedef int32_t i32x4 __attribute__((ext_vector_type(4)));
typedef int32_t i32x2 __attribute__((ext_vector_type(2)));
typedef uint32_t v4u32 __attribute__((ext_vector_type(4)));
typedef uint32_t v2u32 __attribute__((ext_vector_type(2)));
typedef float f32x2 __attribute__((ext_vector_type(2)));

#define LDS_PTR(p) ((int __attribute__((address_space(3)))*)(p))

static __device__ __forceinline__ float bf16_low_to_f32(uint32_t w) {
    return __uint_as_float(w << 16);
}

static __device__ __forceinline__ float bf16_high_to_f32(uint32_t w) {
    return __uint_as_float(w & 0xffff0000u);
}

static __device__ __forceinline__ uint32_t pack4_i8(float v0, float v1, float v2, float v3, float factor) {
    int32_t q0 = (int32_t)fminf(fmaxf(nearbyintf(v0 * factor), -127.0f), 127.0f);
    int32_t q1 = (int32_t)fminf(fmaxf(nearbyintf(v1 * factor), -127.0f), 127.0f);
    int32_t q2 = (int32_t)fminf(fmaxf(nearbyintf(v2 * factor), -127.0f), 127.0f);
    int32_t q3 = (int32_t)fminf(fmaxf(nearbyintf(v3 * factor), -127.0f), 127.0f);
    uint32_t b0 = (uint32_t)(uint8_t)(int8_t)q0;
    uint32_t b1 = (uint32_t)(uint8_t)(int8_t)q1;
    uint32_t b2 = (uint32_t)(uint8_t)(int8_t)q2;
    uint32_t b3 = (uint32_t)(uint8_t)(int8_t)q3;
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

template <int NUM_WAVES, int PACK_K = 0>
__global__ void __launch_bounds__(NUM_WAVES * 64)
quantize_dynamic_down_tiles_kernel(
    const uint16_t* __restrict__ X,
    int8_t* __restrict__ Q,
    float* __restrict__ Scale,
    const int32_t* __restrict__ Experts,
    const int32_t* __restrict__ Starts,
    const int32_t* __restrict__ Ends,
    const float* __restrict__ Inverse,
    int tile_base,
    int BM
) {
    constexpr int D = 2560;
    const int tile = blockIdx.x;
    const int expert = Experts[tile_base + tile];
    if (expert < 0) return;
    const int valid_total = Ends[tile_base + tile] - Starts[tile_base + tile];
    const int n_rows = valid_total < BM ? valid_total : BM;
    if (n_rows <= 0) return;

    const int tid = threadIdx.x;
    const int wave_id = tid >> 6;
    const int lane = tid & 63;
    if (wave_id >= n_rows) return;

    const float* __restrict__ inv_ptr = Inverse + (int64_t)expert * D;
    float inv[5][8];
    #pragma unroll
    for (int c = 0; c < 5; ++c) {
        const float4* __restrict__ ip = reinterpret_cast<const float4*>(inv_ptr + c * 512 + lane * 8);
        float4 a = ip[0], b = ip[1];
        inv[c][0] = a.x; inv[c][1] = a.y; inv[c][2] = a.z; inv[c][3] = a.w;
        inv[c][4] = b.x; inv[c][5] = b.y; inv[c][6] = b.z; inv[c][7] = b.w;
    }

    static_assert(PACK_K == 0 || ((PACK_K % 8 == 0) && (D % PACK_K == 0)), "PACK_K must divide D and be multiple of 8");
    const int64_t tile_q_base = (int64_t)tile * BM * D;
    for (int r = wave_id; r < n_rows; r += NUM_WAVES) {
        const int64_t row_off = ((int64_t)tile * BM + r) * D;
        const uint16_t* __restrict__ x_row = X + row_off;
        int8_t* __restrict__ q_row = Q + row_off;

        float z[5][8];
        float local_max;
        #pragma unroll
        for (int c = 0; c < 5; ++c) {
            int col = c * 512 + lane * 8;
            v4u32 v = __builtin_nontemporal_load(reinterpret_cast<const v4u32*>(x_row + col));
            z[c][0] = bf16_low_to_f32(v[0]) * inv[c][0];
            z[c][1] = bf16_high_to_f32(v[0]) * inv[c][1];
            z[c][2] = bf16_low_to_f32(v[1]) * inv[c][2];
            z[c][3] = bf16_high_to_f32(v[1]) * inv[c][3];
            z[c][4] = bf16_low_to_f32(v[2]) * inv[c][4];
            z[c][5] = bf16_high_to_f32(v[2]) * inv[c][5];
            z[c][6] = bf16_low_to_f32(v[3]) * inv[c][6];
            z[c][7] = bf16_high_to_f32(v[3]) * inv[c][7];
            float m0 = fmaxf(fabsf(z[c][0]), fabsf(z[c][1]));
            float m1 = fmaxf(fabsf(z[c][2]), fabsf(z[c][3]));
            float m2 = fmaxf(fabsf(z[c][4]), fabsf(z[c][5]));
            float m3 = fmaxf(fabsf(z[c][6]), fabsf(z[c][7]));
            float mc = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
            local_max = (c == 0) ? mc : fmaxf(local_max, mc);
        }

        #pragma unroll
        for (int offset = 32; offset >= 1; offset >>= 1) {
            local_max = fmaxf(local_max, __shfl_xor(local_max, offset));
        }

        double denom = (local_max > 0.0f) ? (double)local_max : 1.0;
        float factor = (local_max > 0.0f) ? (float)(127.0 / denom) : 0.0f;
        float scale = (float)((double)local_max / 127.0);
        if (lane == 0) {
            Scale[(int64_t)tile * BM + r] = scale;
        }

        #pragma unroll
        for (int c = 0; c < 5; ++c) {
            int col = c * 512 + lane * 8;
            v2u32 out_val = {
                pack4_i8(z[c][0], z[c][1], z[c][2], z[c][3], factor),
                pack4_i8(z[c][4], z[c][5], z[c][6], z[c][7], factor)
            };
            if constexpr (PACK_K > 0) {
                const int64_t q_off =
                    tile_q_base + (int64_t)(col / PACK_K) * BM * PACK_K + (int64_t)r * PACK_K + (col % PACK_K);
                __builtin_nontemporal_store(out_val, reinterpret_cast<v2u32*>(Q + q_off));
            } else {
                __builtin_nontemporal_store(out_val, reinterpret_cast<v2u32*>(q_row + col));
            }
        }
    }
}

// Cold-path exact IEEE-754 RN reciprocal when d > 0x7e800000 (subnormal result or +inf).
// Matches Triton _reciprocal_rn_positive_gfx936 across all 2^32 FP32 patterns with s_nop 0
// before v_rcp_f32 to avoid the gfx936 VALU->Trans hazard.
#define RARE_ONE_ASM(D, R) \
    "v_mov_b32 %[t0], 0x7e800000\n\t" \
    "v_cmp_lt_f32_e64 vcc, %[t0], %[" D "]\n\t" \
    "s_cbranch_vccz .Lsk_" D "_%=\n\t" \
    "v_mul_f32 %[t0], 0x3e800000, %[" D "]\n\t" \
    "s_nop 0\n\t" \
    "v_rcp_f32 %[rs], %[t0]\n\t" \
    "v_fma_f32 %[t1], -%[t0], %[rs], 1.0\n\t" \
    "v_fma_f32 %[rs], %[t1], %[rs], %[rs]\n\t" \
    "v_fma_f32 %[t1], -%[t0], %[rs], 1.0\n\t" \
    "v_and_b32 %[t2], 0x7fffff, %[rs]\n\t" \
    "v_or_b32 %[t2], 0x800000, %[t2]\n\t" \
    "v_lshrrev_b32 %[t3], 23, %[rs]\n\t" \
    "v_and_b32 %[t3], 255, %[t3]\n\t" \
    "v_sub_u32 %[t3], 3, %[t3]\n\t" \
    "v_max_i32 %[t3], 0, %[t3]\n\t" \
    "v_lshrrev_b32 %[t4], %[t3], %[t2]\n\t" \
    "v_lshlrev_b32 %[t5], %[t3], 1\n\t" \
    "v_add_u32 %[t5], -1, %[t5]\n\t" \
    "v_and_b32 %[t5], %[t2], %[t5]\n\t" \
    "v_add_u32 %[t6], -1, %[t3]\n\t" \
    "v_max_i32 %[t6], 0, %[t6]\n\t" \
    "v_lshlrev_b32 %[t6], %[t6], 1\n\t" \
    "v_cmp_gt_f32_e64 vcc, %[t1], 0.0\n\t" \
    "v_cndmask_b32_e64 %[t0], 0, 1, vcc\n\t" \
    "v_cmp_eq_f32_e64 vcc, %[t1], 0.0\n\t" \
    "v_and_b32 %[t2], 1, %[t4]\n\t" \
    "v_cndmask_b32_e64 %[t2], 0, %[t2], vcc\n\t" \
    "v_or_b32 %[t0], %[t0], %[t2]\n\t" \
    "v_cmp_eq_u32_e64 vcc, %[t5], %[t6]\n\t" \
    "v_cndmask_b32_e64 %[t0], 0, %[t0], vcc\n\t" \
    "v_cmp_gt_u32_e64 vcc, %[t5], %[t6]\n\t" \
    "v_cndmask_b32_e64 %[t2], 0, 1, vcc\n\t" \
    "v_or_b32 %[t0], %[t0], %[t2]\n\t" \
    "v_add_u32 %[t4], %[t4], %[t0]\n\t" \
    "v_mov_b32 %[t0], 0x7e800000\n\t" \
    "v_cmp_lt_f32_e64 vcc, %[t0], %[" D "]\n\t" \
    "v_cndmask_b32_e64 %[" R "], %[" R "], %[t4], vcc\n\t" \
    "v_cmp_eq_f32_e32 vcc, 0x7f800000, %[" D "]\n\t" \
    "v_cndmask_b32_e64 %[" R "], %[" R "], 0, vcc\n\t" \
    ".Lsk_" D "_%=:\n\t"

static __device__ __forceinline__ void rcp_pair_sub1_fmax(float d0, float d1, float& r0, float& r1, float dmax) {
    uint32_t rs, t0, t1, t2, t3, t4, t5, t6;
    __asm__ volatile(
        "v_mov_b32 %[t0], 0x7e800000\n\t"
        "v_cmp_lt_f32_e64 vcc, %[t0], %[dm]\n\t"
        "s_cbranch_vccnz .Lrare_%=\n\t"
        ".subsection 1\n"
        ".Lrare_%=:\n\t"
        RARE_ONE_ASM("d0", "r0")
        RARE_ONE_ASM("d1", "r1")
        "s_branch .Lret_%=\n\t"
        ".subsection 0\n"
        ".Lret_%=:\n\t"
        : [r0] "+&v"(r0), [r1] "+&v"(r1),
          [rs] "=&v"(rs), [t0] "=&v"(t0), [t1] "=&v"(t1), [t2] "=&v"(t2),
          [t3] "=&v"(t3), [t4] "=&v"(t4), [t5] "=&v"(t5), [t6] "=&v"(t6)
        : [d0] "v"(d0), [d1] "v"(d1), [dm] "v"(dmax)
        : "vcc"
    );
}

static __device__ __forceinline__ f32x2 pk_fma(f32x2 a, f32x2 b, f32x2 c) {
    f32x2 r;
    __asm__("v_pk_fma_f32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
    return r;
}

static __device__ __forceinline__ uint32_t pack_bf16_pair_perm(float a, float b) {
    uint32_t ba = __float_as_uint(a), bb = __float_as_uint(b);
    uint32_t ra = (a == a) ? (ba + 0x7fffu + ((ba >> 16) & 1u)) : 0x7fff0000u;
    uint32_t rb = (b == b) ? (bb + 0x7fffu + ((bb >> 16) & 1u)) : 0x7fff0000u;
    return __builtin_amdgcn_perm(rb, ra, 0x07060302u);
}

// Bank-conflict-free LDS swizzles for 64x64 INT8 A, 64x256 INT8 B, and 32x64 BF16 epilogue.
static __device__ __forceinline__ int idx_qx64_st(int r, int c) {
    return (r << 3) | (c ^ ((r >> 1) & 7));
}
static __device__ __forceinline__ int idx_w256_u4(int r, int c_u4) {
    return (r << 4) | (c_u4 ^ ((r & 7) << 1));
}
static __device__ __forceinline__ int idx_sout256_u2(int r32, int slot16) {
    return (r32 << 4) | (slot16 ^ ((r32 & 7) << 1) ^ ((r32 >> 3) & 1));
}

template <bool PER_CHANNEL, bool STATIC_SQ>
__global__ void __launch_bounds__(256, 1)
gate_up_kernel(
    const int8_t* __restrict__ QX,
    const float* __restrict__ XS,
    const int8_t* __restrict__ WG,
    const float* __restrict__ WGS,
    const int8_t* __restrict__ WU,
    const float* __restrict__ WUS,
    uint16_t* __restrict__ Hidden,
    const int32_t* __restrict__ Experts,
    const int32_t* __restrict__ Starts,
    const int32_t* __restrict__ Ends,
    int tile_base,
    int active_tiles,
    int skip_expert
) {
    constexpr int DH = 256, DE = 2560, BM = 64, BN = 256;
    const int local_tile = blockIdx.y * 2 + (blockIdx.x & 1);
    const int col_tile = blockIdx.x >> 1;
    if (local_tile >= active_tiles || col_tile >= 10) return;
    const int expert = Experts[tile_base + local_tile];
    if (expert < 0 || expert == skip_expert) return;
    const int raw_rows = Ends[tile_base + local_tile] - Starts[tile_base + local_tile];
    const int valid_rows = raw_rows < BM ? raw_rows : BM;
    if (valid_rows <= 0) return;

    const int tid = threadIdx.x, wave_id = tid >> 6, lane = tid & 63;

    __shared__ struct {
        v2u32 s_QX[512];
        union {
            v4u32 s_W[1024];
            v2u32 s_out[4][512];
        };
    } smem;

    const int qx_r = tid >> 2, qx_cu4 = tid & 3;
    const v4u32* __restrict__ qx_u4 = reinterpret_cast<const v4u32*>(QX + (int64_t)local_tile * BM * DH) + qx_r * 16 + qx_cu4;
    const int64_t w_exp_off = (int64_t)expert * DH * DE + col_tile * BN;
    const int w_r0 = tid >> 4, w_cu4 = tid & 15;
    const v4u32* __restrict__ wg_u4 = reinterpret_cast<const v4u32*>(WG + w_exp_off) + w_cu4;
    const v4u32* __restrict__ wu_u4 = reinterpret_cast<const v4u32*>(WU + w_exp_off) + w_cu4;
    constexpr int W_STRIDE_U4 = DE / 16;

    i32x4 gate_acc[4][4], up_acc[4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            gate_acc[mi][ni] = {0, 0, 0, 0};
            up_acc[mi][ni] = {0, 0, 0, 0};
        }
    }

    const int lane_m = lane & 15, lane_kg = lane >> 4, ds_r = (lane >> 1) & 31, ds_half = lane & 1;
    int ds_off_0 = idx_w256_u4(ds_r, (wave_id * 2 + 0) * 2 + ds_half);
    int ds_off_1 = idx_w256_u4(ds_r, (wave_id * 2 + 1) * 2 + ds_half);
    uint32_t qx_p0 = (uint32_t)(uintptr_t)LDS_PTR(&smem.s_QX[idx_qx64_st(lane_m, 0 + lane_kg)]);
    uint32_t qx_p1 = (uint32_t)(uintptr_t)LDS_PTR(&smem.s_QX[idx_qx64_st(lane_m, 4 + lane_kg)]);

    v4u32 pq = qx_u4[0];
    v4u32 pg[4], pu[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) pg[p] = wg_u4[(w_r0 + p * 16) * W_STRIDE_U4];

    #pragma unroll
    for (int k_step = 0; k_step < 4; ++k_step) {
        smem.s_QX[idx_qx64_st(qx_r, qx_cu4 * 2 + 0)] = {pq[0], pq[1]};
        smem.s_QX[idx_qx64_st(qx_r, qx_cu4 * 2 + 1)] = {pq[2], pq[3]};
        #pragma unroll
        for (int p = 0; p < 4; ++p) smem.s_W[(p >> 1) * 512 + idx_w256_u4((p & 1) * 16 + w_r0, w_cu4)] = pg[p];
        __syncthreads();

        #pragma unroll
        for (int p = 0; p < 4; ++p) pu[p] = wu_u4[(k_step * 64 + w_r0 + p * 16) * W_STRIDE_U4];

        #if defined(__gfx936__)
        i32x4 ab0, cd0, ab1, cd1;
        __asm__ volatile(
            "ds_read2st64_b64 %[ab0], %[p0] offset0:0 offset1:2\n\t"
            "ds_read2st64_b64 %[cd0], %[p0] offset0:4 offset1:6\n\t"
            "ds_read2st64_b64 %[ab1], %[p1] offset0:0 offset1:2\n\t"
            "ds_read2st64_b64 %[cd1], %[p1] offset0:4 offset1:6\n\t"
            : [ab0] "=&v"(ab0), [cd0] "=&v"(cd0), [ab1] "=&v"(ab1), [cd1] "=&v"(cd1)
            : [p0] "v"(qx_p0), [p1] "v"(qx_p1)
        );
        i32x4 b00 = __builtin_hcu_ds_read_m32x32_i8(LDS_PTR(&smem.s_W[0 * 512 + ds_off_0]));
        i32x4 b01 = __builtin_hcu_ds_read_m32x32_i8(LDS_PTR(&smem.s_W[0 * 512 + ds_off_1]));
        i32x4 b10 = __builtin_hcu_ds_read_m32x32_i8(LDS_PTR(&smem.s_W[1 * 512 + ds_off_0]));
        i32x4 b11 = __builtin_hcu_ds_read_m32x32_i8(LDS_PTR(&smem.s_W[1 * 512 + ds_off_1]));
        i32x2 a0[4] = {{ab0[0], ab0[1]}, {ab0[2], ab0[3]}, {cd0[0], cd0[1]}, {cd0[2], cd0[3]}};
        i32x2 a1[4] = {{ab1[0], ab1[1]}, {ab1[2], ab1[3]}, {cd1[0], cd1[1]}, {cd1[2], cd1[3]}};
        __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        i32x2 bg0 = {b00[0], b00[1]}, bg1 = {b00[2], b00[3]}, bg2 = {b01[0], b01[1]}, bg3 = {b01[2], b01[3]};
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            gate_acc[mi][0] = __builtin_hcu_mmac_i32_16x16x32_i8(a0[mi], bg0, gate_acc[mi][0]);
            gate_acc[mi][1] = __builtin_hcu_mmac_i32_16x16x32_i8(a0[mi], bg1, gate_acc[mi][1]);
            gate_acc[mi][2] = __builtin_hcu_mmac_i32_16x16x32_i8(a0[mi], bg2, gate_acc[mi][2]);
            gate_acc[mi][3] = __builtin_hcu_mmac_i32_16x16x32_i8(a0[mi], bg3, gate_acc[mi][3]);
        }
        i32x2 bg4 = {b10[0], b10[1]}, bg5 = {b10[2], b10[3]}, bg6 = {b11[0], b11[1]}, bg7 = {b11[2], b11[3]};
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            gate_acc[mi][0] = __builtin_hcu_mmac_i32_16x16x32_i8(a1[mi], bg4, gate_acc[mi][0]);
            gate_acc[mi][1] = __builtin_hcu_mmac_i32_16x16x32_i8(a1[mi], bg5, gate_acc[mi][1]);
            gate_acc[mi][2] = __builtin_hcu_mmac_i32_16x16x32_i8(a1[mi], bg6, gate_acc[mi][2]);
            gate_acc[mi][3] = __builtin_hcu_mmac_i32_16x16x32_i8(a1[mi], bg7, gate_acc[mi][3]);
        }
        __syncthreads();

        #pragma unroll
        for (int p = 0; p < 4; ++p) smem.s_W[(p >> 1) * 512 + idx_w256_u4((p & 1) * 16 + w_r0, w_cu4)] = pu[p];
        __syncthreads();

        if (k_step + 1 < 4) {
            pq = qx_u4[(k_step + 1) * 4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) pg[p] = wg_u4[((k_step + 1) * 64 + w_r0 + p * 16) * W_STRIDE_U4];
        }
        i32x4 u00 = __builtin_hcu_ds_read_m32x32_i8(LDS_PTR(&smem.s_W[0 * 512 + ds_off_0]));
        i32x4 u01 = __builtin_hcu_ds_read_m32x32_i8(LDS_PTR(&smem.s_W[0 * 512 + ds_off_1]));
        i32x4 u10 = __builtin_hcu_ds_read_m32x32_i8(LDS_PTR(&smem.s_W[1 * 512 + ds_off_0]));
        i32x4 u11 = __builtin_hcu_ds_read_m32x32_i8(LDS_PTR(&smem.s_W[1 * 512 + ds_off_1]));
        __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        i32x2 bu0 = {u00[0], u00[1]}, bu1 = {u00[2], u00[3]}, bu2 = {u01[0], u01[1]}, bu3 = {u01[2], u01[3]};
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            up_acc[mi][0] = __builtin_hcu_mmac_i32_16x16x32_i8(a0[mi], bu0, up_acc[mi][0]);
            up_acc[mi][1] = __builtin_hcu_mmac_i32_16x16x32_i8(a0[mi], bu1, up_acc[mi][1]);
            up_acc[mi][2] = __builtin_hcu_mmac_i32_16x16x32_i8(a0[mi], bu2, up_acc[mi][2]);
            up_acc[mi][3] = __builtin_hcu_mmac_i32_16x16x32_i8(a0[mi], bu3, up_acc[mi][3]);
        }
        i32x2 bu4 = {u10[0], u10[1]}, bu5 = {u10[2], u10[3]}, bu6 = {u11[0], u11[1]}, bu7 = {u11[2], u11[3]};
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            up_acc[mi][0] = __builtin_hcu_mmac_i32_16x16x32_i8(a1[mi], bu4, up_acc[mi][0]);
            up_acc[mi][1] = __builtin_hcu_mmac_i32_16x16x32_i8(a1[mi], bu5, up_acc[mi][1]);
            up_acc[mi][2] = __builtin_hcu_mmac_i32_16x16x32_i8(a1[mi], bu6, up_acc[mi][2]);
            up_acc[mi][3] = __builtin_hcu_mmac_i32_16x16x32_i8(a1[mi], bu7, up_acc[mi][3]);
        }
        #endif
        __syncthreads();
    }

    float sx[4];
    if constexpr (STATIC_SQ) {
        float sa = XS[expert];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            sx[mi] = ((mi * 16 + lane_m) < valid_rows) ? sa : 0.0f;
        }
    } else {
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            sx[mi] = ((mi * 16 + lane_m) < valid_rows) ? XS[(int64_t)local_tile * BM + mi * 16 + lane_m] : 0.0f;
        }
    }

    f32x2 gs_p[4][2], us_p[4][2];
    if constexpr (PER_CHANNEL) {
        const float* wgs_e = WGS + (int64_t)expert * DE + col_tile * BN + wave_id * 64 + lane_kg;
        const float* wus_e = WUS + (int64_t)expert * DE + col_tile * BN + wave_id * 64 + lane_kg;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            gs_p[ni][0] = {wgs_e[ni * 16 + 0], wgs_e[ni * 16 + 4]};
            gs_p[ni][1] = {wgs_e[ni * 16 + 8], wgs_e[ni * 16 + 12]};
            us_p[ni][0] = {wus_e[ni * 16 + 0], wus_e[ni * 16 + 4]};
            us_p[ni][1] = {wus_e[ni * 16 + 8], wus_e[ni * 16 + 12]};
        }
    } else {
        float gs_s = WGS[expert];
        float us_s = WUS[expert];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            gs_p[ni][0] = {gs_s, gs_s};
            gs_p[ni][1] = {gs_s, gs_s};
            us_p[ni][0] = {us_s, us_s};
            us_p[ni][1] = {us_s, us_s};
        }
    }

    const float c17 = __uint_as_float(0x3fd9db23u);
    const float l2e = __uint_as_float(0x3fb8aa3bu);
    const f32x2 c17_2 = {c17, c17}, ml2e_2 = {-l2e, -l2e}, one_2 = {1.0f, 1.0f};
    v2u32* wave_sout = smem.s_out[wave_id];
    const v4u32* wave_sout_u4 = reinterpret_cast<const v4u32*>(wave_sout);
    v4u32* hidden_u4 = reinterpret_cast<v4u32*>(Hidden + (int64_t)local_tile * BM * DE + col_tile * BN);
    const int sr = lane >> 2, ni_l = lane & 3;

    #pragma unroll
    for (int mb = 0; mb < 2; ++mb) {
        #pragma unroll
        for (int ml = 0; ml < 2; ++ml) {
            int mi = mb * 2 + ml;
            f32x2 sx2 = {sx[mi], sx[mi]};
            int r32 = ml * 16 + lane_m;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                f32x2 gf0 = {(float)gate_acc[mi][ni][0], (float)gate_acc[mi][ni][1]};
                f32x2 gf1 = {(float)gate_acc[mi][ni][2], (float)gate_acc[mi][ni][3]};
                f32x2 uf0 = {(float)up_acc[mi][ni][0],   (float)up_acc[mi][ni][1]};
                f32x2 uf1 = {(float)up_acc[mi][ni][2],   (float)up_acc[mi][ni][3]};
                gf0 = gf0 * sx2; gf0 = gf0 * gs_p[ni][0];
                gf1 = gf1 * sx2; gf1 = gf1 * gs_p[ni][1];
                uf0 = uf0 * sx2; uf0 = uf0 * us_p[ni][0];
                uf1 = uf1 * sx2; uf1 = uf1 * us_p[ni][1];
                f32x2 g01 = {fminf(gf0[0], 7.0f), fminf(gf0[1], 7.0f)};
                f32x2 g23 = {fminf(gf1[0], 7.0f), fminf(gf1[1], 7.0f)};
                f32x2 u01 = {1.0f - __builtin_amdgcn_fmed3f(-uf0[0], -7.0f, 7.0f), 1.0f - __builtin_amdgcn_fmed3f(-uf0[1], -7.0f, 7.0f)};
                f32x2 u23 = {1.0f - __builtin_amdgcn_fmed3f(-uf1[0], -7.0f, 7.0f), 1.0f - __builtin_amdgcn_fmed3f(-uf1[1], -7.0f, 7.0f)};
                f32x2 xe01 = (g01 * c17_2) * ml2e_2;
                f32x2 xe23 = (g23 * c17_2) * ml2e_2;
                f32x2 d01 = one_2 + f32x2{__builtin_amdgcn_exp2f(xe01[0]), __builtin_amdgcn_exp2f(xe01[1])};
                f32x2 d23 = one_2 + f32x2{__builtin_amdgcn_exp2f(xe23[0]), __builtin_amdgcn_exp2f(xe23[1])};
                f32x2 r01 = {__builtin_amdgcn_rcpf(d01[0]), __builtin_amdgcn_rcpf(d01[1])};
                f32x2 r23 = {__builtin_amdgcn_rcpf(d23[0]), __builtin_amdgcn_rcpf(d23[1])};
                f32x2 rem01 = {fmaf(-d01[0], r01[0], 1.0f), fmaf(-d01[1], r01[1], 1.0f)};
                f32x2 rem23 = {fmaf(-d23[0], r23[0], 1.0f), fmaf(-d23[1], r23[1], 1.0f)};
                r01 = pk_fma(rem01, r01, r01);
                r23 = pk_fma(rem23, r23, r23);
                float rr0 = r01[0], rr1 = r01[1], rr2 = r23[0], rr3 = r23[1];
                rcp_pair_sub1_fmax(d01[0], d01[1], rr0, rr1, fmaxf(d01[0], d01[1]));
                rcp_pair_sub1_fmax(d23[0], d23[1], rr2, rr3, fmaxf(d23[0], d23[1]));
                f32x2 s01 = {fmaxf(0.0f, rr0), fmaxf(0.0f, rr1)};
                f32x2 s23 = {fmaxf(0.0f, rr2), fmaxf(0.0f, rr3)};
                f32x2 out01 = (g01 * s01) * u01;
                f32x2 out23 = (g23 * s23) * u23;
                wave_sout[idx_sout256_u2(r32, ni * 4 + lane_kg)] = {
                    pack_bf16_pair_perm(out01[0], out01[1]),
                    pack_bf16_pair_perm(out23[0], out23[1])
                };
            }
        }
        __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int r32 = sr + p * 16, r_tile = mb * 32 + r32;
            if (r_tile < valid_rows) {
                v4u32 q01 = wave_sout_u4[idx_sout256_u2(r32, ni_l * 4 + 0) >> 1];
                v4u32 q23 = wave_sout_u4[idx_sout256_u2(r32, ni_l * 4 + 2) >> 1];
                bool flip = ((r32 >> 3) & 1) != 0;
                uint32_t k0 = flip ? q01[2] : q01[0], k1 = flip ? q01[3] : q01[1];
                uint32_t k2 = flip ? q01[0] : q01[2], k3 = flip ? q01[1] : q01[3];
                uint32_t k4 = flip ? q23[2] : q23[0], k5 = flip ? q23[3] : q23[1];
                uint32_t k6 = flip ? q23[0] : q23[2], k7 = flip ? q23[1] : q23[3];
                int base_u4 = r_tile * 320 + wave_id * 8 + ni_l * 2;
                hidden_u4[base_u4 + 0] = {
                    __builtin_amdgcn_perm(k2, k0, 0x05040100u),
                    __builtin_amdgcn_perm(k6, k4, 0x05040100u),
                    __builtin_amdgcn_perm(k2, k0, 0x07060302u),
                    __builtin_amdgcn_perm(k6, k4, 0x07060302u)
                };
                hidden_u4[base_u4 + 1] = {
                    __builtin_amdgcn_perm(k3, k1, 0x05040100u),
                    __builtin_amdgcn_perm(k7, k5, 0x05040100u),
                    __builtin_amdgcn_perm(k3, k1, 0x07060302u),
                    __builtin_amdgcn_perm(k7, k5, 0x07060302u)
                };
            }
        }
    }
}

template <typename ProbT>
static __device__ __forceinline__ float read_prob_f32(ProbT v);

template <>
__device__ __forceinline__ float read_prob_f32<uint16_t>(uint16_t v) {
    return __uint_as_float(((uint32_t)v) << 16);
}

template <>
__device__ __forceinline__ float read_prob_f32<float>(float v) {
    return v;
}

template <bool PER_CHANNEL, typename ProbT>
__global__ void __launch_bounds__(256, 2)
down_kernel(
    const int8_t* __restrict__ QH,
    const float* __restrict__ SH,
    const int8_t* __restrict__ WD,
    const float* __restrict__ WDS,
    uint16_t* __restrict__ Output,
    const ProbT* __restrict__ Prob,
    const int32_t* __restrict__ Route,
    const int32_t* __restrict__ Experts,
    const int32_t* __restrict__ Starts,
    const int32_t* __restrict__ Ends,
    int tile_base,
    int active_tiles,
    int skip_expert
) {
    constexpr int DH = 256, DE = 2560, BM = 64, BN = 256;
    const int local_tile = blockIdx.x;
    if (local_tile >= active_tiles) return;
    const int expert = Experts[tile_base + local_tile];
    if (expert < 0 || expert == skip_expert) return;
    const int start = Starts[tile_base + local_tile];
    const int raw_rows = Ends[tile_base + local_tile] - start;
    const int valid_rows = raw_rows < BM ? raw_rows : BM;
    if (valid_rows <= 0) return;

    const int tid = threadIdx.x, wave_id = tid >> 6, lane = tid & 63;

    __shared__ struct {
        v2u32 s_QX[512];
        union {
            v4u32 s_W[1024];
            v2u32 s_out[4][512];
        };
    } smem;

    const int qx_r = tid >> 2, qx_cu4 = tid & 3;
    const v4u32* __restrict__ qx_u4 = reinterpret_cast<const v4u32*>(QH + (int64_t)local_tile * BM * DE) + qx_r * 160 + qx_cu4;
    const int w_r0 = tid >> 4, w_cu4 = tid & 15;
    const v4u32* __restrict__ wd_u4 = reinterpret_cast<const v4u32*>(WD + (int64_t)expert * DE * DH) + w_cu4;
    constexpr int W_STRIDE_U4 = DH / 16;

    i32x4 acc[4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) acc[mi][ni] = {0, 0, 0, 0};
    }

    const int lane_m = lane & 15, lane_kg = lane >> 4, ds_r = (lane >> 1) & 31, ds_half = lane & 1;
    int ds_off_0 = idx_w256_u4(ds_r, (wave_id * 2 + 0) * 2 + ds_half);
    int ds_off_1 = idx_w256_u4(ds_r, (wave_id * 2 + 1) * 2 + ds_half);
    uint32_t qx_p0 = (uint32_t)(uintptr_t)LDS_PTR(&smem.s_QX[idx_qx64_st(lane_m, 0 + lane_kg)]);
    uint32_t qx_p1 = (uint32_t)(uintptr_t)LDS_PTR(&smem.s_QX[idx_qx64_st(lane_m, 4 + lane_kg)]);

    v4u32 pq = qx_u4[0];
    v4u32 pw[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) pw[p] = wd_u4[(w_r0 + p * 16) * W_STRIDE_U4];

    for (int k_step = 0; k_step < 40; ++k_step) {
        smem.s_QX[idx_qx64_st(qx_r, qx_cu4 * 2 + 0)] = {pq[0], pq[1]};
        smem.s_QX[idx_qx64_st(qx_r, qx_cu4 * 2 + 1)] = {pq[2], pq[3]};
        #pragma unroll
        for (int p = 0; p < 4; ++p) smem.s_W[(p >> 1) * 512 + idx_w256_u4((p & 1) * 16 + w_r0, w_cu4)] = pw[p];
        __syncthreads();

        if (k_step + 1 < 40) {
            pq = qx_u4[(k_step + 1) * 4];
            int kb = (k_step + 1) * 64;
            #pragma unroll
            for (int p = 0; p < 4; ++p) pw[p] = wd_u4[(kb + w_r0 + p * 16) * W_STRIDE_U4];
        }
        #if defined(__gfx936__)
        {
            i32x4 ab, cd;
            __asm__ volatile(
                "ds_read2st64_b64 %[ab], %[p] offset0:0 offset1:2\n\t"
                "ds_read2st64_b64 %[cd], %[p] offset0:4 offset1:6\n\t"
                : [ab] "=&v"(ab), [cd] "=&v"(cd) : [p] "v"(qx_p0));
            i32x4 b0 = __builtin_hcu_ds_read_m32x32_i8(LDS_PTR(&smem.s_W[0 * 512 + ds_off_0]));
            i32x4 b1 = __builtin_hcu_ds_read_m32x32_i8(LDS_PTR(&smem.s_W[0 * 512 + ds_off_1]));
            i32x2 af[4] = {{ab[0], ab[1]}, {ab[2], ab[3]}, {cd[0], cd[1]}, {cd[2], cd[3]}};
            i32x2 bb0 = {b0[0], b0[1]}, bb1 = {b0[2], b0[3]}, bb2 = {b1[0], b1[1]}, bb3 = {b1[2], b1[3]};
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                acc[mi][0] = __builtin_hcu_mmac_i32_16x16x32_i8(af[mi], bb0, acc[mi][0]);
                acc[mi][1] = __builtin_hcu_mmac_i32_16x16x32_i8(af[mi], bb1, acc[mi][1]);
                acc[mi][2] = __builtin_hcu_mmac_i32_16x16x32_i8(af[mi], bb2, acc[mi][2]);
                acc[mi][3] = __builtin_hcu_mmac_i32_16x16x32_i8(af[mi], bb3, acc[mi][3]);
            }
        }
        {
            i32x4 ab, cd;
            __asm__ volatile(
                "ds_read2st64_b64 %[ab], %[p] offset0:0 offset1:2\n\t"
                "ds_read2st64_b64 %[cd], %[p] offset0:4 offset1:6\n\t"
                : [ab] "=&v"(ab), [cd] "=&v"(cd) : [p] "v"(qx_p1));
            i32x4 b0 = __builtin_hcu_ds_read_m32x32_i8(LDS_PTR(&smem.s_W[1 * 512 + ds_off_0]));
            i32x4 b1 = __builtin_hcu_ds_read_m32x32_i8(LDS_PTR(&smem.s_W[1 * 512 + ds_off_1]));
            i32x2 af[4] = {{ab[0], ab[1]}, {ab[2], ab[3]}, {cd[0], cd[1]}, {cd[2], cd[3]}};
            i32x2 bb0 = {b0[0], b0[1]}, bb1 = {b0[2], b0[3]}, bb2 = {b1[0], b1[1]}, bb3 = {b1[2], b1[3]};
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                acc[mi][0] = __builtin_hcu_mmac_i32_16x16x32_i8(af[mi], bb0, acc[mi][0]);
                acc[mi][1] = __builtin_hcu_mmac_i32_16x16x32_i8(af[mi], bb1, acc[mi][1]);
                acc[mi][2] = __builtin_hcu_mmac_i32_16x16x32_i8(af[mi], bb2, acc[mi][2]);
                acc[mi][3] = __builtin_hcu_mmac_i32_16x16x32_i8(af[mi], bb3, acc[mi][3]);
            }
        }
        #endif
        __syncthreads();
    }

    float sx[4], pr[4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        int r = mi * 16 + lane_m;
        bool v = r < valid_rows;
        sx[mi] = v ? SH[(int64_t)local_tile * BM + r] : 1.0f;
        pr[mi] = v ? read_prob_f32(Prob[start + r]) : 0.0f;
    }

    f32x2 ws_p[4][2];
    if constexpr (PER_CHANNEL) {
        const float* wds_e = WDS + (int64_t)expert * DH + wave_id * 64 + lane_kg;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            ws_p[ni][0] = {wds_e[ni * 16 + 0], wds_e[ni * 16 + 4]};
            ws_p[ni][1] = {wds_e[ni * 16 + 8], wds_e[ni * 16 + 12]};
        }
    } else {
        float ws_s = WDS[expert];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            ws_p[ni][0] = {ws_s, ws_s};
            ws_p[ni][1] = {ws_s, ws_s};
        }
    }

    v2u32* wave_sout = smem.s_out[wave_id];
    const v4u32* wave_sout_u4 = reinterpret_cast<const v4u32*>(wave_sout);
    v4u32* out_u4 = reinterpret_cast<v4u32*>(Output);
    const int sr = lane >> 2, ni_l = lane & 3;

    #pragma unroll
    for (int mb = 0; mb < 2; ++mb) {
        #pragma unroll
        for (int ml = 0; ml < 2; ++ml) {
            int mi = mb * 2 + ml;
            f32x2 sx2 = {sx[mi], sx[mi]}, pr2 = {pr[mi], pr[mi]};
            int r32 = ml * 16 + lane_m;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                f32x2 f0 = {(float)acc[mi][ni][0], (float)acc[mi][ni][1]};
                f32x2 f1 = {(float)acc[mi][ni][2], (float)acc[mi][ni][3]};
                f0 = ((f0 * sx2) * ws_p[ni][0]) * pr2;
                f1 = ((f1 * sx2) * ws_p[ni][1]) * pr2;
                wave_sout[idx_sout256_u2(r32, ni * 4 + lane_kg)] = {
                    pack_bf16_pair_perm(f0[0], f0[1]),
                    pack_bf16_pair_perm(f1[0], f1[1])
                };
            }
        }
        __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int r32 = sr + p * 16, r_tile = mb * 32 + r32;
            if (r_tile < valid_rows) {
                int64_t route = (int64_t)Route[start + r_tile];
                if (route >= 0) {
                    v4u32 q01 = wave_sout_u4[idx_sout256_u2(r32, ni_l * 4 + 0) >> 1];
                    v4u32 q23 = wave_sout_u4[idx_sout256_u2(r32, ni_l * 4 + 2) >> 1];
                    bool flip = ((r32 >> 3) & 1) != 0;
                    uint32_t k0 = flip ? q01[2] : q01[0], k1 = flip ? q01[3] : q01[1];
                    uint32_t k2 = flip ? q01[0] : q01[2], k3 = flip ? q01[1] : q01[3];
                    uint32_t k4 = flip ? q23[2] : q23[0], k5 = flip ? q23[3] : q23[1];
                    uint32_t k6 = flip ? q23[0] : q23[2], k7 = flip ? q23[1] : q23[3];
                    int64_t base_u4 = route * 32 + wave_id * 8 + ni_l * 2;
                    out_u4[base_u4 + 0] = {
                        __builtin_amdgcn_perm(k2, k0, 0x05040100u),
                        __builtin_amdgcn_perm(k6, k4, 0x05040100u),
                        __builtin_amdgcn_perm(k2, k0, 0x07060302u),
                        __builtin_amdgcn_perm(k6, k4, 0x07060302u)
                    };
                    out_u4[base_u4 + 1] = {
                        __builtin_amdgcn_perm(k3, k1, 0x05040100u),
                        __builtin_amdgcn_perm(k7, k5, 0x05040100u),
                        __builtin_amdgcn_perm(k3, k1, 0x07060302u),
                        __builtin_amdgcn_perm(k7, k5, 0x07060302u)
                    };
                }
            }
        }
    }
}

void quantize_dynamic_down_tiles(
    torch::Tensor X,
    torch::Tensor Q,
    torch::Tensor Scale,
    torch::Tensor Experts,
    torch::Tensor Starts,
    torch::Tensor Ends,
    torch::Tensor Inverse,
    int64_t tile_base,
    int64_t active,
    int64_t BM,
    int64_t pack_k
) {
    check_device(X, {Q, Scale, Experts, Starts, Ends, Inverse});
    TORCH_CHECK(tile_base >= 0 && active >= 0 && tile_base <= INT_MAX && active <= INT_MAX / 64 &&
                Experts.dim() == 1 && Experts.is_contiguous() && Starts.is_contiguous() && Ends.is_contiguous() &&
                Experts.numel() >= tile_base + active && Starts.numel() >= tile_base + active &&
                Ends.numel() >= tile_base + active, "invalid routing tile range");
    if (active == 0) return;
    TORCH_CHECK(X.is_cuda() && X.scalar_type() == at::kBFloat16 && X.is_contiguous(), "X must be contiguous GPU BF16");
    TORCH_CHECK(Q.is_cuda() && Q.scalar_type() == at::kChar && Q.is_contiguous(), "Q must be contiguous GPU INT8");
    TORCH_CHECK(Scale.is_cuda() && Scale.scalar_type() == at::kFloat && Scale.is_contiguous(), "Scale must be contiguous GPU FP32");
    TORCH_CHECK(Inverse.is_cuda() && Inverse.scalar_type() == at::kFloat && Inverse.is_contiguous(), "Inverse must be contiguous GPU FP32");
    TORCH_CHECK(X.size(1) == 2560 && Q.size(1) == 2560 && Inverse.size(1) == 2560, "D must be 2560");
    TORCH_CHECK(BM > 0 && (BM % 16 == 0), "BM must be positive multiple of 16");
    TORCH_CHECK(BM <= INT_MAX / active && X.size(0) >= active * BM && Q.size(0) >= active * BM &&
                Scale.numel() >= active * BM, "down tile buffers too small");
    TORCH_CHECK(pack_k == 0 || pack_k == 64 || pack_k == 128, "pack_k must be 0, 64, or 128");

    c10::OptionalDeviceGuard guard(X.device());
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();

    if (pack_k == 64) {
        quantize_dynamic_down_tiles_kernel<8, 64><<<dim3((unsigned)active), dim3(512), 0, stream>>>(
            reinterpret_cast<const uint16_t*>(X.data_ptr()),
            Q.data_ptr<int8_t>(),
            Scale.data_ptr<float>(),
            Experts.data_ptr<int32_t>(),
            Starts.data_ptr<int32_t>(),
            Ends.data_ptr<int32_t>(),
            Inverse.data_ptr<float>(),
            (int)tile_base,
            (int)BM
        );
    } else if (pack_k == 128) {
        quantize_dynamic_down_tiles_kernel<8, 128><<<dim3((unsigned)active), dim3(512), 0, stream>>>(
            reinterpret_cast<const uint16_t*>(X.data_ptr()),
            Q.data_ptr<int8_t>(),
            Scale.data_ptr<float>(),
            Experts.data_ptr<int32_t>(),
            Starts.data_ptr<int32_t>(),
            Ends.data_ptr<int32_t>(),
            Inverse.data_ptr<float>(),
            (int)tile_base,
            (int)BM
        );
    } else {
        quantize_dynamic_down_tiles_kernel<8, 0><<<dim3((unsigned)active), dim3(512), 0, stream>>>(
            reinterpret_cast<const uint16_t*>(X.data_ptr()),
            Q.data_ptr<int8_t>(),
            Scale.data_ptr<float>(),
            Experts.data_ptr<int32_t>(),
            Starts.data_ptr<int32_t>(),
            Ends.data_ptr<int32_t>(),
            Inverse.data_ptr<float>(),
            (int)tile_base,
            (int)BM
        );
    }
}

void gate_up(
    torch::Tensor QX,
    torch::Tensor XS,
    torch::Tensor WG,
    torch::Tensor WGS,
    torch::Tensor WU,
    torch::Tensor WUS,
    torch::Tensor Hidden,
    torch::Tensor Experts,
    torch::Tensor Starts,
    torch::Tensor Ends,
    int64_t tile_base,
    int64_t active,
    bool per_channel,
    bool static_sq,
    int64_t skip_expert
) {
    check_device(QX, {XS, WG, WGS, WU, WUS, Hidden, Experts, Starts, Ends});
    TORCH_CHECK(tile_base >= 0 && active >= 0 && tile_base <= INT_MAX && active <= INT_MAX / 64 &&
                Experts.dim() == 1 && Experts.is_contiguous() && Starts.is_contiguous() && Ends.is_contiguous() &&
                Experts.numel() >= tile_base + active && Starts.numel() >= tile_base + active &&
                Ends.numel() >= tile_base + active, "invalid routing tile range");
    if (active == 0) return;
    TORCH_CHECK(QX.is_cuda() && QX.scalar_type() == at::kChar && QX.is_contiguous(), "QX must be contiguous GPU INT8");
    TORCH_CHECK(XS.is_cuda() && XS.scalar_type() == at::kFloat && XS.is_contiguous(), "XS must be contiguous GPU FP32");
    TORCH_CHECK(WG.is_cuda() && WG.scalar_type() == at::kChar && WG.is_contiguous(), "WG must be contiguous GPU INT8");
    TORCH_CHECK(WGS.is_cuda() && WGS.scalar_type() == at::kFloat && WGS.is_contiguous(), "WGS must be contiguous GPU FP32");
    TORCH_CHECK(WU.is_cuda() && WU.scalar_type() == at::kChar && WU.is_contiguous(), "WU must be contiguous GPU INT8");
    TORCH_CHECK(WUS.is_cuda() && WUS.scalar_type() == at::kFloat && WUS.is_contiguous(), "WUS must be contiguous GPU FP32");
    TORCH_CHECK(Hidden.is_cuda() && Hidden.scalar_type() == at::kBFloat16 && Hidden.is_contiguous(), "Hidden must be contiguous GPU BF16");
    TORCH_CHECK(QX.size(1) == 256 && Hidden.size(1) == 2560, "GateUp requires DH=256, DE=2560");
    TORCH_CHECK(QX.size(0) >= active * 64 && Hidden.size(0) >= active * 64, "GateUp row buffer smaller than active*64");
    TORCH_CHECK(static_sq || XS.size(0) >= active * 64, "XS dynamic scale buffer smaller than active*64");

    TORCH_CHECK(WG.numel() % (256 * 2560) == 0 && WG.numel() == WU.numel(), "invalid gate/up weights");
    const auto expert_count = WG.numel() / (256 * 2560);
    TORCH_CHECK(WGS.numel() >= expert_count * (per_channel ? 2560 : 1) &&
                WUS.numel() >= expert_count * (per_channel ? 2560 : 1), "invalid expert scales");
    c10::OptionalDeviceGuard guard(QX.device());
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    dim3 grid(20u, (unsigned)((active + 1) / 2));

    const int8_t* qx_p = QX.data_ptr<int8_t>();
    const float* xs_p = XS.data_ptr<float>();
    const int8_t* wg_p = WG.data_ptr<int8_t>();
    const float* wgs_p = WGS.data_ptr<float>();
    const int8_t* wu_p = WU.data_ptr<int8_t>();
    const float* wus_p = WUS.data_ptr<float>();
    uint16_t* hid_p = reinterpret_cast<uint16_t*>(Hidden.data_ptr());
    const int32_t* exp_p = Experts.data_ptr<int32_t>();
    const int32_t* st_p = Starts.data_ptr<int32_t>();
    const int32_t* en_p = Ends.data_ptr<int32_t>();

    if (per_channel) {
        if (static_sq) {
            gate_up_kernel<true, true><<<grid, dim3(256), 0, stream>>>(
                qx_p, xs_p, wg_p, wgs_p, wu_p, wus_p, hid_p, exp_p, st_p, en_p,
                (int)tile_base, (int)active, (int)skip_expert
            );
        } else {
            gate_up_kernel<true, false><<<grid, dim3(256), 0, stream>>>(
                qx_p, xs_p, wg_p, wgs_p, wu_p, wus_p, hid_p, exp_p, st_p, en_p,
                (int)tile_base, (int)active, (int)skip_expert
            );
        }
    } else {
        if (static_sq) {
            gate_up_kernel<false, true><<<grid, dim3(256), 0, stream>>>(
                qx_p, xs_p, wg_p, wgs_p, wu_p, wus_p, hid_p, exp_p, st_p, en_p,
                (int)tile_base, (int)active, (int)skip_expert
            );
        } else {
            gate_up_kernel<false, false><<<grid, dim3(256), 0, stream>>>(
                qx_p, xs_p, wg_p, wgs_p, wu_p, wus_p, hid_p, exp_p, st_p, en_p,
                (int)tile_base, (int)active, (int)skip_expert
            );
        }
    }
}

void down_project_scatter(
    torch::Tensor QH,
    torch::Tensor SH,
    torch::Tensor WD,
    torch::Tensor WDS,
    torch::Tensor Output,
    torch::Tensor Prob,
    torch::Tensor Route,
    torch::Tensor Experts,
    torch::Tensor Starts,
    torch::Tensor Ends,
    int64_t tile_base,
    int64_t active,
    bool per_channel,
    int64_t skip_expert
) {
    check_device(QH, {SH, WD, WDS, Output, Prob, Route, Experts, Starts, Ends});
    TORCH_CHECK(tile_base >= 0 && active >= 0 && tile_base <= INT_MAX && active <= INT_MAX / 64 &&
                Experts.dim() == 1 && Experts.is_contiguous() && Starts.is_contiguous() && Ends.is_contiguous() &&
                Experts.numel() >= tile_base + active && Starts.numel() >= tile_base + active &&
                Ends.numel() >= tile_base + active, "invalid routing tile range");
    if (active == 0) return;
    TORCH_CHECK(QH.is_cuda() && QH.scalar_type() == at::kChar && QH.is_contiguous(), "QH must be contiguous GPU INT8");
    TORCH_CHECK(SH.is_cuda() && SH.scalar_type() == at::kFloat && SH.is_contiguous(), "SH must be contiguous GPU FP32");
    TORCH_CHECK(WD.is_cuda() && WD.scalar_type() == at::kChar && WD.is_contiguous(), "WD must be contiguous GPU INT8");
    TORCH_CHECK(WDS.is_cuda() && WDS.scalar_type() == at::kFloat && WDS.is_contiguous(), "WDS must be contiguous GPU FP32");
    TORCH_CHECK(Output.is_cuda() && Output.scalar_type() == at::kBFloat16 && Output.is_contiguous(), "Output must be contiguous GPU BF16");
    TORCH_CHECK(Prob.is_cuda() && Prob.is_contiguous() && (Prob.scalar_type() == at::kBFloat16 || Prob.scalar_type() == at::kFloat), "Prob must be contiguous GPU BF16 or FP32");
    TORCH_CHECK(Route.is_cuda() && Route.scalar_type() == at::kInt && Route.is_contiguous(), "Route must be contiguous GPU INT32");
    TORCH_CHECK(QH.size(1) == 2560 && Output.size(1) == 256, "Down requires DE=2560, DH=256");
    TORCH_CHECK(QH.size(0) >= active * 64 && SH.size(0) >= active * 64, "Down row buffer smaller than active*64");

    TORCH_CHECK(WD.numel() % (256 * 2560) == 0 &&
                WDS.numel() >= WD.numel() / (256 * 2560) * (per_channel ? 256 : 1) &&
                Prob.numel() == Route.numel(), "invalid down projection buffers");
    c10::OptionalDeviceGuard guard(QH.device());
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    dim3 grid((unsigned)active);

    const int8_t* qh_p = QH.data_ptr<int8_t>();
    const float* sh_p = SH.data_ptr<float>();
    const int8_t* wd_p = WD.data_ptr<int8_t>();
    const float* wds_p = WDS.data_ptr<float>();
    uint16_t* out_p = reinterpret_cast<uint16_t*>(Output.data_ptr());
    const int32_t* rt_p = Route.data_ptr<int32_t>();
    const int32_t* exp_p = Experts.data_ptr<int32_t>();
    const int32_t* st_p = Starts.data_ptr<int32_t>();
    const int32_t* en_p = Ends.data_ptr<int32_t>();

    if (Prob.scalar_type() == at::kBFloat16) {
        const uint16_t* pr_p = reinterpret_cast<const uint16_t*>(Prob.data_ptr());
        if (per_channel) {
            down_kernel<true, uint16_t><<<grid, dim3(256), 0, stream>>>(
                qh_p, sh_p, wd_p, wds_p, out_p, pr_p, rt_p, exp_p, st_p, en_p,
                (int)tile_base, (int)active, (int)skip_expert
            );
        } else {
            down_kernel<false, uint16_t><<<grid, dim3(256), 0, stream>>>(
                qh_p, sh_p, wd_p, wds_p, out_p, pr_p, rt_p, exp_p, st_p, en_p,
                (int)tile_base, (int)active, (int)skip_expert
            );
        }
    } else {
        const float* pr_p = Prob.data_ptr<float>();
        if (per_channel) {
            down_kernel<true, float><<<grid, dim3(256), 0, stream>>>(
                qh_p, sh_p, wd_p, wds_p, out_p, pr_p, rt_p, exp_p, st_p, en_p,
                (int)tile_base, (int)active, (int)skip_expert
            );
        } else {
            down_kernel<false, float><<<grid, dim3(256), 0, stream>>>(
                qh_p, sh_p, wd_p, wds_p, out_p, pr_p, rt_p, exp_p, st_p, en_p,
                (int)tile_base, (int)active, (int)skip_expert
            );
        }
    }
}


// ==================== M3 Kernels: RouteTiles, QuantIn, Fused GateUp+QuantDown ====================

static __device__ __forceinline__ int idx_qx_u2(int r, int c8) {
    return (r << 5) | (c8 ^ ((r & 7) << 1) ^ ((r >> 3) & 1));
}

static __device__ __forceinline__ int idx_qout(int r, int col_u32) {
    return (r << 6) | (col_u32 ^ ((r & 7) << 2) ^ (((r >> 3) & 1) << 1));
}

template <typename OffT>
__global__ void __launch_bounds__(1024)
route_cu_tiles_kernel(
    const OffT* __restrict__ offsets,
    int32_t* __restrict__ cu_tiles,
    int experts,
    int bm
) {
    __shared__ int32_t s_scan[1024];
    int tid = threadIdx.x;
    int32_t val = (tid < experts) ? (int32_t)((offsets[tid + 1] - offsets[tid] + bm - 1) / bm) : 0;
    s_scan[tid] = val;
    __syncthreads();
    for (int off = 1; off < 1024; off <<= 1) {
        int32_t add = (tid >= off) ? s_scan[tid - off] : 0;
        __syncthreads();
        val += add;
        s_scan[tid] = val;
        __syncthreads();
    }
    if (tid == 0) cu_tiles[0] = 0;
    if (tid < experts) cu_tiles[tid + 1] = val;
}

template <typename OffT>
__global__ void __launch_bounds__(256)
route_tile_meta_kernel(
    const OffT* __restrict__ offsets,
    const int32_t* __restrict__ cu_tiles,
    int32_t* __restrict__ tile_experts,
    int32_t* __restrict__ tile_starts,
    int32_t* __restrict__ tile_ends,
    int experts,
    int max_tiles,
    int bm
) {
    __shared__ int32_t s_cu[1025];
    for (int i = threadIdx.x; i <= experts; i += 256) {
        s_cu[i] = cu_tiles[i];
    }
    __syncthreads();
    int tile = blockIdx.x * 256 + threadIdx.x;
    if (tile >= max_tiles) return;
    int total = s_cu[experts];
    if (tile >= total) {
        tile_experts[tile] = -1;
        return;
    }
    int lo = 0, hi = experts;
    while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (s_cu[mid] <= tile) lo = mid; else hi = mid;
    }
    int32_t e_start = (int32_t)offsets[lo];
    int32_t e_end = (int32_t)offsets[lo + 1];
    tile_experts[tile] = lo;
    tile_starts[tile] = e_start + (tile - s_cu[lo]) * bm;
    tile_ends[tile] = e_end;
}

template <int NUM_WAVES, typename GatherT>
__global__ void __launch_bounds__(NUM_WAVES * 64)
quantize_in_tiles_kernel(
    const uint16_t* __restrict__ X,
    int8_t* __restrict__ Q,
    float* __restrict__ Scale,
    const GatherT* __restrict__ Gather,
    const int32_t* __restrict__ Experts,
    const int32_t* __restrict__ Starts,
    const int32_t* __restrict__ Ends,
    const float* __restrict__ Inverse,
    int tile_base,
    int heads,
    int eph,
    int bm
) {
    constexpr int D = 256;
    const int tile = blockIdx.x;
    const int expert = Experts[tile_base + tile];
    if (expert < 0) return;
    const int start = Starts[tile_base + tile];
    const int valid_total = Ends[tile_base + tile] - start;
    const int n_rows = valid_total < bm ? valid_total : bm;
    if (n_rows <= 0) return;

    const int tid = threadIdx.x;
    const int hw_id = tid >> 5;
    const int hlane = tid & 31;
    if (hw_id >= n_rows) return;

    const int col = hlane * 8;
    const float4* __restrict__ inv_p = reinterpret_cast<const float4*>(Inverse + (int64_t)expert * D + col);
    float4 iv0 = inv_p[0], iv1 = inv_p[1];
    float inv[8] = {iv0.x, iv0.y, iv0.z, iv0.w, iv1.x, iv1.y, iv1.z, iv1.w};
    const int head_off = expert / eph;

    for (int r = hw_id; r < n_rows; r += (NUM_WAVES * 2)) {
        int64_t token = (int64_t)Gather[start + r];
        v4u32 v = *reinterpret_cast<const v4u32*>(X + (token * heads + head_off) * D + col);
        float z0 = bf16_low_to_f32(v[0]) * inv[0], z1 = bf16_high_to_f32(v[0]) * inv[1];
        float z2 = bf16_low_to_f32(v[1]) * inv[2], z3 = bf16_high_to_f32(v[1]) * inv[3];
        float z4 = bf16_low_to_f32(v[2]) * inv[4], z5 = bf16_high_to_f32(v[2]) * inv[5];
        float z6 = bf16_low_to_f32(v[3]) * inv[6], z7 = bf16_high_to_f32(v[3]) * inv[7];
        float lm = fmaxf(
            fmaxf(fmaxf(fabsf(z0), fabsf(z1)), fmaxf(fabsf(z2), fabsf(z3))),
            fmaxf(fmaxf(fabsf(z4), fabsf(z5)), fmaxf(fabsf(z6), fabsf(z7)))
        );
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            lm = fmaxf(lm, __shfl_xor(lm, off, 32));
        }
        double denom = (lm > 0.0f) ? (double)lm : 1.0;
        float factor = (lm > 0.0f) ? (float)(127.0 / denom) : 0.0f;
        if (hlane == 0) Scale[(int64_t)tile * bm + r] = (float)((double)lm / 127.0);
        uint32_t q0 = pack4_i8(z0, z1, z2, z3, factor);
        uint32_t q1 = pack4_i8(z4, z5, z6, z7, factor);
        *reinterpret_cast<uint64_t*>(Q + ((int64_t)tile * bm + r) * D + col) =
            (uint64_t)q0 | (((uint64_t)q1) << 32);
    }
}

template <bool PER_CHANNEL>
static __device__ __forceinline__ void fused_swi_bf16(
    i32x4 ga, i32x4 ua, f32x2 sx2,
    f32x2 gs0, f32x2 gs1, f32x2 us0, f32x2 us1,
    v2u32& pk_out
) {
    const float c17 = __uint_as_float(0x3fd9db23u), l2e = __uint_as_float(0x3fb8aa3bu);
    const f32x2 c17_2 = {c17, c17}, ml2e_2 = {-l2e, -l2e}, one_2 = {1.0f, 1.0f};
    f32x2 gf0 = {(float)ga[0], (float)ga[1]}, gf1 = {(float)ga[2], (float)ga[3]};
    f32x2 uf0 = {(float)ua[0], (float)ua[1]}, uf1 = {(float)ua[2], (float)ua[3]};
    gf0 = gf0 * sx2; gf0 = gf0 * gs0;
    gf1 = gf1 * sx2; gf1 = gf1 * gs1;
    uf0 = uf0 * sx2; uf0 = uf0 * us0;
    uf1 = uf1 * sx2; uf1 = uf1 * us1;
    f32x2 g01 = {fminf(gf0[0], 7.0f), fminf(gf0[1], 7.0f)};
    f32x2 g23 = {fminf(gf1[0], 7.0f), fminf(gf1[1], 7.0f)};
    f32x2 u01 = {
        1.0f - __builtin_amdgcn_fmed3f(-uf0[0], -7.0f, 7.0f),
        1.0f - __builtin_amdgcn_fmed3f(-uf0[1], -7.0f, 7.0f)
    };
    f32x2 u23 = {
        1.0f - __builtin_amdgcn_fmed3f(-uf1[0], -7.0f, 7.0f),
        1.0f - __builtin_amdgcn_fmed3f(-uf1[1], -7.0f, 7.0f)
    };
    f32x2 xe01 = (g01 * c17_2) * ml2e_2, xe23 = (g23 * c17_2) * ml2e_2;
    f32x2 d01 = one_2 + f32x2{__builtin_amdgcn_exp2f(xe01[0]), __builtin_amdgcn_exp2f(xe01[1])};
    f32x2 d23 = one_2 + f32x2{__builtin_amdgcn_exp2f(xe23[0]), __builtin_amdgcn_exp2f(xe23[1])};
    f32x2 r01 = {__builtin_amdgcn_rcpf(d01[0]), __builtin_amdgcn_rcpf(d01[1])};
    f32x2 r23 = {__builtin_amdgcn_rcpf(d23[0]), __builtin_amdgcn_rcpf(d23[1])};
    f32x2 rem01 = {fmaf(-d01[0], r01[0], 1.0f), fmaf(-d01[1], r01[1], 1.0f)};
    f32x2 rem23 = {fmaf(-d23[0], r23[0], 1.0f), fmaf(-d23[1], r23[1], 1.0f)};
    r01 = pk_fma(rem01, r01, r01); r23 = pk_fma(rem23, r23, r23);
    float rr0 = r01[0], rr1 = r01[1], rr2 = r23[0], rr3 = r23[1];
    rcp_pair_sub1_fmax(d01[0], d01[1], rr0, rr1, fmaxf(d01[0], d01[1]));
    rcp_pair_sub1_fmax(d23[0], d23[1], rr2, rr3, fmaxf(d23[0], d23[1]));
    f32x2 s01 = {fmaxf(0.0f, rr0), fmaxf(0.0f, rr1)}, s23 = {fmaxf(0.0f, rr2), fmaxf(0.0f, rr3)};
    f32x2 out01 = (g01 * s01) * u01, out23 = (g23 * s23) * u23;
    pk_out = {pack_bf16_pair_perm(out01[0], out01[1]), pack_bf16_pair_perm(out23[0], out23[1])};
}

// Single-CTA zero-spill zero-bank-conflict fused GateUp -> QuantDown kernel (BM_SUB=16, BK=32, 12 KiB LDS).
template <bool PER_CHANNEL, bool STATIC_SQ>
__global__ void __launch_bounds__(256, 1)
fused_gu_qd_kernel(
    const int8_t* __restrict__ QX,
    const float* __restrict__ XS,
    const int8_t* __restrict__ WG,
    const float* __restrict__ WGS,
    const int8_t* __restrict__ WU,
    const float* __restrict__ WUS,
    const float* __restrict__ InvD,
    int8_t* __restrict__ QH,
    float* __restrict__ SH,
    const int32_t* __restrict__ Experts,
    const int32_t* __restrict__ Starts,
    const int32_t* __restrict__ Ends,
    int tile_base,
    int active_tiles,
    int skip_expert
) {
    constexpr int BM_SUB = 16, DH = 256, DE = 2560, BM = 64, BN = 256, SUBS = 4;
    const int local_tile = blockIdx.x / SUBS, row_sub = blockIdx.x % SUBS;
    if (local_tile >= active_tiles) return;
    const int expert = Experts[tile_base + local_tile];
    if (expert < 0 || expert == skip_expert) return;
    const int raw_rows = Ends[tile_base + local_tile] - Starts[tile_base + local_tile];
    const int valid_rows_total = raw_rows < BM ? raw_rows : BM;
    const int row_base = row_sub * BM_SUB;
    if (row_base >= valid_rows_total) return;
    const int rem_rows = valid_rows_total - row_base;
    const int sub_valid = rem_rows < BM_SUB ? rem_rows : BM_SUB;

    const int tid = threadIdx.x, wave_id = tid >> 6, lane = tid & 63;
    const int wave_col = wave_id & 3, lane_m = lane & 15, lane_kg = lane >> 4;
    __shared__ struct {
        v2u32 s_QX[16 * 32]; // 4 KiB
        union {
            v4u32 s_W[512]; // 8 KiB
            struct { uint32_t s_qout[16 * 64]; uint32_t s_c9_hi[1024]; }; // 4 KiB + 4 KiB
            v4u32 s_qout_u4[16 * 16];
            float s_rmax[4][16];
        };
    } smem; // 12 KiB

    {
        const int qr_base = tid >> 5, qc8 = tid & 31;
        const v2u32* qx_u2 = reinterpret_cast<const v2u32*>(QX + ((int64_t)local_tile * BM + row_base) * DH);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            smem.s_QX[idx_qx_u2(p * 8 + qr_base, qc8)] = qx_u2[(p * 8 + qr_base) * 32 + qc8];
        }
    }
    float sx;
    if constexpr (STATIC_SQ) {
        sx = (lane_m < sub_valid) ? XS[expert] : 0.0f;
    } else {
        sx = (lane_m < sub_valid) ? XS[(int64_t)local_tile * BM + row_base + lane_m] : 0.0f;
    }
    const f32x2 sx2 = {sx, sx};

    const int w_r0 = tid >> 4, w_cu4 = tid & 15;
    const int64_t w_exp_off = (int64_t)expert * DH * DE;
    const int8_t *WG_exp = WG + w_exp_off, *WU_exp = WU + w_exp_off;
    const int ds_r = (lane >> 1) & 31, ds_half = lane & 1;
    int ds_off_0 = idx_w256_u4(ds_r, (wave_col * 2 + 0) * 2 + ds_half);
    int ds_off_1 = idx_w256_u4(ds_r, (wave_col * 2 + 1) * 2 + ds_half);
    const float* wgs_base = PER_CHANNEL ? (WGS + (int64_t)expert * DE + wave_col * 64 + lane_kg) : WGS;
    const float* wus_base = PER_CHANNEL ? (WUS + (int64_t)expert * DE + wave_col * 64 + lane_kg) : WUS;
    const float gs_scalar = PER_CHANNEL ? 0.0f : WGS[expert];
    const float us_scalar = PER_CHANNEL ? 0.0f : WUS[expert];
    const float* invd_base = InvD + (int64_t)expert * DE + wave_col * 64 + lane_kg;

    v2u32 h0_0,h0_1,h0_2,h0_3, h1_0,h1_1,h1_2,h1_3, h2_0,h2_1,h2_2,h2_3, h3_0,h3_1,h3_2,h3_3;
    v2u32 h4_0,h4_1,h4_2,h4_3, h5_0,h5_1,h5_2,h5_3, h6_0,h6_1,h6_2,h6_3, h7_0,h7_1,h7_2,h7_3;
    v2u32 h8_0,h8_1,h8_2,h8_3;
    float local_max = 0.0f;
    __syncthreads();

    #pragma unroll 1
    for (int col_tile = 0; col_tile < 10; ++col_tile) {
        const v4u32* __restrict__ wg_u4 = reinterpret_cast<const v4u32*>(WG_exp + col_tile * BN) + w_cu4;
        const v4u32* __restrict__ wu_u4 = reinterpret_cast<const v4u32*>(WU_exp + col_tile * BN) + w_cu4;
        i32x4 gate_acc[4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
        i32x4 up_acc[4]   = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
        v4u32 pg0 = wg_u4[w_r0 * (DE / 16)], pg1 = wg_u4[(w_r0 + 16) * (DE / 16)];
        v4u32 pu0, pu1;

        #pragma unroll 1
        for (int k_step = 0; k_step < 8; ++k_step) {
            smem.s_W[idx_w256_u4(w_r0, w_cu4)] = pg0;
            smem.s_W[idx_w256_u4(w_r0 + 16, w_cu4)] = pg1;
            __syncthreads();
            pu0 = wu_u4[(k_step * 32 + w_r0) * (DE / 16)];
            pu1 = wu_u4[(k_step * 32 + w_r0 + 16) * (DE / 16)];
            v2u32 r_a0 = smem.s_QX[idx_qx_u2(lane_m, k_step * 4 + lane_kg)];
            i32x2 a0 = {(int32_t)r_a0[0], (int32_t)r_a0[1]};
            #if defined(__gfx936__)
            i32x4 b00 = __builtin_hcu_ds_read_m32x32_i8(LDS_PTR(&smem.s_W[ds_off_0]));
            i32x4 b01 = __builtin_hcu_ds_read_m32x32_i8(LDS_PTR(&smem.s_W[ds_off_1]));
            gate_acc[0] = __builtin_hcu_mmac_i32_16x16x32_i8(a0, {b00[0], b00[1]}, gate_acc[0]);
            gate_acc[1] = __builtin_hcu_mmac_i32_16x16x32_i8(a0, {b00[2], b00[3]}, gate_acc[1]);
            gate_acc[2] = __builtin_hcu_mmac_i32_16x16x32_i8(a0, {b01[0], b01[1]}, gate_acc[2]);
            gate_acc[3] = __builtin_hcu_mmac_i32_16x16x32_i8(a0, {b01[2], b01[3]}, gate_acc[3]);
            __syncthreads();
            smem.s_W[idx_w256_u4(w_r0, w_cu4)] = pu0;
            smem.s_W[idx_w256_u4(w_r0 + 16, w_cu4)] = pu1;
            __syncthreads();
            if (k_step + 1 < 8) {
                pg0 = wg_u4[((k_step + 1) * 32 + w_r0) * (DE / 16)];
                pg1 = wg_u4[((k_step + 1) * 32 + w_r0 + 16) * (DE / 16)];
            }
            i32x4 u00 = __builtin_hcu_ds_read_m32x32_i8(LDS_PTR(&smem.s_W[ds_off_0]));
            i32x4 u01 = __builtin_hcu_ds_read_m32x32_i8(LDS_PTR(&smem.s_W[ds_off_1]));
            up_acc[0] = __builtin_hcu_mmac_i32_16x16x32_i8(a0, {u00[0], u00[1]}, up_acc[0]);
            up_acc[1] = __builtin_hcu_mmac_i32_16x16x32_i8(a0, {u00[2], u00[3]}, up_acc[1]);
            up_acc[2] = __builtin_hcu_mmac_i32_16x16x32_i8(a0, {u01[0], u01[1]}, up_acc[2]);
            up_acc[3] = __builtin_hcu_mmac_i32_16x16x32_i8(a0, {u01[2], u01[3]}, up_acc[3]);
            #endif
            __syncthreads();
        }
        const float* wgs_c = wgs_base + col_tile * BN;
        const float* wus_c = wus_base + col_tile * BN;
        const float* inv_c = invd_base + col_tile * BN;
        v2u32 cur[4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            f32x2 gs0 = PER_CHANNEL ? f32x2{wgs_c[ni*16+0], wgs_c[ni*16+4]}  : f32x2{gs_scalar, gs_scalar};
            f32x2 gs1 = PER_CHANNEL ? f32x2{wgs_c[ni*16+8], wgs_c[ni*16+12]} : f32x2{gs_scalar, gs_scalar};
            f32x2 us0 = PER_CHANNEL ? f32x2{wus_c[ni*16+0], wus_c[ni*16+4]}  : f32x2{us_scalar, us_scalar};
            f32x2 us1 = PER_CHANNEL ? f32x2{wus_c[ni*16+8], wus_c[ni*16+12]} : f32x2{us_scalar, us_scalar};
            fused_swi_bf16<PER_CHANNEL>(gate_acc[ni], up_acc[ni], sx2, gs0, gs1, us0, us1, cur[ni]);
            uint32_t pk01 = cur[ni][0], pk23 = cur[ni][1];
            float m4 = fmaxf(
                fmaxf(fabsf(bf16_low_to_f32(pk01) * inv_c[ni*16+0]), fabsf(bf16_high_to_f32(pk01) * inv_c[ni*16+4])),
                fmaxf(fabsf(bf16_low_to_f32(pk23) * inv_c[ni*16+8]), fabsf(bf16_high_to_f32(pk23) * inv_c[ni*16+12]))
            );
            local_max = (col_tile == 0 && ni == 0) ? m4 : fmaxf(local_max, m4);
        }
        if (col_tile == 0)      { h0_0=cur[0]; h0_1=cur[1]; h0_2=cur[2]; h0_3=cur[3]; }
        else if (col_tile == 1) { h1_0=cur[0]; h1_1=cur[1]; h1_2=cur[2]; h1_3=cur[3]; }
        else if (col_tile == 2) { h2_0=cur[0]; h2_1=cur[1]; h2_2=cur[2]; h2_3=cur[3]; }
        else if (col_tile == 3) { h3_0=cur[0]; h3_1=cur[1]; h3_2=cur[2]; h3_3=cur[3]; }
        else if (col_tile == 4) { h4_0=cur[0]; h4_1=cur[1]; h4_2=cur[2]; h4_3=cur[3]; }
        else if (col_tile == 5) { h5_0=cur[0]; h5_1=cur[1]; h5_2=cur[2]; h5_3=cur[3]; }
        else if (col_tile == 6) { h6_0=cur[0]; h6_1=cur[1]; h6_2=cur[2]; h6_3=cur[3]; }
        else if (col_tile == 7) { h7_0=cur[0]; h7_1=cur[1]; h7_2=cur[2]; h7_3=cur[3]; }
        else if (col_tile == 8) { h8_0=cur[0]; h8_1=cur[1]; h8_2=cur[2]; h8_3=cur[3]; }
        else {
            v2u32* s_c9_hi = reinterpret_cast<v2u32*>(smem.s_c9_hi);
            smem.s_QX[0 * 256 + tid] = cur[0];
            smem.s_QX[1 * 256 + tid] = cur[1];
            s_c9_hi[0 * 256 + tid] = cur[2];
            s_c9_hi[1 * 256 + tid] = cur[3];
        }
    }

    local_max = fmaxf(local_max, __shfl_xor(local_max, 16));
    local_max = fmaxf(local_max, __shfl_xor(local_max, 32));
    if (lane_kg == 0) smem.s_rmax[wave_col][lane_m] = local_max;
    __syncthreads();

    float row_max = fmaxf(
        fmaxf(smem.s_rmax[0][lane_m], smem.s_rmax[1][lane_m]),
        fmaxf(smem.s_rmax[2][lane_m], smem.s_rmax[3][lane_m])
    );
    double denom = (row_max > 0.0f) ? (double)row_max : 1.0;
    float factor = (row_max > 0.0f) ? (float)(127.0 / denom) : 0.0f;
    float scale = (float)((double)row_max / 127.0);
    if (wave_col == 0 && lane_kg == 0 && lane_m < sub_valid) {
        SH[(int64_t)local_tile * BM + row_base + lane_m] = scale;
    }
    __syncthreads();

    const uint32_t sel01 = 0x00000400u | ((uint32_t)lane_kg * 0x0101u);
    int8_t* QH_row_base = QH + ((int64_t)local_tile * BM + row_base) * DE;

    #pragma unroll 1
    for (int col_tile = 0; col_tile < 10; ++col_tile) {
        v2u32 cur[4];
        if (col_tile == 0)      { cur[0]=h0_0; cur[1]=h0_1; cur[2]=h0_2; cur[3]=h0_3; }
        else if (col_tile == 1) { cur[0]=h1_0; cur[1]=h1_1; cur[2]=h1_2; cur[3]=h1_3; }
        else if (col_tile == 2) { cur[0]=h2_0; cur[1]=h2_1; cur[2]=h2_2; cur[3]=h2_3; }
        else if (col_tile == 3) { cur[0]=h3_0; cur[1]=h3_1; cur[2]=h3_2; cur[3]=h3_3; }
        else if (col_tile == 4) { cur[0]=h4_0; cur[1]=h4_1; cur[2]=h4_2; cur[3]=h4_3; }
        else if (col_tile == 5) { cur[0]=h5_0; cur[1]=h5_1; cur[2]=h5_2; cur[3]=h5_3; }
        else if (col_tile == 6) { cur[0]=h6_0; cur[1]=h6_1; cur[2]=h6_2; cur[3]=h6_3; }
        else if (col_tile == 7) { cur[0]=h7_0; cur[1]=h7_1; cur[2]=h7_2; cur[3]=h7_3; }
        else if (col_tile == 8) { cur[0]=h8_0; cur[1]=h8_1; cur[2]=h8_2; cur[3]=h8_3; }
        else {
            v2u32* s_c9_hi = reinterpret_cast<v2u32*>(smem.s_c9_hi);
            cur[0] = smem.s_QX[0 * 256 + tid];
            cur[1] = smem.s_QX[1 * 256 + tid];
            cur[2] = s_c9_hi[0 * 256 + tid];
            cur[3] = s_c9_hi[1 * 256 + tid];
        }
        const float* inv_c = invd_base + col_tile * BN;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            v2u32 pk = cur[ni];
            uint32_t my4 = pack4_i8(
                bf16_low_to_f32(pk[0]) * inv_c[ni*16+0],
                bf16_high_to_f32(pk[0]) * inv_c[ni*16+4],
                bf16_low_to_f32(pk[1]) * inv_c[ni*16+8],
                bf16_high_to_f32(pk[1]) * inv_c[ni*16+12],
                factor
            );
            uint32_t p0 = __shfl(my4, lane_m + 0), p1 = __shfl(my4, lane_m + 16);
            uint32_t p2 = __shfl(my4, lane_m + 32), p3 = __shfl(my4, lane_m + 48);
            uint32_t t01 = __builtin_amdgcn_perm(p1, p0, sel01);
            uint32_t t23 = __builtin_amdgcn_perm(p3, p2, sel01);
            smem.s_qout[idx_qout(lane_m, wave_col * 16 + ni * 4 + lane_kg)] =
                __builtin_amdgcn_perm(t23, t01, 0x05040100u);
        }
        __syncthreads();
        int wr_r = tid >> 4, wr_cu4 = tid & 15;
        if (wr_r < sub_valid) {
            v4u32 out_v = smem.s_qout_u4[(wr_r << 4) | (wr_cu4 ^ (wr_r & 7))];
            if ((wr_r >> 3) & 1) out_v = {out_v[2], out_v[3], out_v[0], out_v[1]};
            __builtin_nontemporal_store(
                out_v, reinterpret_cast<v4u32*>(QH_row_base + (int64_t)wr_r * DE + col_tile * BN + wr_cu4 * 16)
            );
        }
        if (col_tile + 1 < 10) __syncthreads();
    }
}

std::vector<torch::Tensor> route_tiles(
    torch::Tensor offsets,
    int64_t routes,
    int64_t experts,
    int64_t bm
) {
    check_device(offsets, {});
    TORCH_CHECK(offsets.is_cuda() && offsets.is_contiguous(), "offsets must be contiguous GPU tensor");
    TORCH_CHECK(experts > 0 && experts <= 1024 && bm > 0, "route_tiles requires 0 < experts <= 1024 and bm > 0");
    TORCH_CHECK(offsets.numel() == experts + 1 && routes >= 0, "invalid route offsets");
    c10::OptionalDeviceGuard guard(offsets.device());
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    auto cu_tiles = torch::empty({experts + 1}, offsets.options().dtype(torch::kInt32));
    int64_t max_tiles = (routes + bm - 1) / bm + experts;
    auto meta = torch::empty({3, max_tiles}, offsets.options().dtype(torch::kInt32));
    auto te = meta[0], ts = meta[1], td = meta[2];
    int blocks = (int)((max_tiles + 255) / 256);
    if (offsets.scalar_type() == at::kInt) {
        { route_cu_tiles_kernel<int32_t><<<dim3(1), dim3(1024), 0, stream>>>(
            offsets.data_ptr<int32_t>(), cu_tiles.data_ptr<int32_t>(), (int)experts, (int)bm); }
        { route_tile_meta_kernel<int32_t><<<dim3(blocks), dim3(256), 0, stream>>>(
            offsets.data_ptr<int32_t>(), cu_tiles.data_ptr<int32_t>(),
            te.data_ptr<int32_t>(), ts.data_ptr<int32_t>(), td.data_ptr<int32_t>(),
            (int)experts, (int)max_tiles, (int)bm); }
    } else {
        TORCH_CHECK(offsets.scalar_type() == at::kLong, "offsets must be int32 or int64");
        { route_cu_tiles_kernel<int64_t><<<dim3(1), dim3(1024), 0, stream>>>(
            offsets.data_ptr<int64_t>(), cu_tiles.data_ptr<int32_t>(), (int)experts, (int)bm); }
        { route_tile_meta_kernel<int64_t><<<dim3(blocks), dim3(256), 0, stream>>>(
            offsets.data_ptr<int64_t>(), cu_tiles.data_ptr<int32_t>(),
            te.data_ptr<int32_t>(), ts.data_ptr<int32_t>(), td.data_ptr<int32_t>(),
            (int)experts, (int)max_tiles, (int)bm); }
    }
    return {te, ts, td};
}

void quantize_dynamic_in_tiles(
    torch::Tensor X,
    torch::Tensor Q,
    torch::Tensor Scale,
    torch::Tensor Gather,
    torch::Tensor Experts,
    torch::Tensor Starts,
    torch::Tensor Ends,
    torch::Tensor Inverse,
    int64_t tile_base,
    int64_t active,
    int64_t heads,
    int64_t eph,
    int64_t bm
) {
    check_device(X, {Q, Scale, Gather, Experts, Starts, Ends, Inverse});
    TORCH_CHECK(tile_base >= 0 && active >= 0 && tile_base <= INT_MAX && active <= INT_MAX / 64 &&
                Experts.dim() == 1 && Experts.is_contiguous() && Starts.is_contiguous() && Ends.is_contiguous() &&
                Experts.numel() >= tile_base + active && Starts.numel() >= tile_base + active &&
                Ends.numel() >= tile_base + active, "invalid routing tile range");
    if (active == 0) return;
    TORCH_CHECK(X.is_cuda() && X.scalar_type() == at::kBFloat16 && X.is_contiguous(), "X must be contiguous GPU BF16");
    TORCH_CHECK(Q.is_cuda() && Q.scalar_type() == at::kChar && Q.is_contiguous(), "Q must be contiguous GPU INT8");
    TORCH_CHECK(Scale.is_cuda() && Scale.scalar_type() == at::kFloat && Scale.is_contiguous(), "Scale must be contiguous GPU FP32");
    TORCH_CHECK(Gather.is_cuda() && Gather.is_contiguous(), "Gather must be contiguous GPU tensor");
    TORCH_CHECK(X.size(1) == 256 && Q.size(1) == 256 && Inverse.size(1) == 256, "QuantIn requires D=256");
    TORCH_CHECK(bm > 0 && bm <= INT_MAX / active && eph > 0 && heads > 0 && Inverse.is_contiguous() &&
                Inverse.scalar_type() == at::kFloat, "invalid input tile layout");
    TORCH_CHECK(Q.size(0) >= active * bm && Scale.size(0) >= active * bm, "QuantIn row buffer smaller than active*bm");

    c10::OptionalDeviceGuard guard(X.device());
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    dim3 grid((unsigned)active);
    if (Gather.scalar_type() == at::kInt) {
        { quantize_in_tiles_kernel<8, int32_t><<<grid, dim3(512), 0, stream>>>(
            reinterpret_cast<const uint16_t*>(X.data_ptr()), Q.data_ptr<int8_t>(), Scale.data_ptr<float>(),
            Gather.data_ptr<int32_t>(), Experts.data_ptr<int32_t>(), Starts.data_ptr<int32_t>(),
            Ends.data_ptr<int32_t>(), Inverse.data_ptr<float>(),
            (int)tile_base, (int)heads, (int)eph, (int)bm); }
    } else {
        TORCH_CHECK(Gather.scalar_type() == at::kLong, "Gather must be int32 or int64");
        { quantize_in_tiles_kernel<8, int64_t><<<grid, dim3(512), 0, stream>>>(
            reinterpret_cast<const uint16_t*>(X.data_ptr()), Q.data_ptr<int8_t>(), Scale.data_ptr<float>(),
            Gather.data_ptr<int64_t>(), Experts.data_ptr<int32_t>(), Starts.data_ptr<int32_t>(),
            Ends.data_ptr<int32_t>(), Inverse.data_ptr<float>(),
            (int)tile_base, (int)heads, (int)eph, (int)bm); }
    }
}

void fused_gate_up_quant_down(
    torch::Tensor QX,
    torch::Tensor XS,
    torch::Tensor WG,
    torch::Tensor WGS,
    torch::Tensor WU,
    torch::Tensor WUS,
    torch::Tensor InvD,
    torch::Tensor QH,
    torch::Tensor SH,
    torch::Tensor Experts,
    torch::Tensor Starts,
    torch::Tensor Ends,
    int64_t tile_base,
    int64_t active,
    bool per_channel,
    bool static_sq,
    int64_t skip_expert
) {
    check_device(QX, {XS, WG, WGS, WU, WUS, InvD, QH, SH, Experts, Starts, Ends});
    TORCH_CHECK(tile_base >= 0 && active >= 0 && tile_base <= INT_MAX && active <= INT_MAX / 64 &&
                Experts.dim() == 1 && Experts.is_contiguous() && Starts.is_contiguous() && Ends.is_contiguous() &&
                Experts.numel() >= tile_base + active && Starts.numel() >= tile_base + active &&
                Ends.numel() >= tile_base + active, "invalid routing tile range");
    if (active == 0) return;
    TORCH_CHECK(QX.is_cuda() && QX.scalar_type() == at::kChar && QX.is_contiguous(), "QX must be contiguous GPU INT8");
    TORCH_CHECK(XS.is_cuda() && XS.scalar_type() == at::kFloat && XS.is_contiguous(), "XS must be contiguous GPU FP32");
    TORCH_CHECK(WG.is_cuda() && WG.scalar_type() == at::kChar && WG.is_contiguous(), "WG must be contiguous GPU INT8");
    TORCH_CHECK(WU.is_cuda() && WU.scalar_type() == at::kChar && WU.is_contiguous(), "WU must be contiguous GPU INT8");
    TORCH_CHECK(WGS.is_cuda() && WGS.scalar_type() == at::kFloat && WGS.is_contiguous(), "WGS must be contiguous GPU FP32");
    TORCH_CHECK(WUS.is_cuda() && WUS.scalar_type() == at::kFloat && WUS.is_contiguous(), "WUS must be contiguous GPU FP32");
    TORCH_CHECK(InvD.is_cuda() && InvD.scalar_type() == at::kFloat && InvD.is_contiguous(), "InvD must be contiguous GPU FP32");
    TORCH_CHECK(QH.is_cuda() && QH.scalar_type() == at::kChar && QH.is_contiguous(), "QH must be contiguous GPU INT8");
    TORCH_CHECK(SH.is_cuda() && SH.scalar_type() == at::kFloat && SH.is_contiguous(), "SH must be contiguous GPU FP32");
    TORCH_CHECK(QX.size(1) == 256 && QH.size(1) == 2560 && InvD.size(1) == 2560, "Fused GU+QD requires DH=256, DE=2560");
    TORCH_CHECK(QX.size(0) >= active * 64 && QH.size(0) >= active * 64 && SH.size(0) >= active * 64, "Buffer smaller than active*64");

    TORCH_CHECK(WG.numel() % (256 * 2560) == 0 && WG.numel() == WU.numel(), "invalid gate/up weights");
    const auto expert_count = WG.numel() / (256 * 2560);
    TORCH_CHECK(WGS.numel() >= expert_count * (per_channel ? 2560 : 1) &&
                WUS.numel() >= expert_count * (per_channel ? 2560 : 1), "invalid expert scales");
    c10::OptionalDeviceGuard guard(QX.device());
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    dim3 grid((unsigned)(active * 4));
    const int8_t* qx_p = QX.data_ptr<int8_t>();
    const float* xs_p = XS.data_ptr<float>();
    const int8_t* wg_p = WG.data_ptr<int8_t>();
    const float* wgs_p = WGS.data_ptr<float>();
    const int8_t* wu_p = WU.data_ptr<int8_t>();
    const float* wus_p = WUS.data_ptr<float>();
    const float* invd_p = InvD.data_ptr<float>();
    int8_t* qh_p = QH.data_ptr<int8_t>();
    float* sh_p = SH.data_ptr<float>();
    const int32_t* exp_p = Experts.data_ptr<int32_t>();
    const int32_t* st_p = Starts.data_ptr<int32_t>();
    const int32_t* en_p = Ends.data_ptr<int32_t>();

    if (per_channel) {
        if (static_sq) {
            { fused_gu_qd_kernel<true, true><<<grid, dim3(256), 0, stream>>>(
                qx_p, xs_p, wg_p, wgs_p, wu_p, wus_p, invd_p, qh_p, sh_p, exp_p, st_p, en_p,
                (int)tile_base, (int)active, (int)skip_expert); }
        } else {
            { fused_gu_qd_kernel<true, false><<<grid, dim3(256), 0, stream>>>(
                qx_p, xs_p, wg_p, wgs_p, wu_p, wus_p, invd_p, qh_p, sh_p, exp_p, st_p, en_p,
                (int)tile_base, (int)active, (int)skip_expert); }
        }
    } else {
        if (static_sq) {
            { fused_gu_qd_kernel<false, true><<<grid, dim3(256), 0, stream>>>(
                qx_p, xs_p, wg_p, wgs_p, wu_p, wus_p, invd_p, qh_p, sh_p, exp_p, st_p, en_p,
                (int)tile_base, (int)active, (int)skip_expert); }
        } else {
            { fused_gu_qd_kernel<false, false><<<grid, dim3(256), 0, stream>>>(
                qx_p, xs_p, wg_p, wgs_p, wu_p, wus_p, invd_p, qh_p, sh_p, exp_p, st_p, en_p,
                (int)tile_base, (int)active, (int)skip_expert); }
        }
    }
}


// 2 rows/CTA x 128 threads/row (2 BF16s per thread), NT load+store, exact TOP_K=6 FP32 left-to-right sum.
__global__ void __launch_bounds__(256)
route_reduce_kernel(
    const uint16_t* __restrict__ routed,
    uint16_t* __restrict__ y,
    int64_t stride_routed_t,
    int64_t stride_y_s,
    int64_t stride_y_h,
    int64_t sequence,
    int64_t total_head_tokens
) {
    int tid = threadIdx.x;
    int r_in_blk = tid >> 7;
    int lane = tid & 127;
    int64_t hw = (int64_t)blockIdx.x * 2 + r_in_blk;
    if (hw >= total_head_tokens) return;
    int col = lane * 2;
    int64_t head_id = hw / sequence;
    int64_t token_id = hw - head_id * sequence;
    int64_t rbase = hw * 6;
    float a0 = 0.0f, a1 = 0.0f;
    #pragma unroll
    for (int s = 0; s < 6; ++s) {
        uint32_t v = __builtin_nontemporal_load(
            reinterpret_cast<const uint32_t*>(routed + (rbase + s) * stride_routed_t + col)
        );
        a0 += bf16_low_to_f32(v);
        a1 += bf16_high_to_f32(v);
    }
    __builtin_nontemporal_store(
        pack_bf16_pair_perm(a0, a1),
        reinterpret_cast<uint32_t*>(y + token_id * stride_y_s + head_id * stride_y_h + col)
    );
}

void top6_route_reduce(
    torch::Tensor routed,
    torch::Tensor output,
    int64_t sequence,
    int64_t heads
) {
    check_device(routed, {output});
    TORCH_CHECK(sequence >= 0 && heads >= 0 && output.dim() == 3 && output.size(0) == sequence &&
                output.size(1) == heads && routed.dim() == 2 && routed.size(0) / 6 >= output.numel() / 256,
                "invalid top-6 route layout");
    if (sequence == 0 || heads == 0) return;
    TORCH_CHECK(routed.is_cuda() && routed.scalar_type() == at::kBFloat16, "routed must be GPU BF16");
    TORCH_CHECK(output.is_cuda() && output.scalar_type() == at::kBFloat16, "output must be GPU BF16");
    TORCH_CHECK(routed.size(1) == 256 && output.size(2) == 256, "top6_route_reduce requires DH=256");
    TORCH_CHECK(routed.stride(1) == 1 && output.stride(2) == 1, "top6_route_reduce requires unit inner stride");
    int64_t sr = routed.stride(0), sys = output.stride(0), syh = output.stride(1);
    TORCH_CHECK((sr & 1) == 0 && (sys & 1) == 0 && (syh & 1) == 0, "top6_route_reduce requires even outer strides");
    c10::OptionalDeviceGuard guard(routed.device());
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    int64_t total = sequence * heads;
    dim3 grid((unsigned)((total + 1) / 2));
    { route_reduce_kernel<<<grid, dim3(256), 0, stream>>>(
        reinterpret_cast<const uint16_t*>(routed.data_ptr()),
        reinterpret_cast<uint16_t*>(output.data_ptr()),
        sr, sys, syh, sequence, total
    ); }
}

} // namespace aiter

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("quantize_dynamic_down_tiles", &aiter::quantize_dynamic_down_tiles,
          pybind11::arg("x"), pybind11::arg("q"), pybind11::arg("scale"), pybind11::arg("experts"), pybind11::arg("starts"), pybind11::arg("ends"), pybind11::arg("inverse"), pybind11::arg("tile_base"), pybind11::arg("active"), pybind11::arg("bm") = 64, pybind11::arg("pack_k") = 0);
    m.def("gate_up", &aiter::gate_up,
          pybind11::arg("qx"), pybind11::arg("xs"), pybind11::arg("wg"), pybind11::arg("wgs"), pybind11::arg("wu"), pybind11::arg("wus"), pybind11::arg("hidden"), pybind11::arg("experts"), pybind11::arg("starts"), pybind11::arg("ends"), pybind11::arg("tile_base"), pybind11::arg("active"), pybind11::arg("per_channel") = true, pybind11::arg("static_sq") = false, pybind11::arg("skip_expert") = -1);
    m.def("down_project_scatter", &aiter::down_project_scatter,
          pybind11::arg("qh"), pybind11::arg("sh"), pybind11::arg("wd"), pybind11::arg("wds"), pybind11::arg("output"), pybind11::arg("prob"), pybind11::arg("route"), pybind11::arg("experts"), pybind11::arg("starts"), pybind11::arg("ends"), pybind11::arg("tile_base"), pybind11::arg("active"), pybind11::arg("per_channel") = true, pybind11::arg("skip_expert") = -1);
    m.def("route_tiles", &aiter::route_tiles,
          pybind11::arg("offsets"), pybind11::arg("routes"), pybind11::arg("experts"), pybind11::arg("bm") = 64);
    m.def("quantize_dynamic_in_tiles", &aiter::quantize_dynamic_in_tiles,
          pybind11::arg("x"), pybind11::arg("q"), pybind11::arg("scale"), pybind11::arg("gather"), pybind11::arg("experts"), pybind11::arg("starts"), pybind11::arg("ends"), pybind11::arg("inverse"), pybind11::arg("tile_base"), pybind11::arg("active"), pybind11::arg("heads"), pybind11::arg("eph"), pybind11::arg("bm") = 64);
    m.def("fused_gate_up_quant_down", &aiter::fused_gate_up_quant_down,
          pybind11::arg("qx"), pybind11::arg("xs"), pybind11::arg("wg"), pybind11::arg("wgs"), pybind11::arg("wu"), pybind11::arg("wus"), pybind11::arg("invd"), pybind11::arg("qh"), pybind11::arg("sh"), pybind11::arg("experts"), pybind11::arg("starts"), pybind11::arg("ends"), pybind11::arg("tile_base"), pybind11::arg("active"), pybind11::arg("per_channel") = true, pybind11::arg("static_sq") = false, pybind11::arg("skip_expert") = -1);
    m.def("top6_route_reduce", &aiter::top6_route_reduce,
          pybind11::arg("routed"), pybind11::arg("output"), pybind11::arg("sequence"), pybind11::arg("heads"));
}
#endif
