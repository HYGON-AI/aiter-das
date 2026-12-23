// SPDX-License-Identifier: Apache-2.0
// DeepSeek V4.1 Flash, gfx938 target verification, 1..32 requests x 6 tokens.
// Keep both consumers of the mHC partials in one launch, with independent CTAs.
#include "dsv4_mhc_gfx938.h"
#include <ATen/ATen.h>
#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__ 1
#endif
#ifndef USE_ROCM
#define USE_ROCM 1
#endif
#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <c10/hip/HIPException.h>
#include <c10/hip/HIPGuard.h>
#include <hip/hip_runtime.h>
namespace at::cuda {
using CUDAGuard = at::hip::OptionalHIPGuardMasqueradingAsCUDA;
using OptionalCUDAGuard = at::hip::OptionalHIPGuardMasqueradingAsCUDA;
inline auto getCurrentCUDAStream() { return at::hip::getCurrentHIPStream(); }
inline const hipDeviceProp_t* getDeviceProperties(int64_t dev) {
  thread_local hipDeviceProp_t prop[64];
  thread_local bool init[64] = {};
  TORCH_CHECK(dev >= 0 && dev < 64, "device index out of range: ", dev);
  if (!init[dev]) { hipError_t _e = hipGetDeviceProperties(&prop[dev], static_cast<int>(dev)); TORCH_CHECK(_e == hipSuccess, hipGetErrorString(_e)); init[dev] = true; }
  return &prop[dev];
}
}
#ifdef C10_CUDA_CHECK
#undef C10_CUDA_CHECK
#endif
#define C10_CUDA_CHECK(x) do { hipError_t _e = (x); TORCH_CHECK(_e == hipSuccess, hipGetErrorString(_e)); } while (0)
#ifdef C10_CUDA_KERNEL_LAUNCH_CHECK
#undef C10_CUDA_KERNEL_LAUNCH_CHECK
#endif
#define C10_CUDA_KERNEL_LAUNCH_CHECK() do { hipError_t _e = hipGetLastError(); TORCH_CHECK(_e == hipSuccess, hipGetErrorString(_e)); } while (0)
using at::Tensor;
using at::ScalarType;
using at::IntArrayRef;
using at::kFloat;
using at::kBFloat16;
using at::kChar;
using at::kStrided;

#include <hip/hip_runtime.h>
#include <cmath>
#include <string_view>

namespace aiter::rms_int8_sinkhorn {
constexpr int H = 5120, S = 80, N = 24, HC = 4, Iters = 20;
constexpr int VerifyWidth = 6, MaxRows = 32 * VerifyWidth;
using F2 = float __attribute__((ext_vector_type(2)));
using F4 = float __attribute__((ext_vector_type(4)));
using I4 = int __attribute__((ext_vector_type(4)));
using Q8 = signed char __attribute__((ext_vector_type(8)));
struct Args {
  const I4 *x, *w;
  const float *mix, *sq, *sc, *bias;
  I4* norm;
  Q8* q;
  float *scale, *pre, *post, *comb;
  int M;
  float eps, reps, heps;
};
#if defined(__gfx938__)
__device__ __forceinline__ F2 expand(int v) {
  return {__builtin_hcu_cvt_f32_bf16(v, 0, 0, 0), __builtin_hcu_cvt_f32_bf16(v, 0, 0, 1)};
}
__device__ __forceinline__ int pack(F2 a) {
  return __builtin_bit_cast(int, __builtin_hcu_cvt_pk_bf16_f32(0, a[0], 0, a[1], false));
}
template <int B>
__device__ __forceinline__ float sw(float x) {
  return __builtin_bit_cast(
      float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, x), (B << 10) | 31));
}
template <int S>
__device__ __forceinline__ float perm(float x) {
  return __builtin_bit_cast(float,
                            __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, x), S, 15, 15, true));
}
__device__ __forceinline__ float wave_sum(float x) {
  x += sw<8>(x);
  x += sw<4>(x);
  x += perm<0x4e>(x);
  x += perm<0xb1>(x);
  x += sw<16>(x);
  return x + __shfl_xor(x, 32);
}
__device__ __forceinline__ float gather4(float* x) { return (x[0] + x[2]) + (x[1] + x[3]); }
__device__ __forceinline__ void normalize(Args a, int row, float* shared) {
#pragma clang fp contract(fast)
  int t = threadIdx.x, idx = row * 640 + t;
  I4 v[3] = {a.x[idx], a.x[idx + 256], t < 128 ? a.x[idx + 512] : I4{}};
  I4 w[3] = {a.w[t], a.w[t + 256], t < 128 ? a.w[t + 512] : I4{}};
  // Keep the rounded BF16 values through both reductions, including the tail.
  float sum = 0.f;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    F2 p = expand(v[0][j]), q = expand(v[1][j]), r = expand(v[2][j]);
    F2 f = p * p + q * q + r * r;
    sum += f[0];
    sum += f[1];
  }
  sum = wave_sum(sum);
  if (!(t & 63)) shared[t / 64] = sum;
  __syncthreads();
  float inv = 1.f / __fsqrt_rn(gather4(shared) / 5120.f + a.eps);
  // For finite BF16 pairs the unsigned magnitude bits are ordered.
  using U2 = unsigned short __attribute__((ext_vector_type(2)));
  U2 vmax = {};
  float peak = 1.e-10f;
#pragma unroll
  for (int i = 0; i < 3; i++) {
#pragma unroll
    for (int j = 0; j < 4; j++) {
      F2 f = expand(v[i][j]) * inv * expand(w[i][j]);
      v[i][j] = pack(f);
      U2 p = __builtin_bit_cast(U2, v[i][j] & 0x7fff7fff);
      vmax = p > vmax ? p : vmax;
    }
  }
  F2 pk = expand(__builtin_bit_cast(int, vmax));
  peak = fmaxf(peak, fmaxf(pk[0], pk[1]));
  peak = fmaxf(peak, __shfl_xor(peak, 32));
  peak = fmaxf(peak, sw<16>(peak));
  peak = fmaxf(peak, sw<8>(peak));
  peak = fmaxf(peak, sw<4>(peak));
  peak = fmaxf(peak, perm<0x4e>(peak));
  peak = fmaxf(peak, perm<0xb1>(peak));
  if (!(t & 63)) shared[4 + t / 64] = peak;
  __syncthreads();
  peak = fmaxf(fmaxf(shared[4], shared[5]), fmaxf(shared[6], shared[7]));
  if (t == 0) a.scale[row] = peak / 127.f;
  float scale = 127.f / peak;
#pragma unroll
  for (int i = 0; i < 3; i++) {
    using I2 = int __attribute__((ext_vector_type(2)));
    int w8[2];
#pragma unroll
    for (int j = 0; j < 2; j++) {
      F2 v0 = expand(v[i][2 * j]) * scale, v1 = expand(v[i][2 * j + 1]) * scale;
      // Keep the scale multiply separately rounded. Adding 1.5 * 2^23
      // rounds to integer spacing, then permute only the low bytes.
      asm volatile("" : "+v"(v0), "+v"(v1));
      F2 y0 = v0 + 12582912.f;
      F2 y1 = v1 + 12582912.f;
      I2 a0 = __builtin_bit_cast(I2, y0), a1 = __builtin_bit_cast(I2, y1);
      int p0 = __builtin_amdgcn_perm(a0[1], a0[0], 0x04000400);
      int p1 = __builtin_amdgcn_perm(a1[1], a1[0], 0x04000400);
      w8[j] = __builtin_amdgcn_perm(p1, p0, 0x05040100);
    }
    Q8 out = __builtin_bit_cast(Q8, w8);
    if (i < 2 || t < 128) a.norm[idx + i * 256] = v[i];
    if (i < 2 || t < 128) a.q[idx + 256 * i] = out;
  }
  return;
}
__device__ __forceinline__ float fast_exp(float x) {
  float y = x * 0x1.715476p0f;
  bool small = y < -126.f;
  float u = __builtin_fmaf(x, 0x1.715476p0f, small ? 64.f : 0.f);
  float z = __builtin_exp2f(u);
  return z * (small ? 0x1p-64f : 1.f);
}
__device__ __forceinline__ float hcu_sqrt(float x) { return __builtin_amdgcn_sqrtf(x); }
template <bool COL>
__device__ __forceinline__ float sums(float x) {
  // Quad XOR 2 and 1. On columns reverse the 16-lane row, then each half.
  x += perm < COL ? 0x140 : 0x4e > (x);
  x += perm < COL ? 0x141 : 0xb1 > (x);
  return x;
}
__device__ __forceinline__ float divide_pos(float x, float y) {
  // After softmax + eps, all finite denominators are positive and bounded.
  float r = __builtin_amdgcn_rcpf(y);

  r = __builtin_fmaf(__builtin_fmaf(-y, r, 1.f), r, r);
  float q = x * r;
  q = __builtin_fmaf(__builtin_fmaf(-y, q, x), r, q);
  return __builtin_fmaf(__builtin_fmaf(-y, q, x), r, q);
}
__device__ __forceinline__ float solve(float x, float e) {
  float z = fmaxf(x, perm<0x4e>(x));
  z = fmaxf(z, perm<0xb1>(z));
  x = fast_exp(x - z);
  x = x / sums<false>(x) + e;
  x = divide_pos(x, sums<true>(x) + e);
#pragma unroll 1
  for (int i = 1; i < Iters; i++) {
    x = divide_pos(x, sums<false>(x) + e);
    x = divide_pos(x, sums<true>(x) + e);
  }
  return x;
}
__device__ __forceinline__ float fold16(float x) {
  x += __shfl_xor(x, 32);
  x += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, x), 0x401f));
  x += perm<0x140>(x);
  x += perm<0x141>(x);
  return x;
}
__device__ __forceinline__ int column(int t) {
  // Physical XOR masks 2,1,15,7 become logical XOR 2,1,8,4.
  // One DPP mirror implements each column exchange without two masked shifts.
  int p = t % 16;
  return p ^ ((p & 8) >> 1) ^ ((p & 4) ? 3 : 0);
}
__device__ __forceinline__ void coefs(Args a, int row, float* sh) {
  int t = threadIdx.x, lane = t % 64, w = __builtin_amdgcn_readfirstlane(t / 64),
      l = column(lane) & 3;
  int g = (lane / 16) * 4 + column(lane) / 4, k = w * 16 + g;
  const float* p = a.mix + row * 24;
  int stride = a.M * 24;
  // Match Triton addition order. Comb pairs slices 0:16 with 64:80,
  // while pre/post pair adjacent 16-slice groups before reducing each wave.
  F4 u = *(const F4*)(p + k * stride + 8 + l * 4);
  F4 ux = {};
  F2 v = {}, vx = {};
  float lo = 0, hi = 0;
  int c = w ? lane % 8 : 8 + column(lane);
  float b = a.bias[c], s = a.sc[w ? (lane / 4) % 2 : 2];
  if (!w) {
    ux = *(const F4*)(p + (k + 64) * stride + 8 + l * 4);
    lo = a.sq[lane * a.M + row];
    if (lane < 16) hi = a.sq[(lane + 64) * a.M + row];
  } else {
    int h = (w - 1) * 32 + g;
    v = *(const F2*)(p + h * stride + l * 2);
    if (w < 3) vx = *(const F2*)(p + (h + 16) * stride + l * 2);
  }
  u += ux;
  v += vx;
#pragma unroll
  for (int i = 0; i < 4; i++) u[i] = fold16(u[i]);
#pragma unroll
  for (int i = 0; i < 2; i++) v[i] = fold16(v[i]);
  if (g == 0) {
    *(F4*)(sh + w * 24 + 8 + l * 4) = u;
    *(F2*)(sh + ((w + 3) & 3) * 24 + l * 2) = v;
  }
  if (!w) {
    float total = wave_sum(lo) + wave_sum(hi);
    if (!lane) sh[96] = total;
  }
  __syncthreads();
  if (w < 2) {
    float f = (sh[c] + sh[c + 48]) + (sh[c + 24] + sh[c + 72]);
    float r = 1.f / hcu_sqrt(__builtin_fmaf(sh[96], 1.f / 20480.f, a.reps));
    float z = __builtin_fmaf(f * r, s, b);
    if (!w) {
      z = solve(z, a.heps);
      if (lane < 16) a.comb[row * 16 + c - 8] = z;
    } else {
      float g = 1.f / (1.f + fast_exp(-z));
      if (lane < 4) a.pre[row * 4 + c] = g + a.heps;
      if (lane >= 4 && lane < 8) a.post[row * 4 + c - 4] = 2.f * g;
    }
  }
  return;
}
#endif
__global__ void sinkhorn_int8_gfx938_q11(Args a) {
#if defined(__gfx938__)
  __shared__ __align__(16) float sh[100];
  int row = blockIdx.x / 2;
  if ((blockIdx.x & 1) == 0)
    coefs(a, row, sh);
  else
    normalize(a, row, sh);
#else
  __builtin_trap();
#endif
}

// Return false only before launch. Caller owns preallocated, disjoint outputs.
bool rmsnorm_int8_sinkhorn_out(const Tensor& x, const Tensor& weight, const Tensor& part_mix,
                               const Tensor& part_sq, const Tensor& hc_scale, const Tensor& hc_base,
                               const Tensor& out_norm, const Tensor& out_q, const Tensor& out_scale,
                               const Tensor& pre, const Tensor& post, const Tensor& comb,
                               double eps, double rms_eps, double hc_eps) {
  auto positive = [](double x) {
    return std::isfinite(static_cast<float>(x)) && static_cast<float>(x) > 0;
  };
  if (!x.is_cuda() || !positive(eps) || !positive(rms_eps) || !positive(hc_eps)) return false;
  if (x.dim() != 2 || x.is_nested() || x.size(0) <= 0 || x.size(0) > MaxRows ||
      x.size(0) % VerifyWidth != 0)
    return false;
  const int M = static_cast<int>(x.size(0));
  auto valid = [&](const Tensor& v, ScalarType dtype, IntArrayRef shape) {
    return v.device() == x.device() && v.scalar_type() == dtype && v.layout() == kStrided &&
           !v.is_nested() && !v.is_neg() && !v.is_conj() && v.sizes().equals(shape) &&
           v.is_contiguous() && reinterpret_cast<uintptr_t>(v.data_ptr()) % 16 == 0;
  };
  if (!valid(x, kBFloat16, {M, H}) || !valid(weight, kBFloat16, {H}) ||
      !valid(part_mix, kFloat, {S, M, N}) || !valid(part_sq, kFloat, {S, M}) ||
      !valid(hc_scale, kFloat, {3}) || !valid(hc_base, kFloat, {N}) ||
      !valid(out_norm, kBFloat16, {M, H}) || !valid(out_q, kChar, {M, H}) ||
      !valid(out_scale, kFloat, {M, 1}) || !valid(pre, kFloat, {M, HC}) ||
      !valid(post, kFloat, {M, HC}) || !valid(comb, kFloat, {M, HC, HC}))
    return false;
  const Tensor* all[] = {&out_norm, &out_q,  &out_scale, &pre,     &post,     &comb,
                         &x,        &weight, &part_mix,  &part_sq, &hc_scale, &hc_base};
  for (int i = 0; i < 6; ++i)
    for (int j = i + 1; j < 12; ++j)
      if (all[i]->is_alias_of(*all[j])) return false;

  std::string_view arch(at::cuda::getDeviceProperties(x.get_device())->gcnArchName);
  if (arch.substr(0, arch.find(':')) != "gfx938") return false;
  const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(x.device());
  Args args{static_cast<const I4*>(x.data_ptr()),
            static_cast<const I4*>(weight.data_ptr()),
            part_mix.data_ptr<float>(),
            part_sq.data_ptr<float>(),
            hc_scale.data_ptr<float>(),
            hc_base.data_ptr<float>(),
            static_cast<I4*>(out_norm.data_ptr()),
            static_cast<Q8*>(out_q.data_ptr()),
            out_scale.data_ptr<float>(),
            pre.data_ptr<float>(),
            post.data_ptr<float>(),
            comb.data_ptr<float>(),
            M,
            float(eps),
            float(rms_eps),
            float(hc_eps)};
  const auto stream = at::cuda::getCurrentCUDAStream();
  sinkhorn_int8_gfx938_q11<<<2 * M, 256, 0, stream>>>(args);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return true;
}
}  // namespace aiter::rms_int8_sinkhorn
