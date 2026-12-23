// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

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
#include <ATen/core/grad_mode.h>
#include <climits>
#include <cstdlib>
#include <mutex>
#include <type_traits>
#include <vector>
#include <optional>
#include <string_view>

namespace aiter {
namespace hc_boundary_v3 {
constexpr int H = 5120, N = 24, K = 64, S = H / K;
constexpr int VerifyWidth = 6, MaxRows = 32 * VerifyWidth;
using B4 = int __attribute__((ext_vector_type(2))); // four BF16 values
using F2 = float __attribute__((ext_vector_type(2)));
using F4 = float __attribute__((ext_vector_type(4)));

struct Args {
  const B4 *x, *res;
  const F4 *post, *comb, *pre, *w;
  B4 *out, *y;
  F4 *mix;
  float *sq;
  int x_stride, res_stride; // in B4s
};

#if defined(__gfx938__)
__device__ __forceinline__ F4 widen(B4 v) {
  return F4{__builtin_hcu_cvt_f32_bf16(v[0], false, 0, false),
            __builtin_hcu_cvt_f32_bf16(v[0], false, 0, true),
            __builtin_hcu_cvt_f32_bf16(v[1], false, 0, false),
            __builtin_hcu_cvt_f32_bf16(v[1], false, 0, true)};
}

__device__ __forceinline__ B4 narrow(F4 v) {
  auto lo = __builtin_hcu_cvt_pk_bf16_f32(0, v[0], 0, v[1], false);
  auto hi = __builtin_hcu_cvt_pk_bf16_f32(0, v[2], 0, v[3], false);
  return B4{__builtin_bit_cast(int, lo), __builtin_bit_cast(int, hi)};
}

__device__ __forceinline__ F4 madd(F4 a, float b, F4 c) {
  return __builtin_elementwise_fma(a, F4{b, b, b, b}, c);
}

__device__ __forceinline__ F4 project(F4 a, F4 b, F4 c) {
  // Match gfx938 Triton's kpack=2: low pair, then high pair. LIT gives
  // each lane four consecutive result columns, not columns spaced by four.
  c = __builtin_hcu_mmac_16x16x8_f32_lit_lts(a.xy, b.xy, c, true, false);
  return __builtin_hcu_mmac_16x16x8_f32_lit_lts(a.zw, b.zw, c, true, false);
}

__device__ __forceinline__ int weight_index(int n, int k4) {
  return n * 16 + (k4 ^ (n & 15));
}

// Preserve both Triton reduction trees. With post, each thread there
// sums four pairs spaced by 16, then reduces eight lanes by XOR 4,2,1.
// Without post, each thread there sums eight consecutive elements.
template <bool Post>
__device__ __forceinline__ float sum_squares(const F4 (&a)[4]) {
#pragma clang fp contract(off)
  if constexpr (Post) {
    float l = 0, h = 0;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      F4 q = a[t] * a[t];
      l = (l + q[0]) + q[1];
      h = (h + q[2]) + q[3];
    }
    l += __shfl_xor(l, 32, 64);
    h += __shfl_xor(h, 32, 64);
    l += __shfl_xor(l, 16, 64);
    h += __shfl_xor(h, 16, 64);
    return l + h;
  } else {
    float u[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      F4 q = a[t] * a[t];
      float first = ((q[0] + q[1]) + q[2]) + q[3];
      float prev = __shfl_xor(first, 16, 64);
      // Only odd lane groups consume this result.
      u[t] = (((prev + q[0]) + q[1]) + q[2]) + q[3];
    }
    float v = (u[0] + u[2]) + (u[1] + u[3]);
    return v + __shfl_xor(v, 32, 64);
  }
}
#endif

// A single 128-bit global transaction per lane covers eight BF16 elements.
using B8 = int __attribute__((ext_vector_type(4)));
__device__ __forceinline__ B8 load8(const B4 *p) {
  return *reinterpret_cast<const B8 *>(p);
}
__device__ __forceinline__ void store8(B4 *p, B4 a, B4 b) {
  *reinterpret_cast<B8 *>(p) = B8{a[0], a[1], b[0], b[1]};
}

// One CTA produces 32 rows of a 64-channel slice. Eight adjacent lanes
// cover one row for global IO. The swizzled LDS tiles redistribute rows
// to a 2 x 2 array of waves, each accumulating one 16 x 16 projection.
template <bool Post, bool Combine, bool MaskRows>
__device__ __forceinline__ void boundary_tile(Args p, int rows) {
#if defined(__gfx938__)
#pragma clang fp contract(off)
  const int tid = threadIdx.x, wave = tid >> 6, r = tid & 15, g = (tid / 16) & 3;
  const int m0 = 32 * blockIdx.x, tr = tid >> 3, row = m0 + tr;
  const int am = 16 * (wave & 1) + r, bn = 16 * (wave >> 1) + r;
  // Global IO and projection outputs have different row mappings. No lane
  // may exit early: even an invalid IO row participates in weight loads and LDS.
  const bool io_valid = !MaskRows || row < rows;
  const bool output_valid = !MaskRows || m0 + am < rows;
  const bool active_wave = !MaskRows || m0 + 16 * (wave & 1) < rows;
  const int slice = blockIdx.y, k0 = slice * (K / 4), local_k = 2 * (tid & 7);
  const int k = k0 + local_k;
  F4 post = {}, comb[4] = {}, pre = {};
  F4 x[2] = {}, residual[4][2] = {}, y[2] = {};
  if (Post && io_valid) {
    const B8 vx = load8(p.x + row * p.x_stride + k);
    x[0] = widen(vx.xy);
    x[1] = widen(vx.zw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const B8 vr = load8(p.res + row * p.res_stride + i * (H / 4) + k);
      residual[i][0] = widen(vr.xy);
      residual[i][1] = widen(vr.zw);
    }
    post = p.post[row];
#pragma unroll
    for (int i = 0; i < 4; ++i)
      comb[i] = p.comb[row * 4 + i];
  }
  if (Combine && io_valid)
    pre = p.pre[row];
  F4 mix = {};
  float sq = 0;
  __shared__ F4 weights[N * (K / 4)];
  __shared__ F4 act[32 * (K / 4)];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const F4 *w = p.w + j * (H / 4) + k0;
    const int n = tid / 16;
    F4 w0 = w[n * H + r], w1 = {};
    B4 z[2] = {};
    if (Post && io_valid) {
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        F4 v = madd(x[u], post[j], residual[0][u] * comb[0][j]);
#pragma unroll
        for (int i = 1; i < 4; ++i)
          v = madd(residual[i][u], comb[i][j], v);
        z[u] = narrow(v);
      }
      store8(p.out + row * H + j * (H / 4) + k, z[0], z[1]);
    } else if (!Post && io_valid) {
      const B8 vr = load8(p.res + row * p.res_stride + j * (H / 4) + k);
      z[0] = vr.xy;
      z[1] = vr.zw;
    }
    if (n < 8)
      w1 = w[(16 + n) * H + r];
    if (j != 0)
      __syncthreads();
    weights[weight_index(n, r)] = w0;
    if (n < 8)
      weights[weight_index(n + 16, r)] = w1;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const F4 f = widen(z[u]);
      if constexpr (Combine)
        y[u] = madd(f, pre[j], y[u]);
      act[weight_index(tr, local_k + u)] = f;
    }
    __syncthreads();
    // An entirely empty 16-row half can skip MMAC and shuffles. This is
    // wave-uniform and all waves still join the next iteration's barrier.
    if (!active_wave)
      continue;
    F4 a[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int k4 = 4 * t + g;
      a[t] = act[weight_index(am, k4)];
      // Outputs 24..31 are discarded. Reuse valid rows in LDS to avoid a masked read.
      F4 b = weights[weight_index(bn < N ? bn : bn - 8, k4)];
      mix = project(a[t], b, mix);
    }
    // Waves 0 and 1 fetch the remaining eight weight rows. Waves 2 and 3 reduce squares.
    if ((wave >> 1) == 1)
      sq += sum_squares<Post>(a);
  }
  if (Combine && io_valid)
    store8(p.y + row * (H / 4) + k, narrow(y[0]), narrow(y[1]));
  const int idx = slice * rows + m0 + am;
  const int col = 4 * (wave >> 1) + g;
  if (output_valid && col < N / 4)
    p.mix[idx * (N / 4) + col] = mix;
  if (output_valid && wave >= 2 && g == (Post ? 0 : 1))
    p.sq[idx] = sq;
  return;
#else
  __builtin_trap();
  return;
#endif
}

// Keep BS16 on the original constant-stride, unmasked specialization.
template <bool Post, bool Combine, int Waves>
__global__ __launch_bounds__(64 * Waves)
void hc_boundary_partial_gfx938(Args p) {
  static_assert(Waves == 4);
  boundary_tile<Post, Combine, false>(p, 96);
}

template <bool Post, bool Combine, int Waves>
__global__ __launch_bounds__(64 * Waves)
void hc_boundary_partial_gfx938(Args p, int rows) {
  static_assert(Waves == 4);
  boundary_tile<Post, Combine, true>(p, rows);
}

namespace packed_verify {
using I4 = int __attribute__((ext_vector_type(4)));
#if defined(__gfx938__)

__device__ __forceinline__ F2 expand(int a) {
  return {__builtin_hcu_cvt_f32_bf16(a, 0, 0, 0), __builtin_hcu_cvt_f32_bf16(a, 0, 0, 1)};
}

__device__ __forceinline__ int pack(F2 a) {
  return __builtin_bit_cast(int, __builtin_hcu_cvt_pk_bf16_f32(0, a[0], 0, a[1], false));
}

extern "C" __device__ I4 ld4(I4, int, int, int) __asm("llvm.amdgcn.raw.buffer.load.v4i32");
extern "C" __device__ void st4(I4, I4, int, int, int) __asm("llvm.amdgcn.raw.buffer.store.v4i32");
__device__ __forceinline__ I4 buf(const void *a, int bytes) {
  uintptr_t p = (uintptr_t)a;
  return I4{int(p), int(p >> 32), bytes, 0x20000};
}
__device__ __forceinline__ F4 ldf(const void *p, int idx, int bytes) {
  return __builtin_bit_cast(F4, ld4(buf(p, bytes), idx * 16, 0, 0));
}
#endif

// Two wave64s project 16 rows directly. With four waves, two row groups
// share the same 24 KiB of weights via LDS. In both cases a lane updates
// eight BF16 values. Bound the kernel by its real block size.
template <int Rows>
__global__ __launch_bounds__(Rows * 8) void hc_boundary_packed_verify(
    const I4 *__restrict__ x, const I4 *__restrict__ r, const F4 *__restrict__ post,
    const F4 *__restrict__ comb, const F4 *__restrict__ pre, const float *__restrict__ w,
    I4 *__restrict__ ro, I4 *__restrict__ y, F4 *__restrict__ mix, float *__restrict__ sq, int M) {
#if defined(__gfx938__)
#pragma clang fp contract(fast)

  const int tid = threadIdx.x, wave = tid / 64, p = tid % 16, q = tid % 64 / 16;
  static_assert(Rows == 16 || Rows == 32);
  constexpr bool direct = Rows == 16;
  const int t = blockIdx.y, base = blockIdx.x * Rows;
  const int arow = direct ? p : (wave % 2) * 16 + p, right = direct ? wave : wave / 2;
  const int u = tid / 8, m = base + u, h = t * 8 + tid % 8;
  const int row = m < M ? m : 0;
  // The high eight dummy columns of the right tile can read valid weights. Never store them.
  const int n = right * 16 + (p & (right ? 7 : 15));
  // Save the already rounded BF16 pairs in LDS. Expand to float2 only
  // when consumed, so eight pairs need eight live registers, not sixteen.
  // Four extra dwords per group skew consecutive writes by four banks.
  constexpr int stride = 4 * Rows + 4;
  // Direct projection can afford two activation buffers: the barrier that
  // publishes route k also protects the reuse of route k-1 on the next pass.
  constexpr int buffers = direct ? 2 : 1;
  __shared__ int smA[buffers][8 * stride];
  __shared__ F4 smB[24 * 16];  // Unused and eliminated for Rows == 16.

  constexpr int slc = 2;
  F4 weights[direct ? 16 : 6];
  if constexpr (!direct) {
#pragma unroll
    for (int j = 0; j < 6; j++)
      weights[j] = __builtin_bit_cast(
          F4, ld4(buf(w, 24 * 20480 * 4), (t * 1536 + j * 256 + tid) * 16, 0, slc));
  }
  I4 xx = ld4(buf(x, M * 10240), (row * 640 + h) * 16, 0, slc), rr[4];
  F4 post4 = ldf(post, row, M * 16), pre4 = ldf(pre, row, M * 16), c[4];
#pragma unroll
  for (int z = 0; z < 4; ++z) {
    rr[z] = ld4(buf(r, M * 40960), (row * 2560 + z * 640 + h) * 16, 0, slc);
  }
  I4 zv[4];
  // Quad permute broadcasts one coefficient row to each group of four lanes.
  const I4 cc = ld4(buf(comb, M * 64), (row * 4 + tid % 4) * 16, 0, 0);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    c[0][j] = __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(cc[j], 0x00, 15, 15, true));
    c[1][j] = __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(cc[j], 0x55, 15, 15, true));
    c[2][j] = __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(cc[j], 0xaa, 15, 15, true));
    c[3][j] = __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(cc[j], 0xff, 15, 15, true));
  }
  if constexpr (direct) {
    // Keep the default cache policy for weights shared across row blocks.
#pragma unroll
    for (int j = 0; j < 16; ++j)
      weights[j] = ldf(w, t * 1536 + j * 96 + q * 24 + n, 24 * 20480 * 4);
  }
  F2 ya[4] = {};
  F4 acc = {};
  float total = 0;
  float route_sq[4];
  // Register tile from route k-1 stays valid while LDS is reused for k.
  // Iteration 0 fills the pipeline and iteration 4 drains it.
  int AA[8];
  F4 BB[4];
#pragma unroll
  for (int k = 0; k < 5; ++k) {
    if (k < 4) {
      if constexpr (!direct) {
        if (k) __syncthreads();
        if (!(k & 1)) {
          smB[tid] = weights[k * 3 / 2];
          if (tid < 128) smB[256 + tid] = weights[k * 3 / 2 + 1];
        } else {
          if (tid >= 128) smB[tid - 128] = weights[k * 3 / 2];
          smB[128 + tid] = weights[k * 3 / 2 + 1];
        }
      }
      I4 v;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        F2 a = expand(xx[i]) * post4[k];
#pragma unroll
        for (int z = 0; z < 4; ++z) a += expand(rr[z][i]) * c[z][k];
        v[i] = pack(a);
        F2 z = expand(v[i]);

        ya[i] += z * pre4[k];
      }
      zv[k] = v;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        smA[k % buffers][u % 16 + u / 16 * 64 + (tid % 8) * stride + i * 16] = v[i];
      }
    }
    if (k) {
      // Match the original even/odd reduction order. Both halves execute
      // the same operations. Avoid contracting the squares into FMAs
      // to preserve Triton rounding even for subnormal squares.
      float even = 0, odd = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        F2 a = expand(AA[i]);
        F4 tmp = BB[i / 2];
        F2 b = (i & 1) ? tmp.zw : tmp.xy;
        acc = __builtin_hcu_mmac_16x16x8_f32_lit_lts(a, b, acc, 1, 0);
        {
#pragma clang fp contract(off)
          F2 aa = a * a;
          if (i & 1) {
            odd += aa.x;
            odd += aa.y;
          } else {
            even += aa.x;
            even += aa.y;
          }
        }
      }
      float sum = even + odd;
      route_sq[k - 1] = sum;
    }
    if (k < 4) {
      __syncthreads();
#pragma unroll
      for (int i = 0; i < 8; ++i)
        AA[i] = smA[k % buffers][i * stride + p + arow / 16 * 64 + q * 16];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if constexpr (direct)
          BB[i] = weights[k * 4 + i];
        else
          BB[i] = smB[i * 96 + q * 24 + n];
      }
      // Keep all LDS reads together before the next route. No ISA emitted.
      asm volatile("" ::"v"(AA[0]), "v"(AA[1]), "v"(AA[2]), "v"(AA[3]), "v"(AA[4]), "v"(AA[5]),
                   "v"(AA[6]), "v"(AA[7]), "v"(BB[0]), "v"(BB[1]), "v"(BB[2]), "v"(BB[3])
                   : "memory");
    }
  }
  // Only right-hand waves need the row reduction. Exchange lanes in
  // the original XOR 32, XOR 16 order, then accumulate routes 0..3.
  if (right) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      constexpr int xor16 = (16 << 10) | 31;
      float v = route_sq[j];
      v += __builtin_bit_cast(
          float, __builtin_amdgcn_ds_bpermute(((tid & 63) ^ 32) * 4, __builtin_bit_cast(int, v)));
      v +=
          __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), xor16));
      total += v;
    }
  }
  // Delay all global residual stores until after the last LDS exchange.
  if (m < M) {
#pragma unroll
    for (int k = 0; k < 4; ++k)
      st4(zv[k], buf(ro, M * 40960), (m * 2560 + k * 640 + h) * 16, 0, slc);
  }
  I4 yt;
#pragma unroll
  for (int i = 0; i < 4; ++i) yt[i] = pack(ya[i]);
  if (m < M) {
    st4(yt, buf(y, M * 10240), (m * 640 + h) * 16, 0, slc);
  }
  if (right && q == 0 && base + arow < M) sq[t * M + base + arow] = total;
  const int n4 = right * 4 + q;
  if (base + arow < M && n4 < 6)
    st4(__builtin_bit_cast(I4, acc), buf(mix, 80 * M * 96), 16 * ((t * M + base + arow) * 6 + n4),
        0, 0);
#else
  __builtin_trap();
#endif
}

struct CacheEntry {
  Tensor original;
  Tensor packed;
  const void *address;
  int64_t version;
};

static std::mutex &cache_mutex() {
  static std::mutex lock;
  return lock;
}

static std::vector<CacheEntry> &cache_entries() {
  static std::vector<CacheEntry> entries;
  return entries;
}

static Tensor pack_weight_tensor(const Tensor &weight) {
  // [n, residual, slice, a, b, c, d] -> [slice, residual, a, c, n, b, d].
  // The last two axes give each float4 channels (0, 1, 8, 9) of its group.
  at::NoGradGuard no_grad;
  return weight.view({24, 4, 80, 4, 2, 4, 2}).permute({2, 1, 3, 5, 0, 4, 6}).contiguous();
}

// A captured graph holds raw device pointers. Opt-in only via
// SGLANG_HCU_MHC_PACK120=1 for frozen-weight inference paths. Call
// clear_mhc_packed_weight_cache() before reloading weights in eager mode, or
// refresh_mhc_packed_weight(weight) to update cached buffers in place for
// already-captured graphs.
static Tensor packed_weight(const Tensor &weight, hipStream_t stream) {
  const char *mode = std::getenv("SGLANG_HCU_MHC_PACK120");
  if (!mode || std::string_view(mode) != "1") return {};

  const bool tracked = !weight.is_inference();
  std::lock_guard<std::mutex> hold(cache_mutex());
  auto &entries = cache_entries();
  int count = 0;
  const auto version = tracked ? weight._version() : int64_t(-1);
  for (const auto &item : entries) {
    if (item.original.device() != weight.device()) continue;
    ++count;
    if (item.address != weight.data_ptr()) continue;
    if (item.version != version || !item.original.is_alias_of(weight) ||
        item.original.data_ptr() != item.address)
      return {};
    return item.packed;
  }
  if (count >= 96) return {};
  hipStreamCaptureStatus capture;
  C10_CUDA_CHECK(hipStreamIsCapturing(stream, &capture));
  if (capture != hipStreamCaptureStatusNone) return {};
  auto packed = pack_weight_tensor(weight);
  // Warm-up and capture can use different streams. Publish only ready data.
  C10_CUDA_CHECK(hipStreamSynchronize(stream));
  entries.push_back({weight, packed, weight.data_ptr(), version});
  return packed;
}

static void clear_cache() {
  std::lock_guard<std::mutex> hold(cache_mutex());
  cache_entries().clear();
}

static bool refresh_weight(const Tensor &weight, hipStream_t stream) {
  if (!weight.is_cuda() || !weight.is_contiguous() ||
      weight.scalar_type() != torch::kFloat32 || weight.dim() != 2 ||
      weight.size(0) != 24 || weight.size(1) != 20480)
    return false;
  hipStreamCaptureStatus capture;
  C10_CUDA_CHECK(hipStreamIsCapturing(stream, &capture));
  if (capture != hipStreamCaptureStatusNone) return false;

  const bool tracked = !weight.is_inference();
  const auto version = tracked ? weight._version() : int64_t(-1);
  std::lock_guard<std::mutex> hold(cache_mutex());
  for (auto &item : cache_entries()) {
    if (item.original.device() != weight.device()) continue;
    if (item.address != weight.data_ptr()) continue;
    if (!item.original.is_alias_of(weight) || item.original.data_ptr() != item.address)
      continue;
    auto repacked = pack_weight_tensor(weight);
    item.packed.copy_(repacked);
    C10_CUDA_CHECK(hipStreamSynchronize(stream));
    item.version = version;
    return true;
  }
  return false;
}
}  // namespace packed_verify

using Opt = std::optional<Tensor>;

template <bool Post, bool Combine>
void launch(Args p, int rows, hipStream_t stream) {
  if (rows == 96)
    hc_boundary_partial_gfx938<Post, Combine, 4>
        <<<dim3(3, S), 256, 0, stream>>>(p);
  else
    hc_boundary_partial_gfx938<Post, Combine, 4>
        <<<dim3((rows + 31) / 32, S), 256, 0, stream>>>(p, rows);
}

// Inference only. All fallback checks precede the first write. Propagate
// launch failures to the caller so a failed kernel is never retried.
bool hc_boundary_partial_wave4_out(
    const Opt &x, const Tensor &res, const Opt &post, const Opt &comb,
    const Opt &pre, const Tensor &w, const Opt &out, const Opt &y,
    const Tensor &mix, const Tensor &sq) {
  if (!res.is_cuda() || bool(x) != bool(post) || bool(x) != bool(comb) ||
      bool(x) != bool(out) || bool(pre) != bool(y))
    return false;
  if (res.is_nested() || res.dim() != 3 || res.size(0) <= 0 ||
      res.size(0) > MaxRows || res.size(0) % VerifyWidth != 0)
    return false;
  const int M = static_cast<int>(res.size(0));
  auto valid = [&](const Tensor &v, ScalarType ty, IntArrayRef shape,
                   bool padded_rows = false) {
    if (v.device() != res.device() || v.scalar_type() != ty ||
        v.layout() != kStrided || v.is_nested() || v.is_neg() || v.is_conj() ||
        !v.sizes().equals(shape))
      return false;
    // Triton specializes row strides in elements. A stride of 20488 BF16
    // elements is vector-aligned but changes the stats-only reduction tree.
    if (!v.is_contiguous()) {
      if (!padded_rows || v.stride(-1) != 1 ||
          (v.dim() == 3 && v.stride(1) != H) ||
          v.stride(0) < v.numel() / M || v.stride(0) > INT_MAX / M ||
          v.stride(0) % 16 != 0)
        return false;
    }
    unsigned alignment = ty == kBFloat16 ? alignof(B8) : alignof(F4);
    return reinterpret_cast<uintptr_t>(v.data_ptr()) % alignment == 0;
  };
  auto coefficient = [&](const Tensor &v) {
    return valid(v, kFloat, {M, 4}) || valid(v, kFloat, {M, 4, 1});
  };
  if (!valid(res, kBFloat16, {M, 4, H}, true) || !valid(w, kFloat, {N, 4 * H}) ||
      !valid(mix, kFloat, {S, M, N}) || !valid(sq, kFloat, {S, M}) ||
      (x && (!valid(*x, kBFloat16, {M, H}, true) || !coefficient(*post) ||
             !valid(*comb, kFloat, {M, 4, 4}) ||
             !valid(*out, kBFloat16, {M, 4, H}))) ||
      (pre && (!coefficient(*pre) || !valid(*y, kBFloat16, {M, H}))))
    return false;

  // SGLang allocates fresh outputs. Protect direct callers from aliasing.
  const Tensor *args[] = {&sq, &mix, out ? &*out : nullptr, y ? &*y : nullptr,
                          &res, &w, x ? &*x : nullptr, post ? &*post : nullptr,
                          comb ? &*comb : nullptr, pre ? &*pre : nullptr};
  for (int i = 0; i < 4; ++i)
    if (args[i])
      for (int j = i + 1; j < 10; ++j)
        if (args[j] && args[i]->is_alias_of(*args[j]))
          return false;

  std::string_view arch(at::cuda::getDeviceProperties(res.get_device())->gcnArchName);
  if (arch.substr(0, arch.find(':')) != "gfx938")
    return false;
  const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(res.device());
  Args p{x ? static_cast<const B4 *>(x->data_ptr()) : nullptr,
         static_cast<const B4 *>(res.data_ptr()),
         post ? static_cast<const F4 *>(post->data_ptr()) : nullptr,
         comb ? static_cast<const F4 *>(comb->data_ptr()) : nullptr,
         pre ? static_cast<const F4 *>(pre->data_ptr()) : nullptr,
         static_cast<const F4 *>(w.data_ptr()),
         out ? static_cast<B4 *>(out->data_ptr()) : nullptr,
         y ? static_cast<B4 *>(y->data_ptr()) : nullptr,
         static_cast<F4 *>(mix.data_ptr()), sq.data_ptr<float>(),
         x ? int(x->stride(0) / 4) : 0, int(res.stride(0) / 4)};
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (x && pre && x->is_contiguous() && res.is_contiguous()) {
    const auto wp = packed_verify::packed_weight(w, stream);
    if (wp.defined()) {
      using packed_verify::I4;
      // Select from the local VERIFY rows. No global batch or EP assumption.
      auto launch_packed = [&](auto tile) {
        constexpr int Rows = decltype(tile)::value;
        packed_verify::hc_boundary_packed_verify<Rows>
            <<<dim3((M + Rows - 1) / Rows, S), Rows * 8, 0, stream>>>(
                reinterpret_cast<const I4 *>(p.x), reinterpret_cast<const I4 *>(p.res), p.post,
                p.comb, p.pre, wp.data_ptr<float>(), reinterpret_cast<I4 *>(p.out),
                reinterpret_cast<I4 *>(p.y), p.mix, p.sq, M);
      };
      if (M <= 96)
        launch_packed(std::integral_constant<int, 16>{});
      else
        launch_packed(std::integral_constant<int, 32>{});
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return true;
    }
  }
  if (x) {
    if (pre)
      launch<true, true>(p, M, stream);
    else
      launch<true, false>(p, M, stream);
  } else if (pre) {
    launch<false, true>(p, M, stream);
  } else {
    launch<false, false>(p, M, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return true;
}

void clear_mhc_packed_weight_cache() {
  packed_verify::clear_cache();
}

bool refresh_mhc_packed_weight(const at::Tensor &weight) {
  if (!weight.is_cuda()) return false;
  const at::cuda::OptionalCUDAGuard device_guard(weight.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  return packed_verify::refresh_weight(weight, stream);
}
} // namespace hc_boundary_v3
} // namespace aiter
