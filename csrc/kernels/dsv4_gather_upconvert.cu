// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <c10/hip/HIPException.h>
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <torch/all.h>

#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <type_traits>

#include "dsv4_gather_upconvert.h"

namespace aiter {
namespace {

using dsv4_bfloat16 = __hip_bfloat16;
using fp32x2_t = float __attribute__((ext_vector_type(2)));
template <uint32_t V>
using u32_c = std::integral_constant<uint32_t, V>;

constexpr uint32_t kWaveSize = 64;
constexpr uint32_t kRowsPerWave = 2;
constexpr uint32_t kDefaultWavesPerBlock = 4;
// On gfx936 (BW200), block=256/512 frequently hits a discrete ~39-41 us stall
// (3154 and 1752 / 16000 cold iters); block=128 cuts it to 3/16000 across
// bs=1..32.
constexpr uint32_t kGfx936WavesPerBlock = 2;

constexpr uint32_t kSwaPageSize = 256;
constexpr uint32_t kDsv4NopeDim = 448;
constexpr uint32_t kDsv4HeadDim = 512;
constexpr uint32_t kDsv4TokenDataBytes = 576;
constexpr uint32_t kDsv4ScaleBytesPerToken = 8;
constexpr uint32_t kDsv4TokenTotalBytes =
    kDsv4TokenDataBytes + kDsv4ScaleBytesPerToken;

template <uint32_t PageSize>
constexpr uint32_t page_shift_v =
    PageSize == 2 ? 1u :
    PageSize == 64 ? 6u :
    PageSize == 128 ? 7u :
    PageSize == 256 ? 8u : 0u;

// Supported targets: gfx938 (aicc HCU packed FP8/BF16 builtins) and gfx936
// (software OCP E4M3FN + RNE BF16). On gfx938, hardware v_cvt_pk_f32_fp8 emits
// qNaN payloads 0x7ff0/0xfff0 (vs 0x7fc0/0xffc0 on the software path).
template <bool HiWord>
__device__ __forceinline__ uint32_t dsv4_fp8_pair_to_bf16x2(uint32_t packed,
                                                           fp32x2_t sv) {
#if defined(__gfx938__)
  const fp32x2_t f =
      __builtin_hcu_cvt_pk_f32_fp8(static_cast<int>(packed), HiWord);
  const fp32x2_t m = __builtin_hcu_pk_mul_f32(f, sv);
  const auto b = __builtin_hcu_cvt_pk_bf16_f32(m[0], m[1], false);
  return __builtin_bit_cast(uint32_t, b);
#else
  constexpr uint32_t shift = HiWord ? 16u : 0u;
  auto fp8_e4m3fn_to_fp32 = [](uint8_t value) -> float {
    const uint32_t sign = static_cast<uint32_t>(value & 0x80u) << 24;
    const uint32_t mag = static_cast<uint32_t>(value & 0x7fu);
    const uint32_t exp = mag >> 3;
    const uint32_t man = mag & 0x7u;
    if (exp == 0u) {
      return __uint_as_float(
          __float_as_uint(static_cast<float>(man) * 0x1.0p-9f) | sign);
    }
    if (mag == 0x7fu) {
      return __uint_as_float(0x7fc00000u | sign);
    }
    return __uint_as_float(sign | ((exp + 120u) << 23) | (man << 20));
  };
  const fp32x2_t f = {
      fp8_e4m3fn_to_fp32(static_cast<uint8_t>((packed >> shift) & 0xffu)),
      fp8_e4m3fn_to_fp32(static_cast<uint8_t>((packed >> (shift + 8u)) & 0xffu)),
  };
  // Lowers to v_pk_mul_f32 on gfx936 under aicc.
  const fp32x2_t m = f * sv;
  uint32_t b0 = __float_as_uint(m[0]);
  uint32_t b1 = __float_as_uint(m[1]);
  b0 += 0x7fffu + ((b0 >> 16) & 1u);
  b1 += 0x7fffu + ((b1 >> 16) & 1u);
  return __builtin_amdgcn_perm(b0, b1, 0x03020706u);
#endif
}

__device__ __forceinline__ uint4 dsv4_convert_8fp8(uint2 in_u2,
                                                   uint64_t scale_pack,
                                                   uint32_t lane) {
  const uint32_t s_lo =
      __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(scale_pack));
  const uint32_t s_hi =
      __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(scale_pack >> 32));
  const uint32_t tile = lane >> 3;
  const uint32_t sw = (tile < 4u) ? s_lo : s_hi;
  const uint32_t scale_u8 = (sw >> ((tile & 3u) << 3)) & 0xffu;
  const float scale = __uint_as_float(scale_u8 << 23);
  const fp32x2_t sv = {scale, scale};
  uint4 ov;
  ov.x = dsv4_fp8_pair_to_bf16x2<false>(in_u2.x, sv);
  ov.y = dsv4_fp8_pair_to_bf16x2<true>(in_u2.x, sv);
  ov.z = dsv4_fp8_pair_to_bf16x2<false>(in_u2.y, sv);
  ov.w = dsv4_fp8_pair_to_bf16x2<true>(in_u2.y, sv);
  return ov;
}

template <uint32_t PageSize>
__device__ __forceinline__ void dsv4_gather_row_w64_from_loc(
    const uint8_t* __restrict__ src_cache,
    int32_t raw_location,
    uint32_t total_locations,
    int64_t page_stride_bytes,
    dsv4_bfloat16* __restrict__ dst,
    int32_t* __restrict__ compact_indices,
    uint32_t output_offset,
    uint32_t lane) {
  const uint32_t loc_u = static_cast<uint32_t>(raw_location);
  uint4 out_vec;
  if (loc_u < total_locations) {
    constexpr uint32_t kShift = page_shift_v<PageSize>;
    constexpr uint32_t kMask = PageSize - 1u;
    const uint32_t u_loc = __builtin_amdgcn_readfirstlane(loc_u);
    const uint32_t page = u_loc >> kShift;
    const uint32_t in_page = u_loc & kMask;
    const int64_t page_base = static_cast<int64_t>(page) * page_stride_bytes;
    const uint8_t* const page_ptr = src_cache + page_base;
    const uint8_t* const data_ptr = page_ptr + (in_page * kDsv4TokenDataBytes);
    const uint8_t* const scale_ptr =
        page_ptr + (PageSize * kDsv4TokenDataBytes +
                    in_page * kDsv4ScaleBytesPerToken);
    if (lane < 56u) {
      const uint2 in_u2 =
          *reinterpret_cast<const uint2*>(data_ptr + (lane << 3));
      const uint64_t scale_pack = *reinterpret_cast<const uint64_t*>(scale_ptr);
      out_vec = dsv4_convert_8fp8(in_u2, scale_pack, lane);
    } else {
      out_vec = *reinterpret_cast<const uint4*>(
          data_ptr + kDsv4NopeDim + ((lane - 56u) << 4));
    }
  } else {
    out_vec = make_uint4(0u, 0u, 0u, 0u);
  }
  dsv4_bfloat16* const out_row =
      dst + static_cast<int64_t>(output_offset) * kDsv4HeadDim;
  *reinterpret_cast<uint4*>(out_row + (lane << 3)) = out_vec;
  if (lane == 0u) {
    compact_indices[output_offset] = static_cast<int32_t>(output_offset);
  }
}

// Fast 2-row overlapped gather from the same cache (preserves global
// addrspace(1), zero local pointer arrays, zero readfirstlane between loads).
template <uint32_t PageSize>
__device__ __forceinline__ void dsv4_gather_two_rows_same_cache(
    const uint8_t* __restrict__ src_cache,
    int32_t raw_loc0,
    int32_t raw_loc1,
    uint32_t total_locations,
    int64_t page_stride_bytes,
    dsv4_bfloat16* __restrict__ dst,
    int32_t* __restrict__ compact_indices,
    uint32_t out_off0,
    uint32_t lane) {
  const uint32_t u0 = __builtin_amdgcn_readfirstlane(raw_loc0);
  const uint32_t u1 = __builtin_amdgcn_readfirstlane(raw_loc1);
  if (u0 < total_locations && u1 < total_locations) {
    constexpr uint32_t kShift = page_shift_v<PageSize>;
    constexpr uint32_t kMask = PageSize - 1u;
    const uint32_t p0 = u0 >> kShift;
    const uint32_t ip0 = u0 & kMask;
    const uint32_t p1 = u1 >> kShift;
    const uint32_t ip1 = u1 & kMask;
    const uint8_t* const pp0 =
        src_cache + static_cast<int64_t>(p0) * page_stride_bytes;
    const uint8_t* const pp1 =
        src_cache + static_cast<int64_t>(p1) * page_stride_bytes;
    const uint32_t doff0 = ip0 * kDsv4TokenDataBytes;
    const uint32_t doff1 = ip1 * kDsv4TokenDataBytes;
    const uint32_t soff0 =
        PageSize * kDsv4TokenDataBytes + ip0 * kDsv4ScaleBytesPerToken;
    const uint32_t soff1 =
        PageSize * kDsv4TokenDataBytes + ip1 * kDsv4ScaleBytesPerToken;
    dsv4_bfloat16* const orow0 =
        dst + static_cast<int64_t>(out_off0) * kDsv4HeadDim;
    dsv4_bfloat16* const orow1 = orow0 + kDsv4HeadDim;

    // Keep load / convert / store separate: do not move stores into the first
    // branch, otherwise aicc emits s_waitcnt vmcnt(1) right after RoPE loads
    // and stalls NoPE load issue behind the first RoPE round-trip.
    const uint32_t loff = lane << 3;
    uint2 d0, d1;
    uint64_t s0, s1;
    uint4 ov0, ov1;
    if (lane < 56u) {
      d0 = *reinterpret_cast<const uint2*>(pp0 + doff0 + loff);
      s0 = *reinterpret_cast<const uint64_t*>(pp0 + soff0);
      d1 = *reinterpret_cast<const uint2*>(pp1 + doff1 + loff);
      s1 = *reinterpret_cast<const uint64_t*>(pp1 + soff1);
    } else {
      const uint32_t roff = kDsv4NopeDim + ((lane - 56u) << 4);
      ov0 = *reinterpret_cast<const uint4*>(pp0 + doff0 + roff);
      ov1 = *reinterpret_cast<const uint4*>(pp1 + doff1 + roff);
    }
    if (lane < 56u) {
      ov0 = dsv4_convert_8fp8(d0, s0, lane);
      ov1 = dsv4_convert_8fp8(d1, s1, lane);
    }
    *reinterpret_cast<uint4*>(orow0 + loff) = ov0;
    *reinterpret_cast<uint4*>(orow1 + loff) = ov1;
    if (lane == 0u) {
      compact_indices[out_off0] = static_cast<int32_t>(out_off0);
      compact_indices[out_off0 + 1u] = static_cast<int32_t>(out_off0 + 1u);
    }
  } else {
    dsv4_gather_row_w64_from_loc<PageSize>(
        src_cache, raw_loc0, total_locations, page_stride_bytes, dst,
        compact_indices, out_off0, lane);
    dsv4_gather_row_w64_from_loc<PageSize>(
        src_cache, raw_loc1, total_locations, page_stride_bytes, dst,
        compact_indices, out_off0 + 1u, lane);
  }
}

template <uint32_t ExtraPage, uint32_t Group>
__device__ __forceinline__ void handle_one_col(
    const uint8_t* __restrict__ a,
    const int32_t* __restrict__ ai,
    const uint8_t* __restrict__ b,
    const int32_t* __restrict__ bi,
    dsv4_bfloat16* __restrict__ out,
    int32_t* __restrict__ compact,
    uint32_t q,
    uint32_t col,
    uint32_t ak,
    uint32_t bk,
    uint32_t combined,
    uint32_t alq,
    uint32_t blq,
    uint32_t member,
    uint32_t leader,
    uint32_t lead_al,
    uint32_t total_a,
    uint32_t total_b,
    int64_t astride,
    int64_t bstride,
    uint32_t lane) {
  if (col >= combined) return;
  const uint32_t out_off = q * combined + col;
  if (col < alq) {
    const int32_t loc = ai[q * ak + col];
    if constexpr (Group > 1u) {
      if (member != 0u) {
        // LightOp compares the same SWA column for G5 and shifts only for G6.
        uint32_t lead_col = col;
        if constexpr (Group == 6u) {
          lead_col = col + member < ak ? col + member : col + member - ak;
        }
        if (lead_col < lead_al && static_cast<uint32_t>(loc) < total_a &&
            ai[leader * ak + lead_col] == loc) {
          if (lane == 0u) {
            compact[out_off] =
                static_cast<int32_t>(leader * combined + lead_col);
          }
          return;
        }
      }
    }
    dsv4_gather_row_w64_from_loc<kSwaPageSize>(
        a, loc, total_a, astride, out, compact, out_off, lane);
  } else if (col < alq + blq) {
    const int32_t loc = bi[q * bk + (col - alq)];
    dsv4_gather_row_w64_from_loc<ExtraPage>(
        b, loc, total_b, bstride, out, compact, out_off, lane);
  } else {
    dsv4_bfloat16* const out_row =
        out + static_cast<int64_t>(out_off) * kDsv4HeadDim;
    *reinterpret_cast<uint4*>(out_row + (lane << 3)) =
        make_uint4(0u, 0u, 0u, 0u);
    if (lane == 0u) compact[out_off] = 0;
  }
}

__global__ void dsv4_add_lengths_kernel(
    const int32_t* __restrict__ al,
    const int32_t* __restrict__ bl,
    int32_t* __restrict__ out_len,
    int64_t q) {
  const int64_t i =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < q) {
    out_len[i] = static_cast<int32_t>(
        static_cast<uint32_t>(al[i]) + static_cast<uint32_t>(bl[i]));
  }
}

__device__ __forceinline__ uint32_t dsv4_clamp_len(int32_t v, uint32_t limit) {
  return min(static_cast<uint32_t>(max(v, 0)), limit);
}

template <uint32_t ExtraPage, uint32_t Group, uint32_t WavesPerBlock>
__global__ __launch_bounds__(WavesPerBlock * kWaveSize) void
dsv4_gather_compact_w64_kernel(
    const uint8_t* __restrict__ a,
    const int32_t* __restrict__ ai,
    const int32_t* __restrict__ al,
    const uint8_t* __restrict__ b,
    const int32_t* __restrict__ bi,
    const int32_t* __restrict__ bl,
    dsv4_bfloat16* __restrict__ out,
    int32_t* __restrict__ compact,
    int32_t* __restrict__ out_len,
    uint32_t ak,
    uint32_t bk,
    uint32_t total_a,
    uint32_t total_b,
    int64_t astride,
    int64_t bstride) {
  const uint32_t q = blockIdx.y;
  const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
  const uint32_t lane = threadIdx.x & 63u;
  const uint32_t combined = ak + bk;
  const uint32_t col0 = (blockIdx.x * WavesPerBlock + wave) * kRowsPerWave;
  if (col0 >= combined) return;

  const int32_t alq_i = al[q];
  const int32_t blq_i = bl[q];
  if (out_len != nullptr && blockIdx.x == 0u && wave == 0u && lane == 0u) {
    out_len[q] = static_cast<int32_t>(
        static_cast<uint32_t>(alq_i) + static_cast<uint32_t>(blq_i));
  }

  const uint32_t alq = dsv4_clamp_len(alq_i, ak);
  const uint32_t blq = dsv4_clamp_len(blq_i, bk);

  // Fast overlapped 2-row path when both columns lie inside extra.
  if (col0 >= alq && col0 + 1u < alq + blq) {
    const uint32_t bcol0 = col0 - alq;
    const int32_t loc0 = bi[q * bk + bcol0];
    const int32_t loc1 = bi[q * bk + bcol0 + 1u];
    dsv4_gather_two_rows_same_cache<ExtraPage>(
        b, loc0, loc1, total_b, bstride, out, compact, q * combined + col0,
        lane);
    return;
  }

  uint32_t member = 0u;
  uint32_t leader = q;
  uint32_t lead_al = 0u;
  if constexpr (Group > 1u) {
    member = q % Group;
    if (member != 0u && col0 < ak) {
      leader = q - member;
      const int32_t la_i = al[leader];
      lead_al = dsv4_clamp_len(la_i, ak);
    }
  }

  // Fast overlapped 2-row path for SWA when group==1 or leader.
  if (col0 + 1u < alq && (Group == 1u || member == 0u)) {
    const int32_t loc0 = ai[q * ak + col0];
    const int32_t loc1 = ai[q * ak + col0 + 1u];
    dsv4_gather_two_rows_same_cache<kSwaPageSize>(
        a, loc0, loc1, total_a, astride, out, compact, q * combined + col0,
        lane);
    return;
  }

  handle_one_col<ExtraPage, Group>(
      a, ai, b, bi, out, compact, q, col0, ak, bk, combined, alq, blq, member,
      leader, lead_al, total_a, total_b, astride, bstride, lane);
  handle_one_col<ExtraPage, Group>(
      a, ai, b, bi, out, compact, q, col0 + 1u, ak, bk, combined, alq, blq,
      member, leader, lead_al, total_a, total_b, astride, bstride, lane);
}

void check_common(
    const torch::Tensor& a,
    const torch::Tensor& ai,
    const torch::Tensor& al,
    const torch::Tensor& b,
    const torch::Tensor& bi,
    const torch::Tensor& bl,
    const torch::Tensor& out,
    const torch::Tensor& compact,
    int64_t page) {
  TORCH_CHECK(page == 2 || page == 64 || page == 128 || page == 256,
              "extra_page_size must be 2, 64, 128, or 256, got ", page);
  TORCH_CHECK(a.is_cuda() && b.is_cuda() && a.scalar_type() == at::kByte &&
                  b.scalar_type() == at::kByte,
              "swa_cache and extra_cache must be uint8 CUDA tensors");
  TORCH_CHECK(ai.dim() == 2 && bi.dim() == 2 && ai.size(0) == bi.size(0),
              "swa_indices and extra_indices must be 2-D with matching Q");
  TORCH_CHECK(ai.scalar_type() == at::kInt && bi.scalar_type() == at::kInt &&
                  al.scalar_type() == at::kInt && bl.scalar_type() == at::kInt,
              "indices and lengths must be int32");
  TORCH_CHECK(ai.is_contiguous() && bi.is_contiguous() && al.is_contiguous() &&
                  bl.is_contiguous(),
              "indices and lengths must be contiguous");
  const int64_t q = ai.size(0);
  const int64_t ak = ai.size(1);
  const int64_t bk = bi.size(1);
  const int64_t k = ak + bk;
  TORCH_CHECK(al.numel() == q && bl.numel() == q,
              "swa_lengths and extra_lengths must have Q elements");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.is_contiguous() &&
                  out.numel() == q * k * kDsv4HeadDim,
              "out must be contiguous bfloat16 with Q * (Ka + Kb) * 512 elements");
  TORCH_CHECK(out.numel() == 0 ||
                  reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0,
              "out data pointer must be 16-byte aligned");
  TORCH_CHECK(compact.scalar_type() == at::kInt && compact.is_contiguous() &&
                  compact.numel() == q * k,
              "compact_indices must be contiguous int32 with Q * (Ka + Kb) elements");
  for (const torch::Tensor* t : {&ai, &al, &b, &bi, &bl, &out, &compact}) {
    TORCH_CHECK(t->device() == a.device(),
                "all tensors must be on the same device as swa_cache");
  }
  constexpr int64_t kRowBytes = kDsv4TokenTotalBytes;
  TORCH_CHECK(a.dim() == 4 && a.size(1) == kSwaPageSize && a.size(2) == 1 &&
                  a.size(3) == kRowBytes &&
                  a.stride(0) >= static_cast<int64_t>(kSwaPageSize) * kRowBytes,
              "swa_cache must have shape [pages, 256, 1, 584] with stride(0) >= 256 * 584");
  TORCH_CHECK(b.dim() == 4 && b.size(1) == page && b.size(2) == 1 &&
                  b.size(3) == kRowBytes && b.stride(0) >= page * kRowBytes,
              "extra_cache must have shape [pages, extra_page_size, 1, 584] with stride(0) >= page * 584");
  TORCH_CHECK(a.stride(3) == 1 && a.stride(2) == kRowBytes &&
                  a.stride(1) == kRowBytes,
              "swa_cache inner strides must be compact");
  TORCH_CHECK(b.stride(3) == 1 && b.stride(2) == kRowBytes &&
                  b.stride(1) == kRowBytes,
              "extra_cache inner strides must be compact");
  TORCH_CHECK(a.numel() == 0 ||
                  reinterpret_cast<uintptr_t>(a.data_ptr()) % 16 == 0,
              "swa_cache data pointer must be 16-byte aligned");
  TORCH_CHECK(a.stride(0) % 16 == 0,
              "swa_cache stride(0) must be a multiple of 16 bytes");
  TORCH_CHECK(b.numel() == 0 ||
                  reinterpret_cast<uintptr_t>(b.data_ptr()) % 16 == 0,
              "extra_cache data pointer must be 16-byte aligned");
  TORCH_CHECK(b.stride(0) % 16 == 0,
              "extra_cache stride(0) must be a multiple of 16 bytes");
  TORCH_CHECK(q == 0 || k <= std::numeric_limits<int32_t>::max() / q,
              "Q * (Ka + Kb) overflows int32");
  TORCH_CHECK(a.size(0) <=
                  std::numeric_limits<int32_t>::max() / kSwaPageSize,
              "swa_cache total slots overflow int32");
  TORCH_CHECK(b.size(0) <= std::numeric_limits<int32_t>::max() / page,
              "extra_cache total slots overflow int32");
}

bool is_gfx936_device(c10::DeviceIndex dev) {
  thread_local c10::DeviceIndex cached_dev = -1;
  thread_local bool cached_val = false;
  if (dev != cached_dev) {
    const char* arch = at::cuda::getDeviceProperties(dev)->gcnArchName;
    cached_val = std::strncmp(arch, "gfx936", 6) == 0 &&
                 (arch[6] == ':' || arch[6] == '\0');
    cached_dev = dev;
  }
  return cached_val;
}

}  // namespace

void dsv4_gather_upconvert_compact_k_cache_paged(
    const torch::Tensor& swa_cache,
    const torch::Tensor& swa_indices,
    const torch::Tensor& swa_lengths,
    const torch::Tensor& extra_cache,
    const torch::Tensor& extra_indices,
    const torch::Tensor& extra_lengths,
    const torch::Tensor& out,
    const torch::Tensor& compact_indices,
    int64_t extra_page_size,
    int64_t reuse_group,
    const std::optional<torch::Tensor>& out_lengths) {
  TORCH_CHECK(reuse_group == 1 || reuse_group == 5 || reuse_group == 6,
              "reuse_group must be 1, 5 or 6, got ", reuse_group);
  check_common(swa_cache, swa_indices, swa_lengths, extra_cache, extra_indices,
               extra_lengths, out, compact_indices, extra_page_size);

  const int64_t q = swa_indices.size(0);
  const int64_t ak = swa_indices.size(1);
  const int64_t bk = extra_indices.size(1);
  const int64_t k = ak + bk;
  const auto* al_ptr = swa_lengths.data_ptr<int32_t>();
  const auto* bl_ptr = extra_lengths.data_ptr<int32_t>();
  int32_t* out_len_ptr = nullptr;
  if (out_lengths.has_value()) {
    const torch::Tensor& ol = *out_lengths;
    TORCH_CHECK(ol.scalar_type() == at::kInt && ol.is_contiguous() &&
                    ol.numel() == q,
                "out_lengths must be contiguous int32 with Q elements");
    TORCH_CHECK(ol.device() == swa_cache.device(),
                "out_lengths must be on the same device as swa_cache");
    out_len_ptr = ol.data_ptr<int32_t>();
    if (q > 0) {
      const auto overlaps = [](const int32_t* p1, const int32_t* p2,
                               size_t bytes) {
        const auto a0 = reinterpret_cast<uintptr_t>(p1);
        const auto b0 = reinterpret_cast<uintptr_t>(p2);
        return a0 < b0 + bytes && b0 < a0 + bytes;
      };
      const size_t len_bytes = static_cast<size_t>(q) * sizeof(int32_t);
      TORCH_CHECK(!overlaps(out_len_ptr, al_ptr, len_bytes) &&
                      !overlaps(out_len_ptr, bl_ptr, len_bytes),
                  "out_lengths must not overlap swa_lengths or extra_lengths");
    }
  }
  if (!q) return;

  const at::hip::OptionalHIPGuardMasqueradingAsCUDA device_guard(
      at::device_of(swa_cache));
  const hipStream_t stream = at::hip::getCurrentHIPStream();
  if (!k) {
    if (out_len_ptr != nullptr) {
      constexpr int64_t kAddThreads = 256;
      const uint32_t blocks =
          static_cast<uint32_t>((q + kAddThreads - 1) / kAddThreads);
      dsv4_add_lengths_kernel<<<blocks, kAddThreads, 0, stream>>>(
          al_ptr, bl_ptr, out_len_ptr, q);
      C10_HIP_CHECK(hipGetLastError());
    }
    return;
  }

  TORCH_CHECK(q % reuse_group == 0, "queries must form complete groups");
  TORCH_CHECK(reuse_group != 6 || ak >= 5,
              "group 6 requires at least five SWA columns");

  const uint32_t total_a =
      static_cast<uint32_t>(swa_cache.size(0) * kSwaPageSize);
  const uint32_t total_b =
      static_cast<uint32_t>(extra_cache.size(0) * extra_page_size);
  const bool use_gfx936 = is_gfx936_device(swa_cache.device().index());
  const auto* a_ptr = swa_cache.data_ptr<uint8_t>();
  const auto* ai_ptr = swa_indices.data_ptr<int32_t>();
  const auto* b_ptr = extra_cache.data_ptr<uint8_t>();
  const auto* bi_ptr = extra_indices.data_ptr<int32_t>();
  auto* out_ptr = reinterpret_cast<dsv4_bfloat16*>(out.data_ptr());
  auto* compact_ptr = compact_indices.data_ptr<int32_t>();
  const auto ak_u32 = static_cast<uint32_t>(ak);
  const auto bk_u32 = static_cast<uint32_t>(bk);
  const auto astride = swa_cache.stride(0);
  const auto bstride = extra_cache.stride(0);

  auto dispatch = [&](auto g_tag, auto w_tag) {
    constexpr uint32_t G = decltype(g_tag)::value;
    constexpr uint32_t W = decltype(w_tag)::value;
    constexpr int64_t kRowsPerBlock = static_cast<int64_t>(W * kRowsPerWave);
    const dim3 grid(
        static_cast<uint32_t>((k + kRowsPerBlock - 1) / kRowsPerBlock),
        static_cast<uint32_t>(q));
    const dim3 block(W * kWaveSize);
    auto launch = [&](auto p_tag) {
      constexpr uint32_t P = decltype(p_tag)::value;
      dsv4_gather_compact_w64_kernel<P, G, W><<<grid, block, 0, stream>>>(
          a_ptr, ai_ptr, al_ptr, b_ptr, bi_ptr, bl_ptr, out_ptr, compact_ptr,
          out_len_ptr, ak_u32, bk_u32, total_a, total_b, astride, bstride);
    };
    switch (extra_page_size) {
      case 2:
        launch(u32_c<2>{});
        break;
      case 64:
        launch(u32_c<64>{});
        break;
      case 128:
        launch(u32_c<128>{});
        break;
      default:
        launch(u32_c<256>{});
        break;
    }
  };
  auto dispatch_group = [&](auto w_tag) {
    if (reuse_group == 6) {
      dispatch(u32_c<6>{}, w_tag);
    } else if (reuse_group == 5) {
      dispatch(u32_c<5>{}, w_tag);
    } else {
      dispatch(u32_c<1>{}, w_tag);
    }
  };
  if (use_gfx936) {
    dispatch_group(u32_c<kGfx936WavesPerBlock>{});
  } else {
    dispatch_group(u32_c<kDefaultWavesPerBlock>{});
  }
  C10_HIP_CHECK(hipGetLastError());
}

}  // namespace aiter
