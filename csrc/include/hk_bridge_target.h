// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#pragma once

#if !defined(KITTENS_HCU) || (defined(KITTENS_GFX936) == defined(KITTENS_GFX938))
#error "HipKittens requires exactly one HCU target (gfx936 or gfx938)"
#endif
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(KITTENS_GFX936) != defined(__gfx936__) || defined(KITTENS_GFX938) != defined(__gfx938__)
#error "HipKittens target does not match the HIP device architecture"
#endif
#endif

namespace aiter_hk {
#if defined(KITTENS_GFX936)
inline constexpr auto build_arch = "gfx936";
#else
inline constexpr auto build_arch = "gfx938";
#endif
} // namespace aiter_hk
