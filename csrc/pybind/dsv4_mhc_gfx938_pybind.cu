// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "rocm_ops.hpp"
#include "dsv4_mhc_gfx938.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    DSV4_MHC_GFX938_PYBIND;
}
