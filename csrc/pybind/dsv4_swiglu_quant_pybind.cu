// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "rocm_ops.hpp"
#include "dsv4_swiglu_quant.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    DSV4_SWIGLU_QUANT_PYBIND;
}
