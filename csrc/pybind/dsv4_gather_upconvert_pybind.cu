// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include "rocm_ops.hpp"
#include "dsv4_gather_upconvert.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    DSV4_GATHER_UPCONVERT_PYBIND;
}
