// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "custom_all_reduce.cuh"

#include <array>
#include <limits>

static void check_hip(hipError_t status)
{
    if(status != hipSuccess)
    {
        std::fprintf(stderr, "%s\n", hipGetErrorString(status));
        std::exit(1);
    }
}

__global__ void check_pack(const float* values, int8_t* output)
{
    constexpr int pack_size = 8;
    const int start = threadIdx.x * pack_size;
    opus::vector_t<float, pack_size> input;
    for(int i = 0; i < pack_size; ++i)
        input[i] = values[start + i];
    const auto packed = aiter::packQuantInt8<pack_size>(input, 1.f);
    for(int i = 0; i < pack_size; ++i)
        output[start + i] = packed[i];
}

int main()
{
    constexpr float inf = std::numeric_limits<float>::infinity();
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    const std::array<float, 16> values{
        0.f, 127.f, -127.f, 128.f, -128.f, inf, -inf, nan,
        0.5f, 1.5f, 2.5f, -0.5f, -1.5f, -2.5f, 126.5f, -126.5f};
    const std::array<int8_t, 16> expected{
        0, 127, -127, 127, -127, 127, -127, 0, 0, 2, 2, 0, -2, -2, 126, -126};
    std::array<int8_t, 16> result{};
    float* device_values = nullptr;
    int8_t* device_result = nullptr;
    check_hip(hipMalloc(&device_values, sizeof(values)));
    check_hip(hipMalloc(&device_result, sizeof(result)));
    check_hip(hipMemcpy(device_values, values.data(), sizeof(values), hipMemcpyHostToDevice));
    check_pack<<<1, 2>>>(device_values, device_result);
    check_hip(hipGetLastError());
    check_hip(hipMemcpy(result.data(), device_result, sizeof(result), hipMemcpyDeviceToHost));
    check_hip(hipFree(device_result));
    check_hip(hipFree(device_values));
    for(size_t i = 0; i < result.size(); ++i)
    {
        if(result[i] != expected[i])
        {
            std::fprintf(stderr, "lane %zu: got %d, expected %d\n", i, result[i], expected[i]);
            return 1;
        }
    }
    std::puts("PASS INT8 pack");
}
