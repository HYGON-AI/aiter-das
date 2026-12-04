// SPDX-License-Identifier: MIT
// Modifications Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// Native hardware SDMA 8-GPU variable-length all_to_allv for gfx936.
// Uses 1 dedicated non-blocking SDMA stream, ring-shifted
// hipMemcpyPeerAsync (HSA_ENABLE_SDMA=1), 1 single raw hipMalloc IPC receive arena
// with disjoint zero-copy slots, and uncached system-scope GPU atomic barriers.

#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPCachingAllocator.h>
#include <c10/hip/HIPStream.h>
#include <optional>
#include <hip/hip_ext.h>
#include <hip/hip_runtime.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)
namespace aiter {

class SdmaWork {
public:
    SdmaWork(uint32_t ev_idx, uint64_t generation, at::Tensor keep_input, at::Tensor keep_output);
    SdmaWork() = default;
    ~SdmaWork() = default;

    SdmaWork(const SdmaWork&) = delete;
    SdmaWork& operator=(const SdmaWork&) = delete;
    SdmaWork(SdmaWork&&) noexcept = default;
    SdmaWork& operator=(SdmaWork&&) noexcept = default;

    void wait();
    bool is_waited() const { return waited_; }

private:
    uint32_t ev_idx_ = 0;
    uint64_t generation_ = 0;
    std::optional<at::Tensor> keep_input_;
    std::optional<at::Tensor> keep_output_;
    bool waited_ = true;
};

namespace {

static constexpr int kWorldSize = 8;
static constexpr int kEventPoolSize = 32;
static constexpr size_t kFlagsBytes = 4096;

static_assert(sizeof(hipIpcMemHandle_t) == 64, "Expected 64-byte hipIpcMemHandle_t");

#define SDMA_HIP_CHECK(expr)                                                          \
    do {                                                                              \
        hipError_t _err = (expr);                                                     \
        TORCH_CHECK(                                                                  \
            _err == hipSuccess,                                                       \
            "SDMA HIP error in ", #expr, ": ", hipGetErrorString(_err),               \
            " (code ", static_cast<int>(_err), ")"                                    \
        );                                                                            \
    } while (0)

struct FlagPtrs8 {
    uint64_t* ptr[kWorldSize];
};

// Lightweight 1-wavefront (0-LDS) cross-HCU system-scope GPU barrier over
// hipDeviceMallocUncached IPC flags. Uses 64-bit monotonic sequence numbers
// with no premature timeout break so slow first-step compilation skew never
// corrupts data.
__global__ void __launch_bounds__(64)
sdma_gpu_barrier_kernel(
    FlagPtrs8 peer_flags,
    uint64_t* __restrict__ local_flags,
    int rank,
    int world_size,
    uint64_t seq
) {
    __threadfence_system();
    const int tid = threadIdx.x;
    if (tid < world_size) {
        __hip_atomic_store(
            &peer_flags.ptr[tid][rank],
            seq,
            __ATOMIC_RELEASE,
            __HIP_MEMORY_SCOPE_SYSTEM
        );
    }
    if (tid < world_size) {
        while (
            __hip_atomic_load(
                &local_flags[tid],
                __ATOMIC_ACQUIRE,
                __HIP_MEMORY_SCOPE_SYSTEM
            ) < seq
        ) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __threadfence_system();
}

struct SdmaContext {
    bool initialized = false;
    int rank = -1;
    int world_size = 0;
    uint64_t init_generation = 0;

    // Persistent stream + event ring reused across release/reinit to avoid stream churn.
    bool stream_created = false;
    int stream_device = -1;
    hipStream_t sdma_stream = nullptr;
    hipEvent_t ready_events[kEventPoolSize] = {};
    hipEvent_t done_events[kEventPoolSize] = {};
    uint32_t event_cursor = 0;

    bool peer_access_enabled = false;

    // Raw hipMalloc arena and uncached barrier flags (released explicitly via release()).
    size_t arena_bytes = 0;
    void* local_arena = nullptr;
    void* peer_arena[kWorldSize] = {};
    bool peer_arena_opened[kWorldSize] = {};

    uint64_t* local_flags = nullptr;
    uint64_t* peer_flags[kWorldSize] = {};
    bool peer_flags_opened[kWorldSize] = {};

    uint64_t barrier_seq = 0;
    std::atomic<int64_t> active_views{0};
};

static SdmaContext g_ctx;

static inline void enqueue_gpu_barrier() {
    FlagPtrs8 fp;
    for (int i = 0; i < kWorldSize; ++i) {
        fp.ptr[i] = g_ctx.peer_flags[i];
    }
    g_ctx.barrier_seq += 1;
    sdma_gpu_barrier_kernel<<<dim3(1), dim3(64), 0, g_ctx.sdma_stream>>>(
        fp, g_ctx.local_flags, g_ctx.rank, kWorldSize, g_ctx.barrier_seq
    );
    SDMA_HIP_CHECK(hipGetLastError());
}

} // namespace

SdmaWork::SdmaWork(
    uint32_t ev_idx,
    uint64_t generation,
    at::Tensor keep_input,
    at::Tensor keep_output
)
    : ev_idx_(ev_idx),
      generation_(generation),
      keep_input_(std::move(keep_input)),
      keep_output_(std::move(keep_output)),
      waited_(false) {}

void SdmaWork::wait() {
    if (waited_) {
        return;
    }
    waited_ = true;
    if (g_ctx.stream_created && generation_ == g_ctx.init_generation) {
        c10::OptionalDeviceGuard guard(at::Device(at::kCUDA, g_ctx.rank));
        hipStream_t caller_stream = c10::hip::getCurrentHIPStream(g_ctx.rank).stream();
        SDMA_HIP_CHECK(hipStreamWaitEvent(caller_stream, g_ctx.done_events[ev_idx_], 0));
    }
    keep_input_.reset();
    keep_output_.reset();
}

std::pair<pybind11::bytes, pybind11::bytes> sdma_alloc_local(
    int64_t rank,
    int64_t world_size,
    int64_t arena_bytes
) {
    TORCH_CHECK(world_size == kWorldSize, "sdma_all_to_all requires world_size == 8, got ", world_size);
    TORCH_CHECK(rank >= 0 && rank < kWorldSize, "invalid rank ", rank);
    const char* arch = at::cuda::getDeviceProperties(static_cast<int>(rank))->gcnArchName;
    TORCH_CHECK(std::strncmp(arch, "gfx936", 6) == 0 && (arch[6] == ':' || arch[6] == 0),
                "sdma_all_to_all is specialized for gfx936");
    TORCH_CHECK(arena_bytes > 0 && (arena_bytes & 255) == 0, "arena_bytes must be positive 256B-aligned");
    TORCH_CHECK(!g_ctx.initialized, "sdma_all_to_all is already initialized; call release() first");
    TORCH_CHECK(g_ctx.local_arena == nullptr && g_ctx.local_flags == nullptr,
                "sdma_all_to_all has unreleased local buffers");

    c10::OptionalDeviceGuard guard(at::Device(at::kCUDA, static_cast<int>(rank)));

    if (!g_ctx.peer_access_enabled) {
        for (int d = 0; d < kWorldSize; ++d) {
            if (d == static_cast<int>(rank)) continue;
            hipError_t e = hipDeviceEnablePeerAccess(d, 0);
            TORCH_CHECK(
                e == hipSuccess || e == hipErrorPeerAccessAlreadyEnabled,
                "hipDeviceEnablePeerAccess(", d, ") failed on rank ", rank, ": ", hipGetErrorString(e)
            );
        }
        g_ctx.peer_access_enabled = true;
    }

    if (!g_ctx.stream_created) {
        SDMA_HIP_CHECK(hipStreamCreateWithFlags(&g_ctx.sdma_stream, hipStreamNonBlocking));
        for (int i = 0; i < kEventPoolSize; ++i) {
            SDMA_HIP_CHECK(hipEventCreateWithFlags(&g_ctx.ready_events[i], hipEventDisableTiming));
            SDMA_HIP_CHECK(hipEventCreateWithFlags(&g_ctx.done_events[i], hipEventDisableTiming));
        }
        g_ctx.stream_created = true;
        g_ctx.stream_device = static_cast<int>(rank);
        g_ctx.event_cursor = 0;
    } else {
        TORCH_CHECK(g_ctx.stream_device == static_cast<int>(rank),
                    "sdma_all_to_all rank changed from ", g_ctx.stream_device, " to ", rank);
    }

    void* arena = nullptr;
    void* flags = nullptr;
    hipError_t e_arena = hipMalloc(&arena, static_cast<size_t>(arena_bytes));
    TORCH_CHECK(e_arena == hipSuccess && arena != nullptr,
                "hipMalloc(", arena_bytes, ") failed for SDMA arena: ", hipGetErrorString(e_arena));

    hipError_t e_flags = hipExtMallocWithFlags(&flags, kFlagsBytes, hipDeviceMallocUncached);
    if (e_flags != hipSuccess || flags == nullptr) {
        (void)hipFree(arena);
        TORCH_CHECK(false, "hipExtMallocWithFlags(uncached) failed for SDMA flags: ", hipGetErrorString(e_flags));
    }

    hipError_t e_zero = hipMemsetAsync(flags, 0, kFlagsBytes, g_ctx.sdma_stream);
    hipError_t e_sync = (e_zero == hipSuccess) ? hipStreamSynchronize(g_ctx.sdma_stream) : e_zero;
    if (e_sync != hipSuccess) {
        (void)hipFree(flags);
        (void)hipFree(arena);
        TORCH_CHECK(false, "SDMA flag zero-init failed: ", hipGetErrorString(e_sync));
    }

    hipIpcMemHandle_t arena_h;
    hipIpcMemHandle_t flags_h;
    hipError_t e_h1 = hipIpcGetMemHandle(&arena_h, arena);
    hipError_t e_h2 = (e_h1 == hipSuccess) ? hipIpcGetMemHandle(&flags_h, flags) : e_h1;
    if (e_h2 != hipSuccess) {
        (void)hipFree(flags);
        (void)hipFree(arena);
        TORCH_CHECK(false, "hipIpcGetMemHandle failed: ", hipGetErrorString(e_h2));
    }

    g_ctx.rank = static_cast<int>(rank);
    g_ctx.world_size = static_cast<int>(world_size);
    g_ctx.arena_bytes = static_cast<size_t>(arena_bytes);
    g_ctx.local_arena = arena;
    g_ctx.local_flags = reinterpret_cast<uint64_t*>(flags);
    g_ctx.barrier_seq = 0;

    return {
        pybind11::bytes(reinterpret_cast<const char*>(&arena_h), sizeof(hipIpcMemHandle_t)),
        pybind11::bytes(reinterpret_cast<const char*>(&flags_h), sizeof(hipIpcMemHandle_t)),
    };
}

void sdma_open_peers(
    const std::vector<pybind11::bytes>& arena_handles,
    const std::vector<pybind11::bytes>& flags_handles
) {
    TORCH_CHECK(g_ctx.local_arena != nullptr && g_ctx.local_flags != nullptr,
                "sdma_alloc_local must be called before sdma_open_peers");
    TORCH_CHECK(!g_ctx.initialized, "sdma_all_to_all peers already opened");
    TORCH_CHECK(arena_handles.size() == kWorldSize && flags_handles.size() == kWorldSize,
                "expected 8 IPC handles for arena and flags");

    c10::OptionalDeviceGuard guard(at::Device(at::kCUDA, g_ctx.rank));

    for (int p = 0; p < kWorldSize; ++p) {
        g_ctx.peer_arena[p] = nullptr;
        g_ctx.peer_arena_opened[p] = false;
        g_ctx.peer_flags[p] = nullptr;
        g_ctx.peer_flags_opened[p] = false;
    }

    for (int p = 0; p < kWorldSize; ++p) {
        if (p == g_ctx.rank) {
            g_ctx.peer_arena[p] = g_ctx.local_arena;
            g_ctx.peer_flags[p] = g_ctx.local_flags;
            continue;
        }
        std::string ah_str = arena_handles[p];
        std::string fh_str = flags_handles[p];
        TORCH_CHECK(ah_str.size() == sizeof(hipIpcMemHandle_t), "invalid arena IPC handle size");
        TORCH_CHECK(fh_str.size() == sizeof(hipIpcMemHandle_t), "invalid flags IPC handle size");

        hipIpcMemHandle_t ah;
        hipIpcMemHandle_t fh;
        std::memcpy(&ah, ah_str.data(), sizeof(hipIpcMemHandle_t));
        std::memcpy(&fh, fh_str.data(), sizeof(hipIpcMemHandle_t));

        void* pa = nullptr;
        hipError_t e1 = hipIpcOpenMemHandle(&pa, ah, hipIpcMemLazyEnablePeerAccess);
        if (e1 != hipSuccess || pa == nullptr) {
            sdma_close_peers();
            TORCH_CHECK(false, "hipIpcOpenMemHandle(arena, peer=", p, ") failed: ", hipGetErrorString(e1));
        }
        g_ctx.peer_arena[p] = pa;
        g_ctx.peer_arena_opened[p] = true;

        void* pf = nullptr;
        hipError_t e2 = hipIpcOpenMemHandle(&pf, fh, hipIpcMemLazyEnablePeerAccess);
        if (e2 != hipSuccess || pf == nullptr) {
            sdma_close_peers();
            TORCH_CHECK(false, "hipIpcOpenMemHandle(flags, peer=", p, ") failed: ", hipGetErrorString(e2));
        }
        g_ctx.peer_flags[p] = reinterpret_cast<uint64_t*>(pf);
        g_ctx.peer_flags_opened[p] = true;
    }

    g_ctx.barrier_seq = 0;
    g_ctx.init_generation += 1;
    g_ctx.initialized = true;
}

void sdma_sync_and_check_idle() {
    if (!g_ctx.initialized) {
        return;
    }
    int64_t views = g_ctx.active_views.load(std::memory_order_acquire);
    TORCH_CHECK(
        views == 0,
        "Cannot release SDMA arena while ", views, " zero-copy recv tensor view(s) are still alive"
    );
    c10::OptionalDeviceGuard guard(at::Device(at::kCUDA, g_ctx.rank));
    SDMA_HIP_CHECK(hipStreamSynchronize(g_ctx.sdma_stream));
}

void sdma_close_peers() {
    if (g_ctx.rank >= 0) {
        c10::OptionalDeviceGuard guard(at::Device(at::kCUDA, g_ctx.rank));
        for (int p = 0; p < kWorldSize; ++p) {
            if (g_ctx.peer_arena_opened[p] && g_ctx.peer_arena[p] != nullptr) {
                (void)hipIpcCloseMemHandle(g_ctx.peer_arena[p]);
            }
            if (g_ctx.peer_flags_opened[p] && g_ctx.peer_flags[p] != nullptr) {
                (void)hipIpcCloseMemHandle(g_ctx.peer_flags[p]);
            }
            g_ctx.peer_arena[p] = nullptr;
            g_ctx.peer_arena_opened[p] = false;
            g_ctx.peer_flags[p] = nullptr;
            g_ctx.peer_flags_opened[p] = false;
        }
    }
    g_ctx.initialized = false;
    g_ctx.init_generation += 1;
}

void sdma_free_local() {
    if (g_ctx.rank >= 0) {
        c10::OptionalDeviceGuard guard(at::Device(at::kCUDA, g_ctx.rank));
        if (g_ctx.local_arena != nullptr) {
            SDMA_HIP_CHECK(hipFree(g_ctx.local_arena));
            g_ctx.local_arena = nullptr;
        }
        if (g_ctx.local_flags != nullptr) {
            SDMA_HIP_CHECK(hipFree(g_ctx.local_flags));
            g_ctx.local_flags = nullptr;
        }
    }
    g_ctx.arena_bytes = 0;
    g_ctx.barrier_seq = 0;
}

bool sdma_is_initialized() {
    return g_ctx.initialized;
}

int64_t sdma_arena_bytes() {
    return static_cast<int64_t>(g_ctx.arena_bytes);
}

int64_t sdma_active_views() {
    return g_ctx.active_views.load(std::memory_order_acquire);
}

int64_t sdma_rank() {
    return static_cast<int64_t>(g_ctx.rank);
}

std::pair<torch::Tensor, std::shared_ptr<SdmaWork>> sdma_all_to_allv_launch(
    torch::Tensor input,
    std::optional<torch::Tensor> output_opt,
    const std::vector<int64_t>& input_splits,
    const std::vector<int64_t>& dst_row_offsets,
    int64_t total_recv_rows,
    int64_t slot_offset_bytes,
    int64_t slot_limit_bytes,
    bool async_op,
    bool pre_barrier,
    bool post_barrier
) {
    TORCH_CHECK(g_ctx.initialized, "sdma_all_to_all is not initialized");
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA/HIP tensor");
    TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
    TORCH_CHECK(input.get_device() == g_ctx.rank,
                "input device ", input.get_device(), " != SDMA rank ", g_ctx.rank);
    TORCH_CHECK(input.dim() >= 1, "input must have dim >= 1");
    TORCH_CHECK(input_splits.size() == kWorldSize && dst_row_offsets.size() == kWorldSize,
                "input_splits and dst_row_offsets must have length 8");
    TORCH_CHECK(total_recv_rows >= 0, "total_recv_rows must be >= 0");
    TORCH_CHECK(slot_offset_bytes >= 0 && (slot_offset_bytes & 255) == 0,
                "slot_offset_bytes must be non-negative 256B-aligned");
    TORCH_CHECK(slot_limit_bytes > 0 &&
                static_cast<size_t>(slot_offset_bytes) + static_cast<size_t>(slot_limit_bytes) <= g_ctx.arena_bytes,
                "slot [", slot_offset_bytes, ", +", slot_limit_bytes, ") exceeds arena_bytes=", g_ctx.arena_bytes);

    int64_t row_elems = 1;
    for (int64_t d = 1; d < input.dim(); ++d) {
        row_elems *= input.size(d);
    }
    const size_t row_bytes = static_cast<size_t>(row_elems) * static_cast<size_t>(input.element_size());

    int64_t src_row_off[kWorldSize];
    int64_t sum_in = 0;
    for (int p = 0; p < kWorldSize; ++p) {
        const int64_t cnt = input_splits[p];
        const int64_t doff = dst_row_offsets[p];
        TORCH_CHECK(cnt >= 0 && doff >= 0, "negative split/offset for peer ", p);
        src_row_off[p] = sum_in;
        sum_in += cnt;
        if (cnt > 0) {
            const size_t end_bytes = static_cast<size_t>(doff + cnt) * row_bytes;
            TORCH_CHECK(
                end_bytes <= static_cast<size_t>(slot_limit_bytes),
                "peer ", p, " write end ", end_bytes, " exceeds slot_limit_bytes=", slot_limit_bytes
            );
        }
    }
    TORCH_CHECK(sum_in == input.size(0),
                "sum(input_splits)=", sum_in, " != input.size(0)=", input.size(0));

    const size_t recv_bytes = static_cast<size_t>(total_recv_rows) * row_bytes;
    TORCH_CHECK(
        recv_bytes <= static_cast<size_t>(slot_limit_bytes),
        "recv_bytes=", recv_bytes, " exceeds slot_limit_bytes=", slot_limit_bytes
    );

    std::vector<int64_t> recv_shape(input.sizes().begin(), input.sizes().end());
    recv_shape[0] = total_recv_rows;

    TORCH_CHECK(post_barrier || !output_opt.has_value(),
                "sdma_all_to_allv_launch: post_barrier=False requires output_opt=None (zero-copy arena view)");
    if (output_opt.has_value()) {
        const torch::Tensor& out = *output_opt;
        TORCH_CHECK(out.is_cuda() && out.is_contiguous(), "output must be contiguous CUDA/HIP tensor");
        TORCH_CHECK(out.get_device() == g_ctx.rank, "output device mismatch");
        TORCH_CHECK(out.scalar_type() == input.scalar_type(), "output dtype mismatch");
        TORCH_CHECK(out.sizes() == c10::IntArrayRef(recv_shape), "output shape mismatch");
    }

    c10::OptionalDeviceGuard guard(input.device());
    c10::hip::HIPStream caller_hip_stream = c10::hip::getCurrentHIPStream(g_ctx.rank);
    hipStream_t caller_stream = caller_hip_stream.stream();
    c10::hip::HIPStream sdma_hip_stream = c10::hip::getStreamFromExternal(g_ctx.sdma_stream, g_ctx.rank);

    // Prevent PyTorch Caching Allocator from recycling input/output storage while SDMA is in flight.
    if (input.nbytes() > 0 && input.storage().data_ptr().get() != nullptr) {
        c10::hip::HIPCachingAllocator::recordStream(input.storage().data_ptr(), sdma_hip_stream);
    }
    if (output_opt.has_value() && output_opt->nbytes() > 0 && output_opt->storage().data_ptr().get() != nullptr) {
        c10::hip::HIPCachingAllocator::recordStream(output_opt->storage().data_ptr(), sdma_hip_stream);
    }

    const uint32_t ev_idx = g_ctx.event_cursor++ & (kEventPoolSize - 1);
    hipEvent_t ev_ready = g_ctx.ready_events[ev_idx];
    hipEvent_t ev_done = g_ctx.done_events[ev_idx];

    SDMA_HIP_CHECK(hipEventRecord(ev_ready, caller_stream));
    SDMA_HIP_CHECK(hipStreamWaitEvent(g_ctx.sdma_stream, ev_ready, 0));

    // Pre-copy GPU barrier ensures all 8 ranks finished reading this slot from any prior iteration.
    if (pre_barrier) {
        enqueue_gpu_barrier();
    }

    // 1-stream ring-shifted SDMA pushes (d=1..7 remote via hipMemcpyPeerAsync, then local D2D).
    const char* src_base = static_cast<const char*>(input.data_ptr());
    for (int p_idx = 0; p_idx < kWorldSize; ++p_idx) {
        const int peer = (g_ctx.rank + 1 + p_idx) % kWorldSize;
        const size_t nbytes = static_cast<size_t>(input_splits[peer]) * row_bytes;
        if (nbytes == 0) {
            continue;
        }
        const void* src_ptr = src_base + static_cast<size_t>(src_row_off[peer]) * row_bytes;
        void* dst_ptr = static_cast<char*>(g_ctx.peer_arena[peer])
                      + static_cast<size_t>(slot_offset_bytes)
                      + static_cast<size_t>(dst_row_offsets[peer]) * row_bytes;
        if (peer == g_ctx.rank) {
            SDMA_HIP_CHECK(hipMemcpyAsync(dst_ptr, src_ptr, nbytes, hipMemcpyDeviceToDevice, g_ctx.sdma_stream));
        } else {
            SDMA_HIP_CHECK(hipMemcpyPeerAsync(dst_ptr, peer, src_ptr, g_ctx.rank, nbytes, g_ctx.sdma_stream));
        }
    }

    // Post-copy GPU barrier ensures all 8 ranks finished pushing into every rank's receive arena.
    if (post_barrier) {
        enqueue_gpu_barrier();
    }

    torch::Tensor result;
    if (output_opt.has_value()) {
        result = *output_opt;
        if (recv_bytes > 0) {
            const void* arena_src = static_cast<const char*>(g_ctx.local_arena) + static_cast<size_t>(slot_offset_bytes);
            SDMA_HIP_CHECK(hipMemcpyAsync(result.data_ptr(), arena_src, recv_bytes, hipMemcpyDeviceToDevice, g_ctx.sdma_stream));
        }
    } else {
        auto options = torch::TensorOptions()
            .dtype(input.scalar_type())
            .device(torch::kCUDA, g_ctx.rank);
        if (recv_bytes == 0) {
            result = torch::empty(recv_shape, options);
        } else {
            void* view_ptr = static_cast<char*>(g_ctx.local_arena) + static_cast<size_t>(slot_offset_bytes);
            g_ctx.active_views.fetch_add(1, std::memory_order_acq_rel);
            result = torch::from_blob(
                view_ptr,
                recv_shape,
                [](void*) {
                    g_ctx.active_views.fetch_sub(1, std::memory_order_acq_rel);
                },
                options
            );
        }
    }

    SDMA_HIP_CHECK(hipEventRecord(ev_done, g_ctx.sdma_stream));

    if (!async_op) {
        SDMA_HIP_CHECK(hipStreamWaitEvent(caller_stream, ev_done, 0));
        return {result, nullptr};
    }

    auto work = std::make_shared<SdmaWork>(ev_idx, g_ctx.init_generation, std::move(input), result);
    return {result, std::move(work)};
}

} // namespace aiter

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    pybind11::class_<aiter::SdmaWork, std::shared_ptr<aiter::SdmaWork>>(m, "SdmaWork")
        .def("wait", &aiter::SdmaWork::wait,
             "Make current HIP stream wait for SDMA all_to_allv completion (zero CPU sync)")
        .def("is_waited", &aiter::SdmaWork::is_waited);

    m.def("alloc_local", &aiter::sdma_alloc_local,
          "Allocate local raw hipMalloc IPC arena and uncached barrier flags");
    m.def("open_peers", &aiter::sdma_open_peers,
          "Open peer HIP IPC handles for 8-GPU SDMA all_to_allv");
    m.def("sync_and_check_idle", &aiter::sdma_sync_and_check_idle,
          "Synchronize SDMA stream and assert zero active recv views");
    m.def("close_peers", &aiter::sdma_close_peers,
          "Close remote peer HIP IPC handles");
    m.def("free_local", &aiter::sdma_free_local,
          "Free local raw hipMalloc IPC arena and uncached flags");
    m.def("is_initialized", &aiter::sdma_is_initialized,
          "Return True if 8-GPU SDMA IPC pool is initialized");
    m.def("arena_bytes", &aiter::sdma_arena_bytes,
          "Return allocated raw hipMalloc arena byte size");
    m.def("active_views", &aiter::sdma_active_views,
          "Return count of live zero-copy recv tensor views");
    m.def("rank", &aiter::sdma_rank,
          "Return initialized SDMA rank");
    m.def("all_to_allv_launch", &aiter::sdma_all_to_allv_launch,
          "Launch 8-GPU native hardware SDMA variable-length all_to_allv",
          pybind11::arg("input"),
          pybind11::arg("output_opt"),
          pybind11::arg("input_splits"),
          pybind11::arg("dst_row_offsets"),
          pybind11::arg("total_recv_rows"),
          pybind11::arg("slot_offset_bytes"),
          pybind11::arg("slot_limit_bytes"),
          pybind11::arg("async_op"),
          pybind11::arg("pre_barrier") = true,
          pybind11::arg("post_barrier") = true);
}
#endif
