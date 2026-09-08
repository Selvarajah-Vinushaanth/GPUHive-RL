// exec_runtime.cu -- the hidden CUDA execution layer (Sec. 3.3, component 8).
//
// Everything here is mechanism.  This file contains no policy: it receives a
// device list, a share vector, a chunk count, an execution mode and a
// communication path, all already validated, and carries them out.
//
// The structure follows workflow steps 8-11 of Sec. 3.7 exactly:
//   8.  shares become concrete index ranges; per-device buffers allocated
//   9.  asynchronous H2D copies on per-device streams; one launch per chunk
//  10.  peer-to-peer or NCCL merge according to the declared merge semantics
//  11.  the merged result is copied back and returned
//
// Timing is with CUDA events on each device's own stream, not with host clocks.
// A host clock around an asynchronous launch measures the enqueue, not the work,
// and the difference is exactly the size of the effects this project is trying
// to measure.

#include "gpu_optimizer/exec_c_api.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#ifdef GPUHIVE_WITH_NCCL
#include <nccl.h>
#endif

#ifdef GPUHIVE_WITH_DLOPEN
#include <dlfcn.h>
#endif

namespace {

thread_local std::string g_last_error;

void set_error(const std::string& msg) { g_last_error = msg; }

#define CUDA_CHECK(expr)                                                        \
    do {                                                                        \
        cudaError_t err_ = (expr);                                              \
        if (err_ != cudaSuccess) {                                              \
            set_error(std::string(#expr) + ": " + cudaGetErrorString(err_));    \
            return (err_ == cudaErrorMemoryAllocation) ? GPUHIVE_ERR_OOM        \
                                                       : GPUHIVE_ERR_CUDA;      \
        }                                                                       \
    } while (0)

#define CUDA_CHECK_VOID(expr)                                                   \
    do {                                                                        \
        cudaError_t err_ = (expr);                                              \
        if (err_ != cudaSuccess) {                                              \
            set_error(std::string(#expr) + ": " + cudaGetErrorString(err_));    \
        }                                                                       \
    } while (0)

int dtype_size(int dtype) {
    switch (dtype) {
        case GPUHIVE_FP16: case GPUHIVE_BF16:  return 2;
        case GPUHIVE_FP32: case GPUHIVE_INT32: return 4;
        case GPUHIVE_FP64:                     return 8;
        case GPUHIVE_INT8:                     return 1;
        default:                               return 4;
    }
}

/// RAII device-memory guard.  Every allocation in this file goes through it so
/// that an early return on a CUDA error cannot leak device memory into the
/// caller's context -- which for a long-running training loop would eventually
/// look like an out-of-memory failure caused by the policy rather than by us.
struct DeviceBuffer {
    void* ptr = nullptr;
    size_t bytes = 0;
    int device = -1;

    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& o) noexcept
        : ptr(o.ptr), bytes(o.bytes), device(o.device) {
        o.ptr = nullptr;
    }
    ~DeviceBuffer() {
        if (ptr) {
            int prev = 0;
            cudaGetDevice(&prev);
            cudaSetDevice(device);
            cudaFree(ptr);
            cudaSetDevice(prev);
        }
    }
    cudaError_t alloc(int dev, size_t n) {
        device = dev;
        bytes = n;
        cudaError_t e = cudaSetDevice(dev);
        if (e != cudaSuccess) return e;
        return cudaMalloc(&ptr, n ? n : 1);
    }
};

/// Per-device execution context: stream plus the events that time it.
struct DeviceContext {
    int device = -1;
    cudaStream_t stream = nullptr;
    cudaEvent_t start = nullptr, stop = nullptr;
    cudaEvent_t h2d_start = nullptr, h2d_stop = nullptr;
    std::vector<DeviceBuffer> buffers;

    cudaError_t init(int dev) {
        device = dev;
        cudaError_t e;
        if ((e = cudaSetDevice(dev)) != cudaSuccess) return e;
        if ((e = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)) != cudaSuccess) return e;
        if ((e = cudaEventCreate(&start)) != cudaSuccess) return e;
        if ((e = cudaEventCreate(&stop)) != cudaSuccess) return e;
        if ((e = cudaEventCreate(&h2d_start)) != cudaSuccess) return e;
        return cudaEventCreate(&h2d_stop);
    }
    ~DeviceContext() {
        if (device < 0) return;
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(device);
        buffers.clear();
        if (stream) cudaStreamDestroy(stream);
        if (start) cudaEventDestroy(start);
        if (stop) cudaEventDestroy(stop);
        if (h2d_start) cudaEventDestroy(h2d_start);
        if (h2d_stop) cudaEventDestroy(h2d_stop);
        cudaSetDevice(prev);
    }
};

/// Turn a share vector into contiguous [begin, end) ranges over `extent`.
///
/// Must agree exactly with DecisionParams.partition() in Python: the two sides
/// slice the same arrays, and a one-element disagreement is a silent wrong
/// answer rather than a crash.  Both use floor-then-distribute-the-remainder-to-
/// the-largest-fractional-parts, and both guarantee every participant gets at
/// least one unit when extent >= n_devices.
std::vector<std::pair<int64_t, int64_t>> partition_shares(
    const double* shares, int n, int64_t extent) {
    std::vector<int64_t> counts(n);
    std::vector<double> frac(n);
    int64_t assigned = 0;
    for (int i = 0; i < n; ++i) {
        double exact = shares[i] * static_cast<double>(extent);
        counts[i] = static_cast<int64_t>(exact);
        if (extent >= n && counts[i] < 1) counts[i] = 1;
        frac[i] = exact - static_cast<double>(static_cast<int64_t>(exact));
        assigned += counts[i];
    }
    // Distribute the remainder to the largest fractional parts, then reclaim
    // from the smallest shares if rounding overshot.
    std::vector<int> order(n);
    for (int i = 0; i < n; ++i) order[i] = i;
    std::sort(order.begin(), order.end(),
              [&](int a, int b) { return frac[a] > frac[b]; });
    for (int k = 0; assigned < extent; ++k, ++assigned) counts[order[k % n]] += 1;
    std::sort(order.begin(), order.end(),
              [&](int a, int b) { return shares[a] < shares[b]; });
    for (int k = 0; assigned > extent && k < 64 * n + (int)extent; ++k) {
        int idx = order[k % n];
        int64_t floor_v = (extent >= n) ? 1 : 0;
        if (counts[idx] > floor_v) { counts[idx] -= 1; --assigned; }
    }
    std::vector<std::pair<int64_t, int64_t>> ranges;
    ranges.reserve(n);
    int64_t cursor = 0;
    for (int i = 0; i < n; ++i) {
        ranges.emplace_back(cursor, cursor + counts[i]);
        cursor += counts[i];
    }
    return ranges;
}

}  // namespace

// ===========================================================================
// Built-in kernels.  One per workload class, matching the reference
// implementations in workloads/gpuhive_workloads/ element for element.
// ===========================================================================

#define GPUHIVE_TILE 16

__global__ void k_matmul_f32(float* __restrict__ C, const float* __restrict__ A,
                             const float* __restrict__ B, int N,
                             int m_begin, int m_count, int k_begin, int k_count,
                             int lda, int ldb, int ldc, int iterations) {
    __shared__ float As[GPUHIVE_TILE][GPUHIVE_TILE];
    __shared__ float Bs[GPUHIVE_TILE][GPUHIVE_TILE];
    const int row = blockIdx.y * GPUHIVE_TILE + threadIdx.y;
    const int col = blockIdx.x * GPUHIVE_TILE + threadIdx.x;
    float acc = 0.0f;
    const int tiles = (k_count + GPUHIVE_TILE - 1) / GPUHIVE_TILE;
    for (int t = 0; t < tiles; ++t) {
        const int ka = t * GPUHIVE_TILE + threadIdx.x;
        const int kb = t * GPUHIVE_TILE + threadIdx.y;
        As[threadIdx.y][threadIdx.x] =
            (row < m_count && ka < k_count)
                ? A[(size_t)(m_begin + row) * lda + (k_begin + ka)] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] =
            (kb < k_count && col < N)
                ? B[(size_t)(k_begin + kb) * ldb + col] : 0.0f;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < GPUHIVE_TILE; ++i) acc += As[threadIdx.y][i] * Bs[i][threadIdx.x];
        __syncthreads();
    }
    if (row >= m_count || col >= N) return;   // bounds guard
    C[(size_t)row * ldc + col] = acc * (float)iterations;
}

__global__ void k_reduce_f32(double* __restrict__ block_sums,
                             const float* __restrict__ x,
                             long long begin, long long count, int iterations) {
    extern __shared__ double sdata[];
    const unsigned tid = threadIdx.x;
    double acc = 0.0;
    for (long long i = blockIdx.x * (long long)blockDim.x + tid;
         i < count; i += (long long)blockDim.x * gridDim.x) {
        acc += (double)x[begin + i];
    }
    sdata[tid] = acc;
    __syncthreads();
    for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) block_sums[blockIdx.x] = sdata[0] * (double)iterations;
}

__global__ void k_stencil_f32(float* __restrict__ dst, const float* __restrict__ src,
                              int rows, int cols, int halo,
                              int row_begin, int row_total) {
    const int r = blockIdx.y * blockDim.y + threadIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || c >= cols) return;       // bounds guard
    const int pr = r + halo;
    const size_t idx = (size_t)pr * cols + c;
    const int gr = row_begin + r;
    if (gr == 0 || gr == row_total - 1 || c == 0 || c == cols - 1) {
        dst[idx] = src[idx];
        return;
    }
    dst[idx] = 0.6f * src[idx]
             + 0.1f * (src[idx - cols] + src[idx + cols]
                     + src[idx - 1]    + src[idx + 1]);
}

__global__ void k_conv2d_f32(float* __restrict__ y, const float* __restrict__ x,
                             const float* __restrict__ w, int n_count, int C,
                             int H, int W, int K, int R, int S, int iterations) {
    const int OH = H - R + 1, OW = W - S + 1;
    const long long total = (long long)n_count * K * OH * OW;
    long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (idx >= total) return;                 // bounds guard
    const int ow =  idx % OW;
    const int oh = (idx / OW) % OH;
    const int k  = (idx / ((long long)OW * OH)) % K;
    const int n  =  idx / ((long long)OW * OH * K);
    float acc = 0.0f;
    for (int c = 0; c < C; ++c) {
        const float* xp = x + ((size_t)n * C + c) * H * W;
        const float* wp = w + ((size_t)k * C + c) * R * S;
        for (int r = 0; r < R; ++r)
            for (int s = 0; s < S; ++s)
                acc += xp[(size_t)(oh + r) * W + (ow + s)] * wp[(size_t)r * S + s];
    }
    y[idx] = acc * (float)iterations;
}

__global__ void k_mlp_layer_f32(float* __restrict__ out, const float* __restrict__ in,
                                const float* __restrict__ weight,
                                int rows, int hidden, int apply_relu) {
    __shared__ float As[GPUHIVE_TILE][GPUHIVE_TILE];
    __shared__ float Bs[GPUHIVE_TILE][GPUHIVE_TILE];
    const int row = blockIdx.y * GPUHIVE_TILE + threadIdx.y;
    const int col = blockIdx.x * GPUHIVE_TILE + threadIdx.x;
    float acc = 0.0f;
    const int tiles = (hidden + GPUHIVE_TILE - 1) / GPUHIVE_TILE;
    for (int t = 0; t < tiles; ++t) {
        const int ka = t * GPUHIVE_TILE + threadIdx.x;
        const int kb = t * GPUHIVE_TILE + threadIdx.y;
        As[threadIdx.y][threadIdx.x] =
            (row < rows && ka < hidden) ? in[(size_t)row * hidden + ka] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] =
            (kb < hidden && col < hidden) ? weight[(size_t)kb * hidden + col] : 0.0f;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < GPUHIVE_TILE; ++i) acc += As[threadIdx.y][i] * Bs[i][threadIdx.x];
        __syncthreads();
    }
    if (row >= rows || col >= hidden) return; // bounds guard
    out[(size_t)row * hidden + col] = apply_relu ? fmaxf(acc, 0.0f) : acc;
}

__global__ void k_noop(void) {}

__global__ void k_accumulate_f32(float* __restrict__ dst, const float* __restrict__ src,
                                 long long n) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= n) return;                       // bounds guard
    dst[i] += src[i];
}

// ===========================================================================
// C API
// ===========================================================================

extern "C" {

const char* gpuhive_last_error(void) { return g_last_error.c_str(); }

int gpuhive_abi_version(void) { return 1; }

int gpuhive_has_nccl(void) {
#ifdef GPUHIVE_WITH_NCCL
    return 1;
#else
    return 0;
#endif
}

const char* gpuhive_dim_names(int kernel_class) {
    switch (kernel_class) {
        case GPUHIVE_K_MATMUL:        return "M,N,K";
        case GPUHIVE_K_CONV2D:        return "N,C,H,W,K,R,S";
        case GPUHIVE_K_STENCIL:       return "H,W,steps";
        case GPUHIVE_K_REDUCE:        return "N";
        case GPUHIVE_K_BATCHED_INFER: return "B,layers,hidden";
        default:                      return "N";
    }
}

gpuhive_status gpuhive_init(void) {
    int count = 0;
    cudaError_t e = cudaGetDeviceCount(&count);
    if (e != cudaSuccess) {
        set_error(std::string("cudaGetDeviceCount: ") + cudaGetErrorString(e));
        return GPUHIVE_ERR_CUDA;
    }
    if (count == 0) {
        set_error("no CUDA devices visible");
        return GPUHIVE_ERR_UNSUPPORTED;
    }
    return GPUHIVE_OK;
}

void gpuhive_shutdown(void) { /* contexts are owned per-call; nothing global */ }

int gpuhive_device_count(void) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) return 0;
    return count;
}

gpuhive_status gpuhive_device_info(int device, char* name, int name_len,
                                   int* sm_count, int* clock_mhz,
                                   int64_t* total_mem, int64_t* free_mem,
                                   int* cc_major, int* cc_minor) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    if (name && name_len > 0) {
        std::strncpy(name, prop.name, name_len - 1);
        name[name_len - 1] = '\0';
    }
    if (sm_count)  *sm_count  = prop.multiProcessorCount;
    if (clock_mhz) *clock_mhz = prop.clockRate / 1000;
    if (cc_major)  *cc_major  = prop.major;
    if (cc_minor)  *cc_minor  = prop.minor;
    if (total_mem || free_mem) {
        int prev = 0;
        CUDA_CHECK(cudaGetDevice(&prev));
        CUDA_CHECK(cudaSetDevice(device));
        size_t f = 0, t = 0;
        CUDA_CHECK(cudaMemGetInfo(&f, &t));
        if (free_mem)  *free_mem  = (int64_t)f;
        if (total_mem) *total_mem = (int64_t)t;
        CUDA_CHECK(cudaSetDevice(prev));
    }
    return GPUHIVE_OK;
}

int gpuhive_can_access_peer(int src, int dst) {
    if (src == dst) return 1;
    int can = 0;
    if (cudaDeviceCanAccessPeer(&can, src, dst) != cudaSuccess) return 0;
    return can;
}

gpuhive_status gpuhive_enable_peer_access(const int* devices, int n_devices) {
    // Enabled only between the devices in the validated subset.  Enabling it
    // machine-wide would quietly widen the blast radius of any later mistake.
    for (int i = 0; i < n_devices; ++i) {
        CUDA_CHECK(cudaSetDevice(devices[i]));
        for (int j = 0; j < n_devices; ++j) {
            if (i == j) continue;
            int can = 0;
            if (cudaDeviceCanAccessPeer(&can, devices[i], devices[j]) != cudaSuccess) continue;
            if (!can) continue;
            cudaError_t e = cudaDeviceEnablePeerAccess(devices[j], 0);
            if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
                set_error(std::string("cudaDeviceEnablePeerAccess: ") + cudaGetErrorString(e));
                return GPUHIVE_ERR_CUDA;
            }
            cudaGetLastError();  // clear the sticky AlreadyEnabled
        }
    }
    return GPUHIVE_OK;
}

gpuhive_status gpuhive_measure_host_bandwidth(int device, int64_t nbytes,
                                              int repeats, int to_device,
                                              double* out_gbps) {
    CUDA_CHECK(cudaSetDevice(device));
    void* host = nullptr;
    // Pinned host memory: pageable transfers measure the driver's staging copy
    // rather than the link, and would understate every bandwidth in the study.
    CUDA_CHECK(cudaHostAlloc(&host, (size_t)nbytes, cudaHostAllocDefault));
    DeviceBuffer dev;
    cudaError_t ae = dev.alloc(device, (size_t)nbytes);
    if (ae != cudaSuccess) {
        cudaFreeHost(host);
        set_error(std::string("cudaMalloc: ") + cudaGetErrorString(ae));
        return GPUHIVE_ERR_OOM;
    }
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    std::vector<double> samples;
    samples.reserve(repeats);
    for (int i = 0; i < repeats + 1; ++i) {
        CUDA_CHECK_VOID(cudaEventRecord(start));
        if (to_device) cudaMemcpy(dev.ptr, host, (size_t)nbytes, cudaMemcpyHostToDevice);
        else           cudaMemcpy(host, dev.ptr, (size_t)nbytes, cudaMemcpyDeviceToHost);
        CUDA_CHECK_VOID(cudaEventRecord(stop));
        CUDA_CHECK_VOID(cudaEventSynchronize(stop));
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start, stop);
        if (i > 0 && ms > 0.0f) samples.push_back((double)nbytes / (ms * 1e-3) / 1e9);
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFreeHost(host);
    if (samples.empty()) { set_error("no usable bandwidth samples"); return GPUHIVE_ERR_CUDA; }
    std::sort(samples.begin(), samples.end());
    *out_gbps = samples[samples.size() / 2];   // median, not mean
    return GPUHIVE_OK;
}

gpuhive_status gpuhive_measure_peer_bandwidth(int src, int dst, int64_t nbytes,
                                              int repeats, double* out_gbps,
                                              double* out_latency_us) {
    DeviceBuffer a, b;
    if (a.alloc(src, (size_t)nbytes) != cudaSuccess ||
        b.alloc(dst, (size_t)nbytes) != cudaSuccess) {
        set_error("peer bandwidth probe could not allocate");
        return GPUHIVE_ERR_OOM;
    }
    int pair[2] = {src, dst};
    gpuhive_enable_peer_access(pair, 2);

    CUDA_CHECK(cudaSetDevice(src));
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    std::vector<double> bw, lat;
    for (int i = 0; i < repeats + 1; ++i) {
        // Bandwidth: a full-size transfer.
        CUDA_CHECK_VOID(cudaEventRecord(start));
        cudaMemcpyPeer(b.ptr, dst, a.ptr, src, (size_t)nbytes);
        CUDA_CHECK_VOID(cudaEventRecord(stop));
        CUDA_CHECK_VOID(cudaEventSynchronize(stop));
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start, stop);
        if (i > 0 && ms > 0.0f) bw.push_back((double)nbytes / (ms * 1e-3) / 1e9);

        // Latency: a 4-byte transfer, which is essentially all fixed cost.
        CUDA_CHECK_VOID(cudaEventRecord(start));
        cudaMemcpyPeer(b.ptr, dst, a.ptr, src, 4);
        CUDA_CHECK_VOID(cudaEventRecord(stop));
        CUDA_CHECK_VOID(cudaEventSynchronize(stop));
        cudaEventElapsedTime(&ms, start, stop);
        if (i > 0) lat.push_back((double)ms * 1000.0);
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    if (bw.empty()) { set_error("no usable peer samples"); return GPUHIVE_ERR_CUDA; }
    std::sort(bw.begin(), bw.end());
    std::sort(lat.begin(), lat.end());
    *out_gbps = bw[bw.size() / 2];
    if (out_latency_us) *out_latency_us = lat.empty() ? 0.0 : lat[lat.size() / 2];
    return GPUHIVE_OK;
}

gpuhive_status gpuhive_measure_overheads(int device, int repeats,
                                         double* out_launch_ms,
                                         double* out_sync_ms) {
    CUDA_CHECK(cudaSetDevice(device));
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    std::vector<double> launch, sync;
    k_noop<<<1, 32>>>();                       // warm the context
    cudaDeviceSynchronize();
    for (int i = 0; i < repeats + 1; ++i) {
        const int batch = 100;
        CUDA_CHECK_VOID(cudaEventRecord(start));
        for (int j = 0; j < batch; ++j) k_noop<<<1, 32>>>();
        CUDA_CHECK_VOID(cudaEventRecord(stop));
        CUDA_CHECK_VOID(cudaEventSynchronize(stop));
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start, stop);
        if (i > 0) launch.push_back((double)ms / batch);

        auto t0 = std::chrono::steady_clock::now();
        cudaDeviceSynchronize();
        auto t1 = std::chrono::steady_clock::now();
        if (i > 0) {
            sync.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    std::sort(launch.begin(), launch.end());
    std::sort(sync.begin(), sync.end());
    *out_launch_ms = launch.empty() ? 0.0 : launch[launch.size() / 2];
    if (out_sync_ms) *out_sync_ms = sync.empty() ? 0.0 : sync[sync.size() / 2];
    return GPUHIVE_OK;
}

}  // extern "C"

// ---------------------------------------------------------------------------
// Execution.
//
// One function per workload class.  They share the same shape:
//   1. resolve the share vector into ranges (identical to Python's partition)
//   2. per device: set device, allocate, async H2D on that device's stream
//   3. per device: launch, once per chunk
//   4. synchronise, then merge according to the declared semantics
//   5. copy the merged result back
//
// Each returns per-device event-timed milliseconds so the caller can compute
// load imbalance and idle time -- the quantities Figure 2 is about.
// ---------------------------------------------------------------------------

namespace {

/// How many host input buffers each kernel class expects, in the order the
/// Python binding supplies them.
int expected_inputs(int kernel_class) {
    switch (kernel_class) {
        case GPUHIVE_K_MATMUL:        return 2;   // A, B
        case GPUHIVE_K_CONV2D:        return 2;   // x, w
        case GPUHIVE_K_BATCHED_INFER: return 2;   // x, weights
        case GPUHIVE_K_STENCIL:       return 1;   // u
        case GPUHIVE_K_REDUCE:        return 1;   // x
        default:                      return 1;
    }
}

/// Minimum size of the caller's output buffer, or 0 when unknown.
int64_t required_output_bytes(const gpuhive_task* t) {
    switch (t->kernel_class) {
        case GPUHIVE_K_MATMUL:
            return t->dims[0] * t->dims[1] * (int64_t)sizeof(float);
        case GPUHIVE_K_CONV2D: {
            const int64_t oh = t->dims[2] - t->dims[5] + 1;
            const int64_t ow = t->dims[3] - t->dims[6] + 1;
            if (oh <= 0 || ow <= 0) return -1;
            return t->dims[0] * t->dims[4] * oh * ow * (int64_t)sizeof(float);
        }
        case GPUHIVE_K_STENCIL:
            return t->dims[0] * t->dims[1] * (int64_t)sizeof(float);
        case GPUHIVE_K_REDUCE:
            return (int64_t)sizeof(double);
        case GPUHIVE_K_BATCHED_INFER:
            return t->dims[0] * t->dims[2] * (int64_t)sizeof(float);
        default:
            return 0;
    }
}

struct Timing {
    double per_device_ms[8] = {0};
    int64_t per_device_bytes[8] = {0};
    double h2d_ms = 0, d2h_ms = 0, merge_ms = 0, comm_ms = 0, sync_ms = 0;
    int64_t bytes_h2d = 0, bytes_d2h = 0, bytes_p2p = 0;
};

double elapsed_ms(cudaEvent_t a, cudaEvent_t b) {
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, a, b);
    return (double)ms;
}

/// matmul, split along M (concat merge) or K (sum merge).
gpuhive_status run_matmul(const gpuhive_task* t, const gpuhive_config* cfg,
                          void* const* inputs, void* output,
                          Timing* tm) {
    const int64_t M = t->dims[0], N = t->dims[1], K = t->dims[2];
    const bool split_k = (t->split_axis == 1);
    const int n = cfg->n_devices;
    const auto ranges = partition_shares(cfg->shares, n, t->split_extent);
    const float* A = static_cast<const float*>(inputs[0]);
    const float* B = static_cast<const float*>(inputs[1]);
    float* C = static_cast<float*>(output);
    const int chunks = (cfg->execution_mode == GPUHIVE_MODE_HYBRID_CHUNKED)
                           ? cfg->chunk_size : 1;

    std::vector<DeviceContext> ctx(n);
    std::vector<DeviceBuffer> dA(n), dB(n), dC(n);

    for (int i = 0; i < n; ++i) {
        const int dev = cfg->devices[i];
        if (ctx[i].init(dev) != cudaSuccess) return GPUHIVE_ERR_CUDA;
        const int64_t lo = ranges[i].first, hi = ranges[i].second;
        const int64_t count = hi - lo;

        // A slab: rows [lo,hi) x all K for an M-split; all M x cols [lo,hi) for
        // a K-split.  B slab likewise.  This is where the replication cost of a
        // K-split becomes concrete: every device holds a full M x N output.
        const int64_t a_rows = split_k ? M : count;
        const int64_t a_cols = split_k ? count : K;
        const int64_t b_rows = split_k ? count : K;
        const int64_t out_rows = split_k ? M : count;

        if (dA[i].alloc(dev, (size_t)a_rows * a_cols * sizeof(float)) != cudaSuccess ||
            dB[i].alloc(dev, (size_t)b_rows * N * sizeof(float)) != cudaSuccess ||
            dC[i].alloc(dev, (size_t)out_rows * N * sizeof(float)) != cudaSuccess) {
            set_error("matmul: device allocation failed");
            return GPUHIVE_ERR_OOM;
        }
        tm->per_device_bytes[i] =
            (int64_t)((a_rows * a_cols + b_rows * N) * sizeof(float));
        tm->bytes_h2d += tm->per_device_bytes[i];

        CUDA_CHECK(cudaSetDevice(dev));
        CUDA_CHECK(cudaEventRecord(ctx[i].h2d_start, ctx[i].stream));
        if (split_k) {
            // Strided copy: this device's column band of A.
            CUDA_CHECK(cudaMemcpy2DAsync(
                dA[i].ptr, (size_t)a_cols * sizeof(float),
                A + lo, (size_t)K * sizeof(float),
                (size_t)a_cols * sizeof(float), (size_t)M,
                cudaMemcpyHostToDevice, ctx[i].stream));
            CUDA_CHECK(cudaMemcpyAsync(dB[i].ptr, B + lo * N,
                                       (size_t)count * N * sizeof(float),
                                       cudaMemcpyHostToDevice, ctx[i].stream));
        } else {
            CUDA_CHECK(cudaMemcpyAsync(dA[i].ptr, A + lo * K,
                                       (size_t)count * K * sizeof(float),
                                       cudaMemcpyHostToDevice, ctx[i].stream));
            CUDA_CHECK(cudaMemcpyAsync(dB[i].ptr, B, (size_t)K * N * sizeof(float),
                                       cudaMemcpyHostToDevice, ctx[i].stream));
        }
        CUDA_CHECK(cudaEventRecord(ctx[i].h2d_stop, ctx[i].stream));
        CUDA_CHECK(cudaEventRecord(ctx[i].start, ctx[i].stream));

        // Launches, one per chunk over this device's own share.
        const dim3 block(GPUHIVE_TILE, GPUHIVE_TILE);
        const int64_t rows_here = split_k ? M : count;
        const int64_t per_chunk = (rows_here + chunks - 1) / chunks;
        for (int c = 0; c < chunks; ++c) {
            const int64_t r0 = c * per_chunk;
            const int64_t r1 = std::min(rows_here, r0 + per_chunk);
            if (r1 <= r0) break;
            const dim3 grid((unsigned)((N + GPUHIVE_TILE - 1) / GPUHIVE_TILE),
                            (unsigned)((r1 - r0 + GPUHIVE_TILE - 1) / GPUHIVE_TILE));
            k_matmul_f32<<<grid, block, 0, ctx[i].stream>>>(
                (float*)dC[i].ptr + r0 * N, (const float*)dA[i].ptr,
                (const float*)dB[i].ptr, (int)N,
                (int)r0, (int)(r1 - r0), 0, (int)(split_k ? count : K),
                (int)a_cols, (int)N, (int)N, (int)t->iterations);
        }
        CUDA_CHECK(cudaEventRecord(ctx[i].stop, ctx[i].stream));
    }

    // Synchronise and read the per-device timings.
    for (int i = 0; i < n; ++i) {
        CUDA_CHECK(cudaSetDevice(cfg->devices[i]));
        CUDA_CHECK(cudaStreamSynchronize(ctx[i].stream));
        tm->per_device_ms[i] = elapsed_ms(ctx[i].h2d_start, ctx[i].stop);
        tm->h2d_ms = std::max(tm->h2d_ms, elapsed_ms(ctx[i].h2d_start, ctx[i].h2d_stop));
    }

    // Merge.
    auto merge_t0 = std::chrono::steady_clock::now();
    if (split_k) {
        // Sum-merge: accumulate every device's full-size partial.  Over a peer
        // path this is done on device 0; over the host path each partial is
        // brought back and summed on the CPU.  The two differ by an order of
        // magnitude and the comm_path decides which.
        const size_t out_elems = (size_t)M * N;
        if (cfg->comm_path == GPUHIVE_COMM_NVLINK_P2P ||
            cfg->comm_path == GPUHIVE_COMM_PCIE_P2P) {
            gpuhive_enable_peer_access(cfg->devices, n);
            CUDA_CHECK(cudaSetDevice(cfg->devices[0]));
            DeviceBuffer staging;
            if (staging.alloc(cfg->devices[0], out_elems * sizeof(float)) != cudaSuccess)
                return GPUHIVE_ERR_OOM;
            for (int i = 1; i < n; ++i) {
                CUDA_CHECK(cudaMemcpyPeer(staging.ptr, cfg->devices[0],
                                          dC[i].ptr, cfg->devices[i],
                                          out_elems * sizeof(float)));
                tm->bytes_p2p += (int64_t)(out_elems * sizeof(float));
                const int threads = 256;
                const long long blocks = ((long long)out_elems + threads - 1) / threads;
                k_accumulate_f32<<<(unsigned)blocks, threads>>>(
                    (float*)dC[0].ptr, (const float*)staging.ptr, (long long)out_elems);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(C, dC[0].ptr, out_elems * sizeof(float),
                                  cudaMemcpyDeviceToHost));
        } else {
            std::vector<float> acc(out_elems, 0.0f);
            std::vector<float> tmp(out_elems);
            for (int i = 0; i < n; ++i) {
                CUDA_CHECK(cudaSetDevice(cfg->devices[i]));
                CUDA_CHECK(cudaMemcpy(tmp.data(), dC[i].ptr, out_elems * sizeof(float),
                                      cudaMemcpyDeviceToHost));
                for (size_t e = 0; e < out_elems; ++e) acc[e] += tmp[e];
            }
            std::memcpy(C, acc.data(), out_elems * sizeof(float));
        }
        tm->bytes_d2h = (int64_t)(out_elems * sizeof(float)) * n;
    } else {
        // Concat merge: each device copies its own disjoint row band straight to
        // host memory, concurrently on its own stream.  No inter-device traffic.
        for (int i = 0; i < n; ++i) {
            const int64_t lo = ranges[i].first, count = ranges[i].second - lo;
            if (count <= 0) continue;
            CUDA_CHECK(cudaSetDevice(cfg->devices[i]));
            CUDA_CHECK(cudaMemcpyAsync(C + lo * N, dC[i].ptr,
                                       (size_t)count * N * sizeof(float),
                                       cudaMemcpyDeviceToHost, ctx[i].stream));
            tm->bytes_d2h += (int64_t)(count * N * sizeof(float));
        }
        for (int i = 0; i < n; ++i) {
            CUDA_CHECK(cudaSetDevice(cfg->devices[i]));
            CUDA_CHECK(cudaStreamSynchronize(ctx[i].stream));
        }
        // A concat merge *is* the device-to-host copy: the bands are disjoint,
        // so nothing is combined and there is no merge to charge for. Timing
        // this block as merge_ms left d2h_ms reporting 0.000 while merge_ms
        // carried the transfer -- and made a single-device run, which has no
        // merge at all, report tens of milliseconds of one.
        tm->d2h_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - merge_t0).count();
        return GPUHIVE_OK;
    }
    tm->merge_ms = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - merge_t0).count();
    return GPUHIVE_OK;
}

/// reduce, split along N (sum merge).  The merge volume is one double per
/// device, so unlike matmul this class almost always rewards more participants.
gpuhive_status run_reduce(const gpuhive_task* t, const gpuhive_config* cfg,
                          void* const* inputs, void* output, Timing* tm) {
    const int n = cfg->n_devices;
    const auto ranges = partition_shares(cfg->shares, n, t->split_extent);
    const float* x = static_cast<const float*>(inputs[0]);
    double* out = static_cast<double*>(output);

    std::vector<DeviceContext> ctx(n);
    std::vector<DeviceBuffer> dx(n), dblocks(n);
    std::vector<int> n_blocks(n, 0);

    for (int i = 0; i < n; ++i) {
        const int dev = cfg->devices[i];
        if (ctx[i].init(dev) != cudaSuccess) return GPUHIVE_ERR_CUDA;
        const int64_t lo = ranges[i].first, count = ranges[i].second - lo;
        if (count <= 0) continue;
        const int threads = std::max(64, std::min(1024, cfg->block_size));
        n_blocks[i] = (int)std::min<int64_t>(1024, (count + threads - 1) / threads);
        if (dx[i].alloc(dev, (size_t)count * sizeof(float)) != cudaSuccess ||
            dblocks[i].alloc(dev, (size_t)n_blocks[i] * sizeof(double)) != cudaSuccess) {
            set_error("reduce: device allocation failed");
            return GPUHIVE_ERR_OOM;
        }
        tm->per_device_bytes[i] = (int64_t)(count * sizeof(float));
        tm->bytes_h2d += tm->per_device_bytes[i];

        CUDA_CHECK(cudaSetDevice(dev));
        CUDA_CHECK(cudaEventRecord(ctx[i].h2d_start, ctx[i].stream));
        CUDA_CHECK(cudaMemcpyAsync(dx[i].ptr, x + lo, (size_t)count * sizeof(float),
                                   cudaMemcpyHostToDevice, ctx[i].stream));
        CUDA_CHECK(cudaEventRecord(ctx[i].h2d_stop, ctx[i].stream));
        CUDA_CHECK(cudaEventRecord(ctx[i].start, ctx[i].stream));
        k_reduce_f32<<<n_blocks[i], threads, threads * sizeof(double), ctx[i].stream>>>(
            (double*)dblocks[i].ptr, (const float*)dx[i].ptr, 0, count,
            (int)t->iterations);
        CUDA_CHECK(cudaEventRecord(ctx[i].stop, ctx[i].stream));
    }

    double total = 0.0;
    auto merge_t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i) {
        if (n_blocks[i] == 0) continue;
        CUDA_CHECK(cudaSetDevice(cfg->devices[i]));
        CUDA_CHECK(cudaStreamSynchronize(ctx[i].stream));
        tm->per_device_ms[i] = elapsed_ms(ctx[i].h2d_start, ctx[i].stop);
        tm->h2d_ms = std::max(tm->h2d_ms, elapsed_ms(ctx[i].h2d_start, ctx[i].h2d_stop));
        std::vector<double> blocks(n_blocks[i]);
        CUDA_CHECK(cudaMemcpy(blocks.data(), dblocks[i].ptr,
                              blocks.size() * sizeof(double), cudaMemcpyDeviceToHost));
        for (double v : blocks) total += v;
        tm->bytes_d2h += (int64_t)(blocks.size() * sizeof(double));
    }
    out[0] = total;
    tm->merge_ms = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - merge_t0).count();
    return GPUHIVE_OK;
}

/// batched inference, split along B (concat merge).  The weight stack is
/// replicated to every device, which is the cost that makes small batches not
/// worth splitting.
gpuhive_status run_batched_infer(const gpuhive_task* t, const gpuhive_config* cfg,
                                 void* const* inputs, void* output, Timing* tm) {
    const int64_t L = t->dims[1], Hd = t->dims[2];
    const int n = cfg->n_devices;
    const auto ranges = partition_shares(cfg->shares, n, t->split_extent);
    const float* X = static_cast<const float*>(inputs[0]);
    const float* Wt = static_cast<const float*>(inputs[1]);
    float* Y = static_cast<float*>(output);

    std::vector<DeviceContext> ctx(n);
    std::vector<DeviceBuffer> dW(n), dA(n), dB2(n);

    for (int i = 0; i < n; ++i) {
        const int dev = cfg->devices[i];
        if (ctx[i].init(dev) != cudaSuccess) return GPUHIVE_ERR_CUDA;
        const int64_t lo = ranges[i].first, rows = ranges[i].second - lo;
        if (rows <= 0) continue;
        if (dW[i].alloc(dev, (size_t)L * Hd * Hd * sizeof(float)) != cudaSuccess ||
            dA[i].alloc(dev, (size_t)rows * Hd * sizeof(float)) != cudaSuccess ||
            dB2[i].alloc(dev, (size_t)rows * Hd * sizeof(float)) != cudaSuccess) {
            set_error("batched_infer: device allocation failed");
            return GPUHIVE_ERR_OOM;
        }
        tm->per_device_bytes[i] = (int64_t)((L * Hd * Hd + rows * Hd) * sizeof(float));
        tm->bytes_h2d += tm->per_device_bytes[i];

        CUDA_CHECK(cudaSetDevice(dev));
        CUDA_CHECK(cudaEventRecord(ctx[i].h2d_start, ctx[i].stream));
        CUDA_CHECK(cudaMemcpyAsync(dW[i].ptr, Wt, (size_t)L * Hd * Hd * sizeof(float),
                                   cudaMemcpyHostToDevice, ctx[i].stream));
        CUDA_CHECK(cudaMemcpyAsync(dA[i].ptr, X + lo * Hd,
                                   (size_t)rows * Hd * sizeof(float),
                                   cudaMemcpyHostToDevice, ctx[i].stream));
        CUDA_CHECK(cudaEventRecord(ctx[i].h2d_stop, ctx[i].stream));
        CUDA_CHECK(cudaEventRecord(ctx[i].start, ctx[i].stream));

        const dim3 block(GPUHIVE_TILE, GPUHIVE_TILE);
        const dim3 grid((unsigned)((Hd + GPUHIVE_TILE - 1) / GPUHIVE_TILE),
                        (unsigned)((rows + GPUHIVE_TILE - 1) / GPUHIVE_TILE));
        float* cur = (float*)dA[i].ptr;
        float* nxt = (float*)dB2[i].ptr;
        for (int64_t it = 0; it < std::max<int64_t>(1, t->iterations); ++it) {
            for (int64_t l = 0; l < L; ++l) {
                k_mlp_layer_f32<<<grid, block, 0, ctx[i].stream>>>(
                    nxt, cur, (const float*)dW[i].ptr + l * Hd * Hd,
                    (int)rows, (int)Hd, 1);
                std::swap(cur, nxt);
            }
        }
        CUDA_CHECK(cudaEventRecord(ctx[i].stop, ctx[i].stream));
        // `cur` holds the final activations after the swaps.
        CUDA_CHECK(cudaMemcpyAsync(Y + lo * Hd, cur, (size_t)rows * Hd * sizeof(float),
                                   cudaMemcpyDeviceToHost, ctx[i].stream));
        tm->bytes_d2h += (int64_t)(rows * Hd * sizeof(float));
    }
    for (int i = 0; i < n; ++i) {
        CUDA_CHECK(cudaSetDevice(cfg->devices[i]));
        CUDA_CHECK(cudaStreamSynchronize(ctx[i].stream));
        tm->per_device_ms[i] = elapsed_ms(ctx[i].h2d_start, ctx[i].stop);
        tm->h2d_ms = std::max(tm->h2d_ms, elapsed_ms(ctx[i].h2d_start, ctx[i].h2d_stop));
    }
    return GPUHIVE_OK;
}

/// conv2d, split along N (concat merge); the filter bank is replicated.
gpuhive_status run_conv2d(const gpuhive_task* t, const gpuhive_config* cfg,
                          void* const* inputs, void* output, Timing* tm) {
    const int64_t C = t->dims[1], H = t->dims[2], W = t->dims[3];
    const int64_t K = t->dims[4], R = t->dims[5], S = t->dims[6];
    const int64_t OH = H - R + 1, OW = W - S + 1;
    const int n = cfg->n_devices;
    const auto ranges = partition_shares(cfg->shares, n, t->split_extent);
    const float* X = static_cast<const float*>(inputs[0]);
    const float* Wt = static_cast<const float*>(inputs[1]);
    float* Y = static_cast<float*>(output);

    std::vector<DeviceContext> ctx(n);
    std::vector<DeviceBuffer> dX(n), dW(n), dY(n);

    for (int i = 0; i < n; ++i) {
        const int dev = cfg->devices[i];
        if (ctx[i].init(dev) != cudaSuccess) return GPUHIVE_ERR_CUDA;
        const int64_t lo = ranges[i].first, count = ranges[i].second - lo;
        if (count <= 0) continue;
        const size_t in_bytes = (size_t)count * C * H * W * sizeof(float);
        const size_t w_bytes = (size_t)K * C * R * S * sizeof(float);
        const size_t out_bytes = (size_t)count * K * OH * OW * sizeof(float);
        if (dX[i].alloc(dev, in_bytes) != cudaSuccess ||
            dW[i].alloc(dev, w_bytes) != cudaSuccess ||
            dY[i].alloc(dev, out_bytes) != cudaSuccess) {
            set_error("conv2d: device allocation failed");
            return GPUHIVE_ERR_OOM;
        }
        tm->per_device_bytes[i] = (int64_t)(in_bytes + w_bytes);
        tm->bytes_h2d += tm->per_device_bytes[i];

        CUDA_CHECK(cudaSetDevice(dev));
        CUDA_CHECK(cudaEventRecord(ctx[i].h2d_start, ctx[i].stream));
        CUDA_CHECK(cudaMemcpyAsync(dX[i].ptr, X + lo * C * H * W, in_bytes,
                                   cudaMemcpyHostToDevice, ctx[i].stream));
        CUDA_CHECK(cudaMemcpyAsync(dW[i].ptr, Wt, w_bytes,
                                   cudaMemcpyHostToDevice, ctx[i].stream));
        CUDA_CHECK(cudaEventRecord(ctx[i].h2d_stop, ctx[i].stream));
        CUDA_CHECK(cudaEventRecord(ctx[i].start, ctx[i].stream));

        const int threads = std::max(64, std::min(1024, cfg->block_size));
        const long long total = (long long)count * K * OH * OW;
        const long long blocks = (total + threads - 1) / threads;
        k_conv2d_f32<<<(unsigned)blocks, threads, 0, ctx[i].stream>>>(
            (float*)dY[i].ptr, (const float*)dX[i].ptr, (const float*)dW[i].ptr,
            (int)count, (int)C, (int)H, (int)W, (int)K, (int)R, (int)S,
            (int)t->iterations);
        CUDA_CHECK(cudaEventRecord(ctx[i].stop, ctx[i].stream));
        CUDA_CHECK(cudaMemcpyAsync(Y + lo * K * OH * OW, dY[i].ptr, out_bytes,
                                   cudaMemcpyDeviceToHost, ctx[i].stream));
        tm->bytes_d2h += (int64_t)out_bytes;
    }
    for (int i = 0; i < n; ++i) {
        CUDA_CHECK(cudaSetDevice(cfg->devices[i]));
        CUDA_CHECK(cudaStreamSynchronize(ctx[i].stream));
        tm->per_device_ms[i] = elapsed_ms(ctx[i].h2d_start, ctx[i].stop);
        tm->h2d_ms = std::max(tm->h2d_ms, elapsed_ms(ctx[i].h2d_start, ctx[i].h2d_stop));
    }
    return GPUHIVE_OK;
}

/// stencil, split along H with a halo exchanged every step.  The only class
/// where communication scales with the iteration count rather than with the
/// output size, so a boundary across a slow link is paid for `steps` times.
gpuhive_status run_stencil(const gpuhive_task* t, const gpuhive_config* cfg,
                           void* const* inputs, void* output, Timing* tm) {
    const int64_t H = t->dims[0], W = t->dims[1];
    const int64_t steps = std::max<int64_t>(1, t->dims[2]) * std::max<int64_t>(1, t->iterations);
    const int64_t halo = std::max<int64_t>(1, t->halo);
    const int n = cfg->n_devices;
    const auto ranges = partition_shares(cfg->shares, n, t->split_extent);
    const float* U = static_cast<const float*>(inputs[0]);
    float* Out = static_cast<float*>(output);

    std::vector<DeviceContext> ctx(n);
    std::vector<DeviceBuffer> dCur(n), dNxt(n);
    std::vector<int64_t> rows(n), padded(n);

    for (int i = 0; i < n; ++i) {
        const int dev = cfg->devices[i];
        if (ctx[i].init(dev) != cudaSuccess) return GPUHIVE_ERR_CUDA;
        rows[i] = ranges[i].second - ranges[i].first;
        padded[i] = rows[i] + 2 * halo;
        if (rows[i] <= 0) continue;
        const size_t bytes = (size_t)padded[i] * W * sizeof(float);
        if (dCur[i].alloc(dev, bytes) != cudaSuccess ||
            dNxt[i].alloc(dev, bytes) != cudaSuccess) {
            set_error("stencil: device allocation failed");
            return GPUHIVE_ERR_OOM;
        }
        tm->per_device_bytes[i] = (int64_t)bytes;
        tm->bytes_h2d += (int64_t)bytes;

        CUDA_CHECK(cudaSetDevice(dev));
        CUDA_CHECK(cudaEventRecord(ctx[i].h2d_start, ctx[i].stream));
        CUDA_CHECK(cudaMemsetAsync(dCur[i].ptr, 0, bytes, ctx[i].stream));
        // Copy the band plus whatever halo rows exist inside the domain.
        const int64_t src_lo = std::max<int64_t>(0, ranges[i].first - halo);
        const int64_t src_hi = std::min<int64_t>(H, ranges[i].second + halo);
        const int64_t dst_off = halo - (ranges[i].first - src_lo);
        CUDA_CHECK(cudaMemcpyAsync((float*)dCur[i].ptr + dst_off * W, U + src_lo * W,
                                   (size_t)(src_hi - src_lo) * W * sizeof(float),
                                   cudaMemcpyHostToDevice, ctx[i].stream));
        CUDA_CHECK(cudaEventRecord(ctx[i].h2d_stop, ctx[i].stream));
        CUDA_CHECK(cudaEventRecord(ctx[i].start, ctx[i].stream));
    }

    const bool peer = (cfg->comm_path == GPUHIVE_COMM_NVLINK_P2P ||
                       cfg->comm_path == GPUHIVE_COMM_PCIE_P2P);
    if (peer && n > 1) gpuhive_enable_peer_access(cfg->devices, n);
    std::vector<float> host_halo((size_t)halo * W);

    auto comm_t0 = std::chrono::steady_clock::now();
    for (int64_t s = 0; s < steps; ++s) {
        for (int i = 0; i < n; ++i) {
            if (rows[i] <= 0) continue;
            CUDA_CHECK(cudaSetDevice(cfg->devices[i]));
            const dim3 block(32, std::max(1, std::min(32, cfg->block_size / 32)));
            const dim3 grid((unsigned)((W + block.x - 1) / block.x),
                            (unsigned)((rows[i] + block.y - 1) / block.y));
            k_stencil_f32<<<grid, block, 0, ctx[i].stream>>>(
                (float*)dNxt[i].ptr, (const float*)dCur[i].ptr,
                (int)rows[i], (int)W, (int)halo,
                (int)ranges[i].first, (int)H);
            std::swap(dCur[i].ptr, dNxt[i].ptr);
        }
        if (n < 2) continue;
        for (int i = 0; i < n; ++i) {
            CUDA_CHECK(cudaSetDevice(cfg->devices[i]));
            CUDA_CHECK(cudaStreamSynchronize(ctx[i].stream));
        }
        // Halo exchange: device i's last `halo` real rows become device i+1's
        // leading halo, and vice versa.
        const size_t hb = (size_t)halo * W * sizeof(float);
        for (int i = 0; i + 1 < n; ++i) {
            if (rows[i] <= 0 || rows[i + 1] <= 0) continue;
            float* a_last = (float*)dCur[i].ptr + rows[i] * W;
            float* b_first = (float*)dCur[i + 1].ptr + halo * W;
            float* a_ghost = (float*)dCur[i].ptr + (halo + rows[i]) * W;
            float* b_ghost = (float*)dCur[i + 1].ptr;
            if (peer) {
                CUDA_CHECK(cudaMemcpyPeer(a_ghost, cfg->devices[i], b_first,
                                          cfg->devices[i + 1], hb));
                CUDA_CHECK(cudaMemcpyPeer(b_ghost, cfg->devices[i + 1], a_last,
                                          cfg->devices[i], hb));
            } else {
                CUDA_CHECK(cudaSetDevice(cfg->devices[i + 1]));
                CUDA_CHECK(cudaMemcpy(host_halo.data(), b_first, hb, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaSetDevice(cfg->devices[i]));
                CUDA_CHECK(cudaMemcpy(a_ghost, host_halo.data(), hb, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(host_halo.data(), a_last, hb, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaSetDevice(cfg->devices[i + 1]));
                CUDA_CHECK(cudaMemcpy(b_ghost, host_halo.data(), hb, cudaMemcpyHostToDevice));
            }
            tm->bytes_p2p += 2 * (int64_t)hb;
        }
    }
    tm->comm_ms = std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - comm_t0).count();

    for (int i = 0; i < n; ++i) {
        if (rows[i] <= 0) continue;
        CUDA_CHECK(cudaSetDevice(cfg->devices[i]));
        CUDA_CHECK(cudaEventRecord(ctx[i].stop, ctx[i].stream));
        CUDA_CHECK(cudaMemcpyAsync(Out + ranges[i].first * W,
                                   (const float*)dCur[i].ptr + halo * W,
                                   (size_t)rows[i] * W * sizeof(float),
                                   cudaMemcpyDeviceToHost, ctx[i].stream));
        tm->bytes_d2h += (int64_t)(rows[i] * W * sizeof(float));
    }
    for (int i = 0; i < n; ++i) {
        if (rows[i] <= 0) continue;
        CUDA_CHECK(cudaSetDevice(cfg->devices[i]));
        CUDA_CHECK(cudaStreamSynchronize(ctx[i].stream));
        tm->per_device_ms[i] = elapsed_ms(ctx[i].h2d_start, ctx[i].stop);
        tm->h2d_ms = std::max(tm->h2d_ms, elapsed_ms(ctx[i].h2d_start, ctx[i].h2d_stop));
    }
    return GPUHIVE_OK;
}

}  // namespace

extern "C" {

gpuhive_status gpuhive_execute(const gpuhive_task* task,
                               const gpuhive_config* config,
                               void* const* inputs, int n_inputs,
                               void* output, int64_t output_bytes,
                               gpuhive_metrics* out_metrics) {
    if (!task || !config || !inputs || !output || !out_metrics) {
        set_error("null argument to gpuhive_execute");
        return GPUHIVE_ERR_INVALID;
    }
    if (config->n_devices < 1 || config->n_devices > 8) {
        set_error("n_devices outside [1, 8]");
        return GPUHIVE_ERR_INVALID;
    }
    // The library does not re-derive the decision, but it does refuse a
    // structurally impossible one: a caller that hands it a malformed config has
    // bypassed Gate 1 and should be told so rather than segfaulting.
    double share_sum = 0.0;
    for (int i = 0; i < config->n_devices; ++i) {
        if (config->shares[i] < 0.0) { set_error("negative share"); return GPUHIVE_ERR_INVALID; }
        share_sum += config->shares[i];
    }
    if (share_sum < 0.99 || share_sum > 1.01) {
        set_error("shares do not sum to 1");
        return GPUHIVE_ERR_INVALID;
    }

    // The caller's buffer sizes arrive as arguments and must be checked, not
    // assumed.  Writing past `output` is the failure this whole layer is meant
    // to make impossible, and "the caller passed the right size" is not a check.
    if (n_inputs < expected_inputs(task->kernel_class)) {
        set_error("too few input buffers for this kernel class");
        return GPUHIVE_ERR_INVALID;
    }
    const int64_t need = required_output_bytes(task);
    if (need > 0 && output_bytes < need) {
        set_error("output buffer is " + std::to_string(output_bytes) +
                  " bytes, needs " + std::to_string(need));
        return GPUHIVE_ERR_INVALID;
    }

    std::memset(out_metrics, 0, sizeof(*out_metrics));
    Timing tm;
    auto t0 = std::chrono::steady_clock::now();

    gpuhive_status st = GPUHIVE_ERR_UNSUPPORTED;
    switch (task->kernel_class) {
        case GPUHIVE_K_MATMUL:        st = run_matmul(task, config, inputs, output, &tm); break;
        case GPUHIVE_K_REDUCE:        st = run_reduce(task, config, inputs, output, &tm); break;
        case GPUHIVE_K_CONV2D:        st = run_conv2d(task, config, inputs, output, &tm); break;
        case GPUHIVE_K_STENCIL:       st = run_stencil(task, config, inputs, output, &tm); break;
        case GPUHIVE_K_BATCHED_INFER: st = run_batched_infer(task, config, inputs, output, &tm); break;
        default: set_error("unsupported kernel class"); break;
    }

    out_metrics->total_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t0).count();
    out_metrics->h2d_ms = tm.h2d_ms;
    out_metrics->d2h_ms = tm.d2h_ms;
    out_metrics->comm_ms = tm.comm_ms;
    out_metrics->merge_ms = tm.merge_ms;
    out_metrics->sync_ms = tm.sync_ms;
    out_metrics->bytes_h2d = tm.bytes_h2d;
    out_metrics->bytes_d2h = tm.bytes_d2h;
    out_metrics->bytes_p2p = tm.bytes_p2p;
    double compute = 0.0;
    for (int i = 0; i < config->n_devices; ++i) {
        out_metrics->per_device_ms[i] = tm.per_device_ms[i];
        out_metrics->per_device_bytes[i] = tm.per_device_bytes[i];
        compute += tm.per_device_ms[i];
    }
    out_metrics->compute_ms = compute;
    out_metrics->failed = (st != GPUHIVE_OK);
    out_metrics->oom = (st == GPUHIVE_ERR_OOM);
    return st;
}

gpuhive_status gpuhive_execute_generated(const char* library_path,
                                         const char* entry_symbol,
                                         const gpuhive_task* task,
                                         const gpuhive_config* config,
                                         void* const* inputs, int n_inputs,
                                         void* output, int64_t output_bytes,
                                         gpuhive_metrics* out_metrics) {
#ifdef GPUHIVE_WITH_DLOPEN
    // The artefact has already passed Gate 2a and had its SHA-256 verified by
    // Gate 2b before this call.  Re-checking here would mean two implementations
    // of the same check in two languages, which can disagree; the single
    // authority is the Python gate.
    void* handle = dlopen(library_path, RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        const char* why = dlerror();   // consumed by this call; read it once
        set_error(std::string("dlopen: ") + (why ? why : "unknown"));
        return GPUHIVE_ERR_COMPILE;
    }
    using entry_fn = int (*)(const gpuhive_task*, const gpuhive_config*,
                             void* const*, int, void*, int64_t, gpuhive_metrics*);
    auto fn = reinterpret_cast<entry_fn>(dlsym(handle, entry_symbol));
    if (!fn) {
        set_error(std::string("dlsym: symbol ") + entry_symbol + " not found");
        dlclose(handle);
        return GPUHIVE_ERR_COMPILE;
    }
    std::memset(out_metrics, 0, sizeof(*out_metrics));
    auto t0 = std::chrono::steady_clock::now();
    int rc = fn(task, config, inputs, n_inputs, output, output_bytes, out_metrics);
    if (out_metrics->total_ms <= 0.0) {
        out_metrics->total_ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - t0).count();
    }
    // Deliberately not dlclose()d on success: the artefact is cached and will be
    // reused, and repeatedly unloading a CUDA module tears down its context.
    if (rc != 0) {
        set_error("generated entry point returned non-zero");
        out_metrics->failed = 1;
        return GPUHIVE_ERR_CUDA;
    }
    return GPUHIVE_OK;
#else
    (void)library_path; (void)entry_symbol; (void)task; (void)config;
    (void)inputs; (void)n_inputs; (void)output; (void)output_bytes; (void)out_metrics;
    set_error("built without dynamic artefact loading (define GPUHIVE_WITH_DLOPEN)");
    return GPUHIVE_ERR_UNSUPPORTED;
#endif
}

}  // extern "C"
