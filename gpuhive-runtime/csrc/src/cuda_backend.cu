#include "cuda_backend.h"

#ifdef USE_CUDA
#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cmath>

namespace gpuhive {

namespace {

inline double elapsed_ms_between(cudaEvent_t a, cudaEvent_t b) {
    float ms = 0.0f;
    if (cudaEventElapsedTime(&ms, a, b) != cudaSuccess || !std::isfinite(ms) || ms < 0.0f) {
        return 0.0;
    }
    return static_cast<double>(ms);
}

inline int clamp_chunks(const TaskConfig* config, int64_t slice_rows) {
    if (!config || slice_rows <= 1) return 1;
    int req = config->chunk_size;
    if (req <= 1) return 1;
    // Cap concurrent chunk partitions to a sane upper bound while still dividing work
    int64_t k = std::min<int64_t>(static_cast<int64_t>(req), slice_rows);
    if (k > 32) k = 32;
    return static_cast<int>(k);
}

} // namespace

// Tiled MatMul CUDA kernel (operates on slice-local row_start..row_start+num_rows)
__global__ void matmul_tiled_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int64_t row_start,
    int64_t num_rows,
    int64_t M,
    int64_t N,
    int64_t K
) {
    __shared__ float s_a[16][16];
    __shared__ float s_b[16][16];

    int bx = blockIdx.x, by = blockIdx.y;
    int tx = threadIdx.x, ty = threadIdx.y;

    int row = by * 16 + ty;
    int col = bx * 16 + tx;
    int64_t global_row = row_start + row;

    float acc = 0.0f;
    int64_t num_tiles = (K + 15) / 16;

    for (int64_t t = 0; t < num_tiles; ++t) {
        int64_t tiled_k_a = t * 16 + tx;
        if (tiled_k_a < K && row < num_rows && global_row < M) {
            s_a[ty][tx] = A[global_row * K + tiled_k_a];
        } else {
            s_a[ty][tx] = 0.0f;
        }

        int64_t tiled_k_b = t * 16 + ty;
        if (tiled_k_b < K && col < N) {
            s_b[ty][tx] = B[tiled_k_b * N + col];
        } else {
            s_b[ty][tx] = 0.0f;
        }

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            acc += s_a[ty][k] * s_b[k][tx];
        }

        __syncthreads();
    }

    if (row < num_rows && global_row < M && col < N) {
        C[global_row * N + col] = acc;
    }
}

// 2D Convolution CUDA kernel
__global__ void conv2d_kernel(
    const float* __restrict__ input,
    const float* __restrict__ filter,
    float* __restrict__ output,
    int64_t num_batches,
    int64_t in_h,
    int64_t in_w,
    int64_t in_c,
    int64_t out_c,
    int64_t k_h,
    int64_t k_w
) {
    int64_t out_h = in_h - k_h + 1;
    int64_t out_w = in_w - k_w + 1;
    int64_t total_elements = num_batches * out_h * out_w * out_c;
    int64_t idx = (int64_t)blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= total_elements) return;

    int64_t oc = idx % out_c;
    int64_t rem = idx / out_c;
    int64_t ow = rem % out_w;
    rem = rem / out_w;
    int64_t oh = rem % out_h;
    int64_t b = rem / out_h;

    float sum = 0.0f;
    for (int64_t ic = 0; ic < in_c; ++ic) {
        for (int64_t kh = 0; kh < k_h; ++kh) {
            for (int64_t kw = 0; kw < k_w; ++kw) {
                int64_t in_idx = ((b * in_h + (oh + kh)) * in_w + (ow + kw)) * in_c + ic;
                int64_t f_idx = ((kh * k_w + kw) * in_c + ic) * out_c + oc;
                sum += input[in_idx] * filter[f_idx];
            }
        }
    }

    int64_t out_idx = ((b * out_h + oh) * out_w + ow) * out_c + oc;
    output[out_idx] = sum;
}

// 2D Stencil CUDA kernel operating on slice-local buffer with optional 1-row top/bottom halos
__global__ void stencil_local_kernel(
    const float* __restrict__ in,
    float* __restrict__ out,
    int64_t local_start_y,
    int64_t num_rows,
    int64_t global_row_offset,
    int64_t dim_x,
    int64_t dim_y
) {
    int64_t x = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t y_local = (int64_t)blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dim_x || y_local >= num_rows) return;

    int64_t ly = local_start_y + y_local;
    int64_t gy = global_row_offset + y_local;

    float center = in[ly * dim_x + x];
    float top    = (gy > 0) ? in[(ly - 1) * dim_x + x] : center;
    float bottom = (gy < dim_y - 1) ? in[(ly + 1) * dim_x + x] : center;
    float left   = (x > 0) ? in[ly * dim_x + (x - 1)] : center;
    float right  = (x < dim_x - 1) ? in[ly * dim_x + (x + 1)] : center;

    out[ly * dim_x + x] = 0.25f * (top + bottom + left + right) - 0.1f * center;
}

// Parallel Reduction helper and kernel
__inline__ __device__ float reduce_op_func(float a, float b, int op) {
    if (op == 0) return a + b;
    return (a > b) ? a : b;
}

__global__ void reduce_kernel(
    const float* __restrict__ in,
    float* __restrict__ block_out,
    int64_t n,
    int op
) {
    extern __shared__ float s_data[];
    unsigned int tid = threadIdx.x;
    int64_t i = (int64_t)blockIdx.x * (blockDim.x * 2) + threadIdx.x;

    float my_val = (op == 0) ? 0.0f : -1e30f;
    if (i < n) {
        my_val = in[i];
    }
    if (i + blockDim.x < n) {
        my_val = reduce_op_func(my_val, in[i + blockDim.x], op);
    }
    s_data[tid] = my_val;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_data[tid] = reduce_op_func(s_data[tid], s_data[tid + s], op);
        }
        __syncthreads();
    }

    if (tid == 0) {
        block_out[blockIdx.x] = s_data[0];
    }
}

// Batched Inference CUDA kernel (Linear + ReLU)
__global__ void batched_infer_kernel(
    const float* __restrict__ in,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ out,
    int64_t batch_start,
    int64_t num_batches,
    int64_t in_dim,
    int64_t out_dim
) {
    int64_t o = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t b_local = (int64_t)blockIdx.y * blockDim.y + threadIdx.y;
    if (o >= out_dim || b_local >= num_batches) return;

    int64_t batch_idx = batch_start + b_local;
    float sum = b ? b[o] : 0.0f;
    for (int64_t i = 0; i < in_dim; ++i) {
        sum += in[batch_idx * in_dim + i] * w[i * out_dim + o];
    }
    out[batch_idx * out_dim + o] = (sum > 0.0f) ? sum : 0.0f;
}

CudaBackend::CudaBackend() : device_count_(0) {
    for (int i = 0; i < GPUHIVE_MAX_DEVICES; ++i) {
        for (int j = 0; j < GPUHIVE_MAX_DEVICES; ++j) {
            p2p_matrix_[i][j] = false;
        }
    }
}

CudaBackend::~CudaBackend() {
    cleanup();
}

CudaBackend& CudaBackend::instance() {
    static CudaBackend inst;
    return inst;
}

int CudaBackend::init_devices(int* detected_count) {
    cudaError_t err = cudaGetDeviceCount(&device_count_);
    if (err != cudaSuccess) {
        device_count_ = 0;
        if (detected_count) *detected_count = 0;
        return -1;
    }

    if (detected_count) *detected_count = device_count_;

    // Enable P2P access where supported
    for (int i = 0; i < device_count_ && i < GPUHIVE_MAX_DEVICES; ++i) {
        if (cudaSetDevice(i) != cudaSuccess) continue;
        for (int j = 0; j < device_count_ && j < GPUHIVE_MAX_DEVICES; ++j) {
            if (i != j) {
                int can_access = 0;
                if (cudaDeviceCanAccessPeer(&can_access, i, j) == cudaSuccess && can_access) {
                    cudaError_t perr = cudaDeviceEnablePeerAccess(j, 0);
                    if (perr == cudaSuccess || perr == cudaErrorPeerAccessAlreadyEnabled) {
                        p2p_matrix_[i][j] = true;
                        cudaGetLastError(); // clear cudaErrorPeerAccessAlreadyEnabled
                    }
                }
            }
        }
    }
    if (device_count_ > 0) {
        cudaSetDevice(0);
    }
    return 0;
}

void CudaBackend::cleanup() {
    // Synchronize all devices cleanly without cudaDeviceReset(), which would
    // destroy contexts shared with co-resident CUDA libraries (e.g. PyTorch).
    for (int i = 0; i < device_count_; ++i) {
        if (cudaSetDevice(i) == cudaSuccess) {
            cudaDeviceSynchronize();
        }
    }
}

int CudaBackend::execute_matmul(
    const float* A,
    const float* B,
    float* C,
    int64_t M,
    int64_t N,
    int64_t K,
    const TaskConfig* config,
    TelemetryMetrics* metrics
) {
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0) {
        if (metrics) metrics->status_code = -1;
        return -1;
    }
    if (device_count_ <= 0) {
        int cnt = 0;
        if (init_devices(&cnt) != 0 || cnt <= 0) {
            if (metrics) metrics->status_code = -1;
            return -1;
        }
    }

    auto wall_start = std::chrono::high_resolution_clock::now();
    int total_slices = (config && config->num_devices > 0) ? std::min(config->num_devices, GPUHIVE_MAX_DEVICES) : 1;

    struct ChunkTimer {
        cudaEvent_t ev_start = nullptr;
        cudaEvent_t ev_h2d = nullptr;
        cudaEvent_t ev_kern = nullptr;
        cudaEvent_t ev_stop = nullptr;
    };

    struct MatmulContext {
        int dev_id = 0;
        int64_t r_offset = 0;
        int64_t r_rows = 0;
        float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
        std::vector<cudaStream_t> streams;
        cudaEvent_t ev_b_start = nullptr;
        cudaEvent_t ev_b_ready = nullptr;
        std::vector<ChunkTimer> chunks;
    };

    std::vector<MatmulContext> contexts;
    contexts.reserve(total_slices);
    cudaError_t first_err = cudaSuccess;

    auto cleanup_all = [&]() {
        for (auto& ctx : contexts) {
            cudaSetDevice(ctx.dev_id);
            for (auto& s : ctx.streams) {
                if (s) cudaStreamSynchronize(s);
            }
            if (ctx.d_A) cudaFree(ctx.d_A);
            if (ctx.d_B) cudaFree(ctx.d_B);
            if (ctx.d_C) cudaFree(ctx.d_C);
            if (ctx.ev_b_start) cudaEventDestroy(ctx.ev_b_start);
            if (ctx.ev_b_ready) cudaEventDestroy(ctx.ev_b_ready);
            for (auto& ch : ctx.chunks) {
                if (ch.ev_start) cudaEventDestroy(ch.ev_start);
                if (ch.ev_h2d) cudaEventDestroy(ch.ev_h2d);
                if (ch.ev_kern) cudaEventDestroy(ch.ev_kern);
                if (ch.ev_stop) cudaEventDestroy(ch.ev_stop);
            }
            for (auto& s : ctx.streams) {
                if (s) cudaStreamDestroy(s);
            }
        }
    };

    double peak_vram_bytes = 0.0;

    for (int d = 0; d < total_slices && first_err == cudaSuccess; ++d) {
        int req_dev = config ? config->devices[d].device_id : d;
        int dev_id = (device_count_ > 0) ? (req_dev % device_count_) : 0;
        if (dev_id < 0) dev_id = 0;
        int64_t r_offset = config ? config->devices[d].row_offset : 0;
        int64_t r_rows   = config ? config->devices[d].num_rows : M;
        if (r_rows <= 0 || r_offset < 0 || r_offset + r_rows > M) continue;

        first_err = cudaSetDevice(dev_id);
        if (first_err != cudaSuccess) break;

        contexts.emplace_back();
        MatmulContext& ctx = contexts.back();
        ctx.dev_id = dev_id;
        ctx.r_offset = r_offset;
        ctx.r_rows = r_rows;

        int num_chunks = clamp_chunks(config, r_rows);
        int num_streams = std::min(num_chunks, 4);
        ctx.streams.resize(num_streams, nullptr);
        for (int s = 0; s < num_streams; ++s) {
            first_err = cudaStreamCreate(&ctx.streams[s]);
            if (first_err != cudaSuccess) break;
        }
        if (first_err != cudaSuccess) break;

        size_t bytes_A = static_cast<size_t>(r_rows) * static_cast<size_t>(K) * sizeof(float);
        size_t bytes_B = static_cast<size_t>(K) * static_cast<size_t>(N) * sizeof(float);
        size_t bytes_C = static_cast<size_t>(r_rows) * static_cast<size_t>(N) * sizeof(float);
        peak_vram_bytes += static_cast<double>(bytes_A + bytes_B + bytes_C);

        first_err = cudaMalloc(&ctx.d_A, bytes_A);
        if (first_err == cudaSuccess) first_err = cudaMalloc(&ctx.d_B, bytes_B);
        if (first_err == cudaSuccess) first_err = cudaMalloc(&ctx.d_C, bytes_C);
        if (first_err == cudaSuccess) first_err = cudaEventCreate(&ctx.ev_b_start);
        if (first_err == cudaSuccess) first_err = cudaEventCreate(&ctx.ev_b_ready);
        if (first_err != cudaSuccess) break;

        // Transfer shared B matrix once on stream 0, signal other chunk streams
        first_err = cudaEventRecord(ctx.ev_b_start, ctx.streams[0]);
        if (first_err == cudaSuccess) {
            first_err = cudaMemcpyAsync(ctx.d_B, B, bytes_B, cudaMemcpyHostToDevice, ctx.streams[0]);
        }
        if (first_err == cudaSuccess) {
            first_err = cudaEventRecord(ctx.ev_b_ready, ctx.streams[0]);
        }
        if (first_err != cudaSuccess) break;

        ctx.chunks.resize(num_chunks);
        int64_t base_rows = r_rows / num_chunks;
        int64_t rem_rows  = r_rows % num_chunks;
        int64_t local_off = 0;

        for (int c = 0; c < num_chunks && first_err == cudaSuccess; ++c) {
            int64_t c_rows = base_rows + (c < rem_rows ? 1 : 0);
            if (c_rows <= 0) continue;
            cudaStream_t st = ctx.streams[c % num_streams];
            ChunkTimer& ct = ctx.chunks[c];

            first_err = cudaEventCreate(&ct.ev_start);
            if (first_err == cudaSuccess) first_err = cudaEventCreate(&ct.ev_h2d);
            if (first_err == cudaSuccess) first_err = cudaEventCreate(&ct.ev_kern);
            if (first_err == cudaSuccess) first_err = cudaEventCreate(&ct.ev_stop);
            if (first_err != cudaSuccess) break;

            if (c % num_streams != 0) {
                first_err = cudaStreamWaitEvent(st, ctx.ev_b_ready, 0);
                if (first_err != cudaSuccess) break;
            }

            first_err = cudaEventRecord(ct.ev_start, st);
            if (first_err == cudaSuccess) {
                first_err = cudaMemcpyAsync(
                    ctx.d_A + local_off * K,
                    A + (r_offset + local_off) * K,
                    static_cast<size_t>(c_rows) * static_cast<size_t>(K) * sizeof(float),
                    cudaMemcpyHostToDevice, st
                );
            }
            if (first_err == cudaSuccess) first_err = cudaEventRecord(ct.ev_h2d, st);
            if (first_err != cudaSuccess) break;

            dim3 block(16, 16);
            dim3 grid(static_cast<unsigned>((N + 15) / 16), static_cast<unsigned>((c_rows + 15) / 16));
            matmul_tiled_kernel<<<grid, block, 0, st>>>(
                ctx.d_A + local_off * K, ctx.d_B, ctx.d_C + local_off * N,
                0, c_rows, c_rows, N, K
            );
            first_err = cudaGetLastError();
            if (first_err == cudaSuccess) first_err = cudaEventRecord(ct.ev_kern, st);
            if (first_err == cudaSuccess) {
                first_err = cudaMemcpyAsync(
                    C + (r_offset + local_off) * N,
                    ctx.d_C + local_off * N,
                    static_cast<size_t>(c_rows) * static_cast<size_t>(N) * sizeof(float),
                    cudaMemcpyDeviceToHost, st
                );
            }
            if (first_err == cudaSuccess) first_err = cudaEventRecord(ct.ev_stop, st);
            local_off += c_rows;
        }
    }

    if (first_err != cudaSuccess) {
        cleanup_all();
        if (metrics) metrics->status_code = static_cast<int>(first_err);
        return -1;
    }

    double max_exec_ms = 0.0;
    double max_comm_ms = 0.0;
    double max_dev_ms = 0.0;
    double min_dev_ms = 1e18;

    for (auto& ctx : contexts) {
        cudaSetDevice(ctx.dev_id);
        for (auto& s : ctx.streams) {
            cudaError_t serr = cudaStreamSynchronize(s);
            if (serr != cudaSuccess && first_err == cudaSuccess) first_err = serr;
        }
        if (first_err != cudaSuccess) continue;

        double dev_comm = elapsed_ms_between(ctx.ev_b_start, ctx.ev_b_ready);
        double dev_exec = 0.0;
        for (auto& ch : ctx.chunks) {
            if (!ch.ev_start) continue;
            dev_comm += elapsed_ms_between(ch.ev_start, ch.ev_h2d);
            dev_exec += elapsed_ms_between(ch.ev_h2d, ch.ev_kern);
            dev_comm += elapsed_ms_between(ch.ev_kern, ch.ev_stop);
        }
        double dev_total = dev_comm + dev_exec;
        max_exec_ms = std::max(max_exec_ms, dev_exec);
        max_comm_ms = std::max(max_comm_ms, dev_comm);
        max_dev_ms  = std::max(max_dev_ms, dev_total);
        min_dev_ms  = std::min(min_dev_ms, dev_total);
    }

    cleanup_all();

    if (first_err != cudaSuccess) {
        if (metrics) metrics->status_code = static_cast<int>(first_err);
        return -1;
    }

    auto wall_end = std::chrono::high_resolution_clock::now();
    double wall_ms = std::chrono::duration<double, std::milli>(wall_end - wall_start).count();
    if (wall_ms <= 0.0) wall_ms = 1e-4;
    if (min_dev_ms > max_dev_ms) min_dev_ms = max_dev_ms;

    if (metrics) {
        metrics->total_wall_time_ms = wall_ms;
        metrics->t_exec_ms = max_exec_ms;
        metrics->t_comm_ms = max_comm_ms;
        metrics->t_idle_ms = (contexts.size() > 1) ? std::max(0.0, max_dev_ms - min_dev_ms) : 0.0;
        metrics->peak_vram_mb = peak_vram_bytes / (1024.0 * 1024.0);
        metrics->checksum = static_cast<uint64_t>(C[0] * 1000.0f) ^ static_cast<uint64_t>(C[M * N - 1] * 1000.0f);
        metrics->status_code = 0;
    }

    return 0;
}

int CudaBackend::execute_conv2d(
    const float* input,
    const float* filter,
    float* output,
    int64_t batch,
    int64_t in_h,
    int64_t in_w,
    int64_t in_c,
    int64_t out_c,
    int64_t k_h,
    int64_t k_w,
    const TaskConfig* config,
    TelemetryMetrics* metrics
) {
    int64_t out_h = in_h - k_h + 1;
    int64_t out_w = in_w - k_w + 1;
    if (!input || !filter || !output || out_h <= 0 || out_w <= 0 || batch <= 0 || in_c <= 0 || out_c <= 0) {
        if (metrics) metrics->status_code = -1;
        return -1;
    }
    if (device_count_ <= 0) {
        int cnt = 0;
        if (init_devices(&cnt) != 0 || cnt <= 0) {
            if (metrics) metrics->status_code = -1;
            return -1;
        }
    }

    auto wall_start = std::chrono::high_resolution_clock::now();
    int total_slices = (config && config->num_devices > 0) ? std::min(config->num_devices, GPUHIVE_MAX_DEVICES) : 1;
    int64_t filter_elements = k_h * k_w * in_c * out_c;

    struct ChunkTimer {
        cudaEvent_t ev_start = nullptr;
        cudaEvent_t ev_h2d = nullptr;
        cudaEvent_t ev_kern = nullptr;
        cudaEvent_t ev_stop = nullptr;
    };

    struct ConvContext {
        int dev_id = 0;
        int64_t b_offset = 0;
        int64_t b_count = 0;
        float *d_in = nullptr, *d_fil = nullptr, *d_out = nullptr;
        std::vector<cudaStream_t> streams;
        cudaEvent_t ev_f_start = nullptr;
        cudaEvent_t ev_f_ready = nullptr;
        std::vector<ChunkTimer> chunks;
    };

    std::vector<ConvContext> contexts;
    contexts.reserve(total_slices);
    cudaError_t first_err = cudaSuccess;

    auto cleanup_all = [&]() {
        for (auto& ctx : contexts) {
            cudaSetDevice(ctx.dev_id);
            for (auto& s : ctx.streams) {
                if (s) cudaStreamSynchronize(s);
            }
            if (ctx.d_in) cudaFree(ctx.d_in);
            if (ctx.d_fil) cudaFree(ctx.d_fil);
            if (ctx.d_out) cudaFree(ctx.d_out);
            if (ctx.ev_f_start) cudaEventDestroy(ctx.ev_f_start);
            if (ctx.ev_f_ready) cudaEventDestroy(ctx.ev_f_ready);
            for (auto& ch : ctx.chunks) {
                if (ch.ev_start) cudaEventDestroy(ch.ev_start);
                if (ch.ev_h2d) cudaEventDestroy(ch.ev_h2d);
                if (ch.ev_kern) cudaEventDestroy(ch.ev_kern);
                if (ch.ev_stop) cudaEventDestroy(ch.ev_stop);
            }
            for (auto& s : ctx.streams) {
                if (s) cudaStreamDestroy(s);
            }
        }
    };

    double peak_vram_bytes = 0.0;
    int64_t in_sample_elems = in_h * in_w * in_c;
    int64_t out_sample_elems = out_h * out_w * out_c;

    for (int d = 0; d < total_slices && first_err == cudaSuccess; ++d) {
        int req_dev = config ? config->devices[d].device_id : d;
        int dev_id = (device_count_ > 0) ? (req_dev % device_count_) : 0;
        if (dev_id < 0) dev_id = 0;
        int64_t b_offset = config ? config->devices[d].row_offset : 0;
        int64_t b_count  = config ? config->devices[d].num_rows : batch;
        if (b_count <= 0 || b_offset < 0 || b_offset + b_count > batch) continue;

        first_err = cudaSetDevice(dev_id);
        if (first_err != cudaSuccess) break;

        contexts.emplace_back();
        ConvContext& ctx = contexts.back();
        ctx.dev_id = dev_id;
        ctx.b_offset = b_offset;
        ctx.b_count = b_count;

        int num_chunks = clamp_chunks(config, b_count);
        int num_streams = std::min(num_chunks, 4);
        ctx.streams.resize(num_streams, nullptr);
        for (int s = 0; s < num_streams; ++s) {
            first_err = cudaStreamCreate(&ctx.streams[s]);
            if (first_err != cudaSuccess) break;
        }
        if (first_err != cudaSuccess) break;

        size_t bytes_in = static_cast<size_t>(b_count) * static_cast<size_t>(in_sample_elems) * sizeof(float);
        size_t bytes_fil = static_cast<size_t>(filter_elements) * sizeof(float);
        size_t bytes_out = static_cast<size_t>(b_count) * static_cast<size_t>(out_sample_elems) * sizeof(float);
        peak_vram_bytes += static_cast<double>(bytes_in + bytes_fil + bytes_out);

        first_err = cudaMalloc(&ctx.d_in, bytes_in);
        if (first_err == cudaSuccess) first_err = cudaMalloc(&ctx.d_fil, bytes_fil);
        if (first_err == cudaSuccess) first_err = cudaMalloc(&ctx.d_out, bytes_out);
        if (first_err == cudaSuccess) first_err = cudaEventCreate(&ctx.ev_f_start);
        if (first_err == cudaSuccess) first_err = cudaEventCreate(&ctx.ev_f_ready);
        if (first_err != cudaSuccess) break;

        first_err = cudaEventRecord(ctx.ev_f_start, ctx.streams[0]);
        if (first_err == cudaSuccess) {
            first_err = cudaMemcpyAsync(ctx.d_fil, filter, bytes_fil, cudaMemcpyHostToDevice, ctx.streams[0]);
        }
        if (first_err == cudaSuccess) {
            first_err = cudaEventRecord(ctx.ev_f_ready, ctx.streams[0]);
        }
        if (first_err != cudaSuccess) break;

        ctx.chunks.resize(num_chunks);
        int64_t base_b = b_count / num_chunks;
        int64_t rem_b  = b_count % num_chunks;
        int64_t local_b = 0;

        for (int c = 0; c < num_chunks && first_err == cudaSuccess; ++c) {
            int64_t c_b = base_b + (c < rem_b ? 1 : 0);
            if (c_b <= 0) continue;
            cudaStream_t st = ctx.streams[c % num_streams];
            ChunkTimer& ct = ctx.chunks[c];

            first_err = cudaEventCreate(&ct.ev_start);
            if (first_err == cudaSuccess) first_err = cudaEventCreate(&ct.ev_h2d);
            if (first_err == cudaSuccess) first_err = cudaEventCreate(&ct.ev_kern);
            if (first_err == cudaSuccess) first_err = cudaEventCreate(&ct.ev_stop);
            if (first_err != cudaSuccess) break;

            if (c % num_streams != 0) {
                first_err = cudaStreamWaitEvent(st, ctx.ev_f_ready, 0);
                if (first_err != cudaSuccess) break;
            }

            int64_t c_in_elems = c_b * in_sample_elems;
            int64_t c_out_elems = c_b * out_sample_elems;

            first_err = cudaEventRecord(ct.ev_start, st);
            if (first_err == cudaSuccess) {
                first_err = cudaMemcpyAsync(
                    ctx.d_in + local_b * in_sample_elems,
                    input + (b_offset + local_b) * in_sample_elems,
                    static_cast<size_t>(c_in_elems) * sizeof(float),
                    cudaMemcpyHostToDevice, st
                );
            }
            if (first_err == cudaSuccess) first_err = cudaEventRecord(ct.ev_h2d, st);
            if (first_err != cudaSuccess) break;

            int threads = 256;
            int64_t blocks = (c_out_elems + threads - 1) / threads;
            if (blocks <= 0) blocks = 1;
            conv2d_kernel<<<static_cast<unsigned>(blocks), threads, 0, st>>>(
                ctx.d_in + local_b * in_sample_elems,
                ctx.d_fil,
                ctx.d_out + local_b * out_sample_elems,
                c_b, in_h, in_w, in_c, out_c, k_h, k_w
            );
            first_err = cudaGetLastError();
            if (first_err == cudaSuccess) first_err = cudaEventRecord(ct.ev_kern, st);
            if (first_err == cudaSuccess) {
                first_err = cudaMemcpyAsync(
                    output + (b_offset + local_b) * out_sample_elems,
                    ctx.d_out + local_b * out_sample_elems,
                    static_cast<size_t>(c_out_elems) * sizeof(float),
                    cudaMemcpyDeviceToHost, st
                );
            }
            if (first_err == cudaSuccess) first_err = cudaEventRecord(ct.ev_stop, st);
            local_b += c_b;
        }
    }

    if (first_err != cudaSuccess) {
        cleanup_all();
        if (metrics) metrics->status_code = static_cast<int>(first_err);
        return -1;
    }

    double max_exec_ms = 0.0;
    double max_comm_ms = 0.0;
    double max_dev_ms = 0.0;
    double min_dev_ms = 1e18;

    for (auto& ctx : contexts) {
        cudaSetDevice(ctx.dev_id);
        for (auto& s : ctx.streams) {
            cudaError_t serr = cudaStreamSynchronize(s);
            if (serr != cudaSuccess && first_err == cudaSuccess) first_err = serr;
        }
        if (first_err != cudaSuccess) continue;

        double dev_comm = elapsed_ms_between(ctx.ev_f_start, ctx.ev_f_ready);
        double dev_exec = 0.0;
        for (auto& ch : ctx.chunks) {
            if (!ch.ev_start) continue;
            dev_comm += elapsed_ms_between(ch.ev_start, ch.ev_h2d);
            dev_exec += elapsed_ms_between(ch.ev_h2d, ch.ev_kern);
            dev_comm += elapsed_ms_between(ch.ev_kern, ch.ev_stop);
        }
        double dev_total = dev_comm + dev_exec;
        max_exec_ms = std::max(max_exec_ms, dev_exec);
        max_comm_ms = std::max(max_comm_ms, dev_comm);
        max_dev_ms  = std::max(max_dev_ms, dev_total);
        min_dev_ms  = std::min(min_dev_ms, dev_total);
    }

    cleanup_all();

    if (first_err != cudaSuccess) {
        if (metrics) metrics->status_code = static_cast<int>(first_err);
        return -1;
    }

    auto wall_end = std::chrono::high_resolution_clock::now();
    double wall_ms = std::chrono::duration<double, std::milli>(wall_end - wall_start).count();
    if (wall_ms <= 0.0) wall_ms = 1e-4;
    if (min_dev_ms > max_dev_ms) min_dev_ms = max_dev_ms;

    if (metrics) {
        int64_t total_out = batch * out_sample_elems;
        metrics->total_wall_time_ms = wall_ms;
        metrics->t_exec_ms = max_exec_ms;
        metrics->t_comm_ms = max_comm_ms;
        metrics->t_idle_ms = (contexts.size() > 1) ? std::max(0.0, max_dev_ms - min_dev_ms) : 0.0;
        metrics->peak_vram_mb = peak_vram_bytes / (1024.0 * 1024.0);
        metrics->checksum = static_cast<uint64_t>(output[0] * 1000.0f) ^ static_cast<uint64_t>(output[total_out - 1] * 1000.0f);
        metrics->status_code = 0;
    }

    return 0;
}

int CudaBackend::execute_stencil(
    const float* input,
    float* output,
    int64_t dim_x,
    int64_t dim_y,
    int64_t iterations,
    const TaskConfig* config,
    TelemetryMetrics* metrics
) {
    if (!input || !output || dim_x <= 0 || dim_y <= 0) {
        if (metrics) metrics->status_code = -1;
        return -1;
    }
    if (iterations <= 0) iterations = 1;
    if (device_count_ <= 0) {
        int cnt = 0;
        if (init_devices(&cnt) != 0 || cnt <= 0) {
            if (metrics) metrics->status_code = -1;
            return -1;
        }
    }

    auto wall_start = std::chrono::high_resolution_clock::now();
    int total_slices = (config && config->num_devices > 0) ? std::min(config->num_devices, GPUHIVE_MAX_DEVICES) : 1;

    struct StencilContext {
        int dev_id = 0;
        int64_t r_offset = 0;
        int64_t r_rows = 0;
        bool has_top = false;
        bool has_bot = false;
        int64_t local_start_y = 0;
        int64_t local_h = 0;
        cudaStream_t stream = nullptr;
        float *d_in = nullptr, *d_out = nullptr;
        float *cur_in = nullptr, *cur_out = nullptr;
        cudaEvent_t ev_a = nullptr, ev_b = nullptr;
        double comm_ms = 0.0;
        double exec_ms = 0.0;
    };

    std::vector<StencilContext> contexts;
    contexts.reserve(total_slices);
    cudaError_t first_err = cudaSuccess;

    auto cleanup_all = [&]() {
        for (auto& ctx : contexts) {
            cudaSetDevice(ctx.dev_id);
            if (ctx.stream) cudaStreamSynchronize(ctx.stream);
            if (ctx.d_in) cudaFree(ctx.d_in);
            if (ctx.d_out) cudaFree(ctx.d_out);
            if (ctx.ev_a) cudaEventDestroy(ctx.ev_a);
            if (ctx.ev_b) cudaEventDestroy(ctx.ev_b);
            if (ctx.stream) cudaStreamDestroy(ctx.stream);
        }
    };

    double peak_vram_bytes = 0.0;

    // Build slice descriptors (sorted by r_offset for neighbor halo exchange)
    for (int d = 0; d < total_slices && first_err == cudaSuccess; ++d) {
        int req_dev = config ? config->devices[d].device_id : d;
        int dev_id = (device_count_ > 0) ? (req_dev % device_count_) : 0;
        if (dev_id < 0) dev_id = 0;
        int64_t r_offset = config ? config->devices[d].row_offset : 0;
        int64_t r_rows   = config ? config->devices[d].num_rows : dim_y;
        if (r_rows <= 0 || r_offset < 0 || r_offset + r_rows > dim_y) continue;

        first_err = cudaSetDevice(dev_id);
        if (first_err != cudaSuccess) break;

        contexts.emplace_back();
        StencilContext& ctx = contexts.back();
        ctx.dev_id = dev_id;
        ctx.r_offset = r_offset;
        ctx.r_rows = r_rows;
        ctx.has_top = (r_offset > 0);
        ctx.has_bot = (r_offset + r_rows < dim_y);
        ctx.local_start_y = ctx.has_top ? 1 : 0;
        ctx.local_h = r_rows + (ctx.has_top ? 1 : 0) + (ctx.has_bot ? 1 : 0);

        size_t buf_bytes = static_cast<size_t>(ctx.local_h) * static_cast<size_t>(dim_x) * sizeof(float);
        peak_vram_bytes += static_cast<double>(buf_bytes * 2);

        first_err = cudaStreamCreate(&ctx.stream);
        if (first_err == cudaSuccess) first_err = cudaMalloc(&ctx.d_in, buf_bytes);
        if (first_err == cudaSuccess) first_err = cudaMalloc(&ctx.d_out, buf_bytes);
        if (first_err == cudaSuccess) first_err = cudaEventCreate(&ctx.ev_a);
        if (first_err == cudaSuccess) first_err = cudaEventCreate(&ctx.ev_b);
        if (first_err != cudaSuccess) break;

        ctx.cur_in = ctx.d_in;
        ctx.cur_out = ctx.d_out;

        int64_t copy_start_row = r_offset - (ctx.has_top ? 1 : 0);
        first_err = cudaEventRecord(ctx.ev_a, ctx.stream);
        if (first_err == cudaSuccess) {
            first_err = cudaMemcpyAsync(
                ctx.d_in,
                input + copy_start_row * dim_x,
                buf_bytes,
                cudaMemcpyHostToDevice, ctx.stream
            );
        }
        if (first_err == cudaSuccess) first_err = cudaEventRecord(ctx.ev_b, ctx.stream);
    }

    if (first_err != cudaSuccess) {
        cleanup_all();
        if (metrics) metrics->status_code = static_cast<int>(first_err);
        return -1;
    }

    // Ensure slices are ordered top-to-bottom for deterministic halo exchange
    std::sort(contexts.begin(), contexts.end(), [](const StencilContext& a, const StencilContext& b) {
        return a.r_offset < b.r_offset;
    });

    // Record initial H2D times
    for (auto& ctx : contexts) {
        cudaSetDevice(ctx.dev_id);
        cudaError_t serr = cudaStreamSynchronize(ctx.stream);
        if (serr != cudaSuccess) { first_err = serr; break; }
        ctx.comm_ms += elapsed_ms_between(ctx.ev_a, ctx.ev_b);
    }

    // Staging buffers for host-mediated halo exchange between iterations
    std::vector<std::vector<float>> top_boundary(contexts.size());
    std::vector<std::vector<float>> bot_boundary(contexts.size());
    if (contexts.size() > 1 && iterations > 1) {
        for (size_t i = 0; i < contexts.size(); ++i) {
            top_boundary[i].resize(static_cast<size_t>(dim_x));
            bot_boundary[i].resize(static_cast<size_t>(dim_x));
        }
    }

    dim3 block(16, 16);
    for (int64_t it = 0; it < iterations && first_err == cudaSuccess; ++it) {
        // Launch stencil step across all slices
        for (auto& ctx : contexts) {
            cudaSetDevice(ctx.dev_id);
            dim3 grid(static_cast<unsigned>((dim_x + 15) / 16), static_cast<unsigned>((ctx.r_rows + 15) / 16));
            first_err = cudaEventRecord(ctx.ev_a, ctx.stream);
            if (first_err != cudaSuccess) break;
            stencil_local_kernel<<<grid, block, 0, ctx.stream>>>(
                ctx.cur_in, ctx.cur_out,
                ctx.local_start_y, ctx.r_rows, ctx.r_offset, dim_x, dim_y
            );
            first_err = cudaGetLastError();
            if (first_err == cudaSuccess) first_err = cudaEventRecord(ctx.ev_b, ctx.stream);
            if (first_err != cudaSuccess) break;
        }
        if (first_err != cudaSuccess) break;

        for (auto& ctx : contexts) {
            cudaSetDevice(ctx.dev_id);
            cudaError_t serr = cudaStreamSynchronize(ctx.stream);
            if (serr != cudaSuccess) { first_err = serr; break; }
            ctx.exec_ms += elapsed_ms_between(ctx.ev_a, ctx.ev_b);
        }
        if (first_err != cudaSuccess) break;

        // Exchange 1-row halos between adjacent slices before next iteration
        if (it + 1 < iterations) {
            if (contexts.size() > 1) {
                auto halo_t0 = std::chrono::high_resolution_clock::now();
                size_t row_bytes = static_cast<size_t>(dim_x) * sizeof(float);

                // Pairwise exchange between slice i and slice i+1
                for (size_t i = 0; i + 1 < contexts.size() && first_err == cudaSuccess; ++i) {
                    auto& upper = contexts[i];
                    auto& lower = contexts[i + 1];
                    float* upper_last_owned = upper.cur_out + (upper.local_start_y + upper.r_rows - 1) * dim_x;
                    float* upper_bot_halo   = upper.cur_out + (upper.local_start_y + upper.r_rows) * dim_x;
                    float* lower_first_owned = lower.cur_out + lower.local_start_y * dim_x;
                    float* lower_top_halo    = lower.cur_out; // local row 0 (since lower.has_top == true)

                    bool use_p2p = (upper.dev_id != lower.dev_id) &&
                                   (upper.dev_id < GPUHIVE_MAX_DEVICES && lower.dev_id < GPUHIVE_MAX_DEVICES) &&
                                   p2p_matrix_[upper.dev_id][lower.dev_id];

                    if (upper.dev_id == lower.dev_id) {
                        cudaSetDevice(upper.dev_id);
                        first_err = cudaMemcpyAsync(lower_top_halo, upper_last_owned, row_bytes, cudaMemcpyDeviceToDevice, upper.stream);
                        if (first_err == cudaSuccess) {
                            first_err = cudaMemcpyAsync(upper_bot_halo, lower_first_owned, row_bytes, cudaMemcpyDeviceToDevice, upper.stream);
                        }
                    } else if (use_p2p) {
                        first_err = cudaMemcpyPeerAsync(lower_top_halo, lower.dev_id, upper_last_owned, upper.dev_id, row_bytes, upper.stream);
                        if (first_err == cudaSuccess) {
                            first_err = cudaMemcpyPeerAsync(upper_bot_halo, upper.dev_id, lower_first_owned, lower.dev_id, row_bytes, lower.stream);
                        }
                    } else {
                        // Host-staged exchange
                        cudaSetDevice(upper.dev_id);
                        first_err = cudaMemcpy(bot_boundary[i].data(), upper_last_owned, row_bytes, cudaMemcpyDeviceToHost);
                        if (first_err == cudaSuccess) {
                            cudaSetDevice(lower.dev_id);
                            first_err = cudaMemcpy(top_boundary[i + 1].data(), lower_first_owned, row_bytes, cudaMemcpyDeviceToHost);
                        }
                        if (first_err == cudaSuccess) {
                            cudaSetDevice(lower.dev_id);
                            first_err = cudaMemcpy(lower_top_halo, bot_boundary[i].data(), row_bytes, cudaMemcpyHostToDevice);
                        }
                        if (first_err == cudaSuccess) {
                            cudaSetDevice(upper.dev_id);
                            first_err = cudaMemcpy(upper_bot_halo, top_boundary[i + 1].data(), row_bytes, cudaMemcpyHostToDevice);
                        }
                    }
                }
                for (auto& ctx : contexts) {
                    cudaSetDevice(ctx.dev_id);
                    cudaError_t serr = cudaStreamSynchronize(ctx.stream);
                    if (serr != cudaSuccess && first_err == cudaSuccess) first_err = serr;
                }
                auto halo_t1 = std::chrono::high_resolution_clock::now();
                double halo_ms = std::chrono::duration<double, std::milli>(halo_t1 - halo_t0).count();
                for (auto& ctx : contexts) {
                    ctx.comm_ms += halo_ms;
                }
            }

            for (auto& ctx : contexts) {
                std::swap(ctx.cur_in, ctx.cur_out);
            }
        }
    }

    // Final D2H of owned rows
    for (auto& ctx : contexts) {
        if (first_err != cudaSuccess) break;
        cudaSetDevice(ctx.dev_id);
        first_err = cudaEventRecord(ctx.ev_a, ctx.stream);
        if (first_err == cudaSuccess) {
            first_err = cudaMemcpyAsync(
                output + ctx.r_offset * dim_x,
                ctx.cur_out + ctx.local_start_y * dim_x,
                static_cast<size_t>(ctx.r_rows) * static_cast<size_t>(dim_x) * sizeof(float),
                cudaMemcpyDeviceToHost, ctx.stream
            );
        }
        if (first_err == cudaSuccess) first_err = cudaEventRecord(ctx.ev_b, ctx.stream);
    }

    double max_exec_ms = 0.0;
    double max_comm_ms = 0.0;
    double max_dev_ms = 0.0;
    double min_dev_ms = 1e18;

    for (auto& ctx : contexts) {
        cudaSetDevice(ctx.dev_id);
        cudaError_t serr = cudaStreamSynchronize(ctx.stream);
        if (serr != cudaSuccess && first_err == cudaSuccess) first_err = serr;
        if (first_err != cudaSuccess) continue;
        ctx.comm_ms += elapsed_ms_between(ctx.ev_a, ctx.ev_b);
        double dev_total = ctx.comm_ms + ctx.exec_ms;
        max_exec_ms = std::max(max_exec_ms, ctx.exec_ms);
        max_comm_ms = std::max(max_comm_ms, ctx.comm_ms);
        max_dev_ms  = std::max(max_dev_ms, dev_total);
        min_dev_ms  = std::min(min_dev_ms, dev_total);
    }

    cleanup_all();

    if (first_err != cudaSuccess) {
        if (metrics) metrics->status_code = static_cast<int>(first_err);
        return -1;
    }

    auto wall_end = std::chrono::high_resolution_clock::now();
    double wall_ms = std::chrono::duration<double, std::milli>(wall_end - wall_start).count();
    if (wall_ms <= 0.0) wall_ms = 1e-4;
    if (min_dev_ms > max_dev_ms) min_dev_ms = max_dev_ms;

    if (metrics) {
        int64_t total_elems = dim_x * dim_y;
        metrics->total_wall_time_ms = wall_ms;
        metrics->t_exec_ms = max_exec_ms;
        metrics->t_comm_ms = max_comm_ms;
        metrics->t_idle_ms = (contexts.size() > 1) ? std::max(0.0, max_dev_ms - min_dev_ms) : 0.0;
        metrics->peak_vram_mb = peak_vram_bytes / (1024.0 * 1024.0);
        metrics->checksum = static_cast<uint64_t>(output[0] * 1000.0f) ^ static_cast<uint64_t>(output[total_elems - 1] * 1000.0f);
        metrics->status_code = 0;
    }

    return 0;
}

int CudaBackend::execute_reduce(
    const float* input,
    float* output,
    int64_t total_elements,
    int reduce_op,
    const TaskConfig* config,
    TelemetryMetrics* metrics
) {
    if (total_elements <= 0) {
        if (output) *output = 0.0f;
        if (metrics) {
            metrics->total_wall_time_ms = 0.0;
            metrics->t_exec_ms = 0.0;
            metrics->t_comm_ms = 0.0;
            metrics->t_idle_ms = 0.0;
            metrics->peak_vram_mb = 0.0;
            metrics->checksum = 0;
            metrics->status_code = 0;
        }
        return 0;
    }
    if (!input || !output) {
        if (metrics) metrics->status_code = -1;
        return -1;
    }
    if (device_count_ <= 0) {
        int cnt = 0;
        if (init_devices(&cnt) != 0 || cnt <= 0) {
            if (metrics) metrics->status_code = -1;
            return -1;
        }
    }

    auto wall_start = std::chrono::high_resolution_clock::now();
    int total_slices = (config && config->num_devices > 0) ? std::min(config->num_devices, GPUHIVE_MAX_DEVICES) : 1;

    // Check whether caller provided explicit partition offsets/lengths (from RL work_distribution)
    bool has_explicit_partition = false;
    if (config && config->num_devices > 0) {
        int64_t sum_rows = 0;
        for (int d = 0; d < total_slices; ++d) {
            if (config->devices[d].num_rows > 0) sum_rows += config->devices[d].num_rows;
        }
        has_explicit_partition = (sum_rows == total_elements);
    }

    struct ReduceContext {
        int dev_id = 0;
        int64_t offset = 0;
        int64_t len = 0;
        cudaStream_t stream = nullptr;
        float *d_in = nullptr;
        float *d_block_out = nullptr;
        int blocks = 0;
        cudaEvent_t ev_start = nullptr, ev_h2d = nullptr, ev_kern = nullptr, ev_stop = nullptr;
    };

    std::vector<ReduceContext> contexts;
    contexts.reserve(total_slices);
    cudaError_t first_err = cudaSuccess;

    auto cleanup_all = [&]() {
        for (auto& ctx : contexts) {
            cudaSetDevice(ctx.dev_id);
            if (ctx.stream) cudaStreamSynchronize(ctx.stream);
            if (ctx.d_in) cudaFree(ctx.d_in);
            if (ctx.d_block_out) cudaFree(ctx.d_block_out);
            if (ctx.ev_start) cudaEventDestroy(ctx.ev_start);
            if (ctx.ev_h2d) cudaEventDestroy(ctx.ev_h2d);
            if (ctx.ev_kern) cudaEventDestroy(ctx.ev_kern);
            if (ctx.ev_stop) cudaEventDestroy(ctx.ev_stop);
            if (ctx.stream) cudaStreamDestroy(ctx.stream);
        }
    };

    double peak_vram_bytes = 0.0;
    int64_t eq_chunk = total_elements / total_slices;

    for (int d = 0; d < total_slices && first_err == cudaSuccess; ++d) {
        int req_dev = config ? config->devices[d].device_id : d;
        int dev_id = (device_count_ > 0) ? (req_dev % device_count_) : 0;
        if (dev_id < 0) dev_id = 0;

        int64_t offset = has_explicit_partition ? config->devices[d].row_offset : (d * eq_chunk);
        int64_t len = has_explicit_partition
            ? config->devices[d].num_rows
            : ((d == total_slices - 1) ? (total_elements - offset) : eq_chunk);
        if (len <= 0 || offset < 0 || offset + len > total_elements) continue;

        first_err = cudaSetDevice(dev_id);
        if (first_err != cudaSuccess) break;

        contexts.emplace_back();
        ReduceContext& ctx = contexts.back();
        ctx.dev_id = dev_id;
        ctx.offset = offset;
        ctx.len = len;

        int threads = 256;
        int64_t blocks = (len + 511) / 512;
        if (blocks <= 0) blocks = 1;
        ctx.blocks = static_cast<int>(blocks);

        size_t bytes_in = static_cast<size_t>(len) * sizeof(float);
        size_t bytes_out = static_cast<size_t>(ctx.blocks) * sizeof(float);
        peak_vram_bytes += static_cast<double>(bytes_in + bytes_out);

        first_err = cudaStreamCreate(&ctx.stream);
        if (first_err == cudaSuccess) first_err = cudaMalloc(&ctx.d_in, bytes_in);
        if (first_err == cudaSuccess) first_err = cudaMalloc(&ctx.d_block_out, bytes_out);
        if (first_err == cudaSuccess) first_err = cudaEventCreate(&ctx.ev_start);
        if (first_err == cudaSuccess) first_err = cudaEventCreate(&ctx.ev_h2d);
        if (first_err == cudaSuccess) first_err = cudaEventCreate(&ctx.ev_kern);
        if (first_err == cudaSuccess) first_err = cudaEventCreate(&ctx.ev_stop);
        if (first_err != cudaSuccess) break;

        first_err = cudaEventRecord(ctx.ev_start, ctx.stream);
        if (first_err == cudaSuccess) {
            first_err = cudaMemcpyAsync(ctx.d_in, input + offset, bytes_in, cudaMemcpyHostToDevice, ctx.stream);
        }
        if (first_err == cudaSuccess) first_err = cudaEventRecord(ctx.ev_h2d, ctx.stream);
        if (first_err != cudaSuccess) break;

        reduce_kernel<<<static_cast<unsigned>(ctx.blocks), threads, threads * sizeof(float), ctx.stream>>>(
            ctx.d_in, ctx.d_block_out, len, reduce_op
        );
        first_err = cudaGetLastError();
        if (first_err == cudaSuccess) first_err = cudaEventRecord(ctx.ev_kern, ctx.stream);
    }

    if (first_err != cudaSuccess) {
        cleanup_all();
        if (metrics) metrics->status_code = static_cast<int>(first_err);
        return -1;
    }

    float final_val = (reduce_op == 0) ? 0.0f : -1e30f;
    double max_exec_ms = 0.0;
    double max_comm_ms = 0.0;
    double max_dev_ms = 0.0;
    double min_dev_ms = 1e18;

    for (auto& ctx : contexts) {
        cudaSetDevice(ctx.dev_id);
        std::vector<float> h_blocks(ctx.blocks);
        cudaError_t cerr = cudaMemcpyAsync(
            h_blocks.data(), ctx.d_block_out,
            static_cast<size_t>(ctx.blocks) * sizeof(float),
            cudaMemcpyDeviceToHost, ctx.stream
        );
        if (cerr == cudaSuccess) cerr = cudaEventRecord(ctx.ev_stop, ctx.stream);
        if (cerr == cudaSuccess) cerr = cudaStreamSynchronize(ctx.stream);
        if (cerr != cudaSuccess) {
            first_err = cerr;
            break;
        }

        double dev_comm = elapsed_ms_between(ctx.ev_start, ctx.ev_h2d) + elapsed_ms_between(ctx.ev_kern, ctx.ev_stop);
        double dev_exec = elapsed_ms_between(ctx.ev_h2d, ctx.ev_kern);
        double dev_total = dev_comm + dev_exec;
        max_exec_ms = std::max(max_exec_ms, dev_exec);
        max_comm_ms = std::max(max_comm_ms, dev_comm);
        max_dev_ms  = std::max(max_dev_ms, dev_total);
        min_dev_ms  = std::min(min_dev_ms, dev_total);

        for (int i = 0; i < ctx.blocks; ++i) {
            if (reduce_op == 0) final_val += h_blocks[i];
            else if (h_blocks[i] > final_val) final_val = h_blocks[i];
        }
    }

    cleanup_all();

    if (first_err != cudaSuccess) {
        if (metrics) metrics->status_code = static_cast<int>(first_err);
        return -1;
    }

    *output = final_val;

    auto wall_end = std::chrono::high_resolution_clock::now();
    double wall_ms = std::chrono::duration<double, std::milli>(wall_end - wall_start).count();
    if (wall_ms <= 0.0) wall_ms = 1e-4;
    if (min_dev_ms > max_dev_ms) min_dev_ms = max_dev_ms;

    if (metrics) {
        metrics->total_wall_time_ms = wall_ms;
        metrics->t_exec_ms = max_exec_ms;
        metrics->t_comm_ms = max_comm_ms;
        metrics->t_idle_ms = (contexts.size() > 1) ? std::max(0.0, max_dev_ms - min_dev_ms) : 0.0;
        metrics->peak_vram_mb = peak_vram_bytes / (1024.0 * 1024.0);
        metrics->checksum = static_cast<uint64_t>(final_val);
        metrics->status_code = 0;
    }

    return 0;
}

int CudaBackend::execute_batched_infer(
    const float* input,
    const float* weights,
    const float* bias,
    float* output,
    int64_t batch_size,
    int64_t in_dim,
    int64_t out_dim,
    const TaskConfig* config,
    TelemetryMetrics* metrics
) {
    if (!input || !weights || !output || batch_size <= 0 || in_dim <= 0 || out_dim <= 0) {
        if (metrics) metrics->status_code = -1;
        return -1;
    }
    if (device_count_ <= 0) {
        int cnt = 0;
        if (init_devices(&cnt) != 0 || cnt <= 0) {
            if (metrics) metrics->status_code = -1;
            return -1;
        }
    }

    auto wall_start = std::chrono::high_resolution_clock::now();
    int total_slices = (config && config->num_devices > 0) ? std::min(config->num_devices, GPUHIVE_MAX_DEVICES) : 1;

    struct ChunkTimer {
        cudaEvent_t ev_start = nullptr;
        cudaEvent_t ev_h2d = nullptr;
        cudaEvent_t ev_kern = nullptr;
        cudaEvent_t ev_stop = nullptr;
    };

    struct InferContext {
        int dev_id = 0;
        int64_t b_offset = 0;
        int64_t b_count = 0;
        float *d_in = nullptr, *d_w = nullptr, *d_b = nullptr, *d_out = nullptr;
        std::vector<cudaStream_t> streams;
        cudaEvent_t ev_w_start = nullptr;
        cudaEvent_t ev_w_ready = nullptr;
        std::vector<ChunkTimer> chunks;
    };

    std::vector<InferContext> contexts;
    contexts.reserve(total_slices);
    cudaError_t first_err = cudaSuccess;

    auto cleanup_all = [&]() {
        for (auto& ctx : contexts) {
            cudaSetDevice(ctx.dev_id);
            for (auto& s : ctx.streams) {
                if (s) cudaStreamSynchronize(s);
            }
            if (ctx.d_in) cudaFree(ctx.d_in);
            if (ctx.d_w) cudaFree(ctx.d_w);
            if (ctx.d_b) cudaFree(ctx.d_b);
            if (ctx.d_out) cudaFree(ctx.d_out);
            if (ctx.ev_w_start) cudaEventDestroy(ctx.ev_w_start);
            if (ctx.ev_w_ready) cudaEventDestroy(ctx.ev_w_ready);
            for (auto& ch : ctx.chunks) {
                if (ch.ev_start) cudaEventDestroy(ch.ev_start);
                if (ch.ev_h2d) cudaEventDestroy(ch.ev_h2d);
                if (ch.ev_kern) cudaEventDestroy(ch.ev_kern);
                if (ch.ev_stop) cudaEventDestroy(ch.ev_stop);
            }
            for (auto& s : ctx.streams) {
                if (s) cudaStreamDestroy(s);
            }
        }
    };

    double peak_vram_bytes = 0.0;

    for (int d = 0; d < total_slices && first_err == cudaSuccess; ++d) {
        int req_dev = config ? config->devices[d].device_id : d;
        int dev_id = (device_count_ > 0) ? (req_dev % device_count_) : 0;
        if (dev_id < 0) dev_id = 0;
        int64_t b_offset = config ? config->devices[d].row_offset : 0;
        int64_t b_count  = config ? config->devices[d].num_rows : batch_size;
        if (b_count <= 0 || b_offset < 0 || b_offset + b_count > batch_size) continue;

        first_err = cudaSetDevice(dev_id);
        if (first_err != cudaSuccess) break;

        contexts.emplace_back();
        InferContext& ctx = contexts.back();
        ctx.dev_id = dev_id;
        ctx.b_offset = b_offset;
        ctx.b_count = b_count;

        int num_chunks = clamp_chunks(config, b_count);
        int num_streams = std::min(num_chunks, 4);
        ctx.streams.resize(num_streams, nullptr);
        for (int s = 0; s < num_streams; ++s) {
            first_err = cudaStreamCreate(&ctx.streams[s]);
            if (first_err != cudaSuccess) break;
        }
        if (first_err != cudaSuccess) break;

        size_t bytes_in  = static_cast<size_t>(b_count) * static_cast<size_t>(in_dim) * sizeof(float);
        size_t bytes_w   = static_cast<size_t>(in_dim) * static_cast<size_t>(out_dim) * sizeof(float);
        size_t bytes_b   = bias ? static_cast<size_t>(out_dim) * sizeof(float) : 0;
        size_t bytes_out = static_cast<size_t>(b_count) * static_cast<size_t>(out_dim) * sizeof(float);
        peak_vram_bytes += static_cast<double>(bytes_in + bytes_w + bytes_b + bytes_out);

        first_err = cudaMalloc(&ctx.d_in, bytes_in);
        if (first_err == cudaSuccess) first_err = cudaMalloc(&ctx.d_w, bytes_w);
        if (first_err == cudaSuccess && bias) first_err = cudaMalloc(&ctx.d_b, bytes_b);
        if (first_err == cudaSuccess) first_err = cudaMalloc(&ctx.d_out, bytes_out);
        if (first_err == cudaSuccess) first_err = cudaEventCreate(&ctx.ev_w_start);
        if (first_err == cudaSuccess) first_err = cudaEventCreate(&ctx.ev_w_ready);
        if (first_err != cudaSuccess) break;

        first_err = cudaEventRecord(ctx.ev_w_start, ctx.streams[0]);
        if (first_err == cudaSuccess) {
            first_err = cudaMemcpyAsync(ctx.d_w, weights, bytes_w, cudaMemcpyHostToDevice, ctx.streams[0]);
        }
        if (first_err == cudaSuccess && bias) {
            first_err = cudaMemcpyAsync(ctx.d_b, bias, bytes_b, cudaMemcpyHostToDevice, ctx.streams[0]);
        }
        if (first_err == cudaSuccess) {
            first_err = cudaEventRecord(ctx.ev_w_ready, ctx.streams[0]);
        }
        if (first_err != cudaSuccess) break;

        ctx.chunks.resize(num_chunks);
        int64_t base_b = b_count / num_chunks;
        int64_t rem_b  = b_count % num_chunks;
        int64_t local_b = 0;

        for (int c = 0; c < num_chunks && first_err == cudaSuccess; ++c) {
            int64_t c_b = base_b + (c < rem_b ? 1 : 0);
            if (c_b <= 0) continue;
            cudaStream_t st = ctx.streams[c % num_streams];
            ChunkTimer& ct = ctx.chunks[c];

            first_err = cudaEventCreate(&ct.ev_start);
            if (first_err == cudaSuccess) first_err = cudaEventCreate(&ct.ev_h2d);
            if (first_err == cudaSuccess) first_err = cudaEventCreate(&ct.ev_kern);
            if (first_err == cudaSuccess) first_err = cudaEventCreate(&ct.ev_stop);
            if (first_err != cudaSuccess) break;

            if (c % num_streams != 0) {
                first_err = cudaStreamWaitEvent(st, ctx.ev_w_ready, 0);
                if (first_err != cudaSuccess) break;
            }

            first_err = cudaEventRecord(ct.ev_start, st);
            if (first_err == cudaSuccess) {
                first_err = cudaMemcpyAsync(
                    ctx.d_in + local_b * in_dim,
                    input + (b_offset + local_b) * in_dim,
                    static_cast<size_t>(c_b) * static_cast<size_t>(in_dim) * sizeof(float),
                    cudaMemcpyHostToDevice, st
                );
            }
            if (first_err == cudaSuccess) first_err = cudaEventRecord(ct.ev_h2d, st);
            if (first_err != cudaSuccess) break;

            dim3 block(16, 16);
            dim3 grid(static_cast<unsigned>((out_dim + 15) / 16), static_cast<unsigned>((c_b + 15) / 16));
            batched_infer_kernel<<<grid, block, 0, st>>>(
                ctx.d_in + local_b * in_dim, ctx.d_w, ctx.d_b, ctx.d_out + local_b * out_dim,
                0, c_b, in_dim, out_dim
            );
            first_err = cudaGetLastError();
            if (first_err == cudaSuccess) first_err = cudaEventRecord(ct.ev_kern, st);
            if (first_err == cudaSuccess) {
                first_err = cudaMemcpyAsync(
                    output + (b_offset + local_b) * out_dim,
                    ctx.d_out + local_b * out_dim,
                    static_cast<size_t>(c_b) * static_cast<size_t>(out_dim) * sizeof(float),
                    cudaMemcpyDeviceToHost, st
                );
            }
            if (first_err == cudaSuccess) first_err = cudaEventRecord(ct.ev_stop, st);
            local_b += c_b;
        }
    }

    if (first_err != cudaSuccess) {
        cleanup_all();
        if (metrics) metrics->status_code = static_cast<int>(first_err);
        return -1;
    }

    double max_exec_ms = 0.0;
    double max_comm_ms = 0.0;
    double max_dev_ms = 0.0;
    double min_dev_ms = 1e18;

    for (auto& ctx : contexts) {
        cudaSetDevice(ctx.dev_id);
        for (auto& s : ctx.streams) {
            cudaError_t serr = cudaStreamSynchronize(s);
            if (serr != cudaSuccess && first_err == cudaSuccess) first_err = serr;
        }
        if (first_err != cudaSuccess) continue;

        double dev_comm = elapsed_ms_between(ctx.ev_w_start, ctx.ev_w_ready);
        double dev_exec = 0.0;
        for (auto& ch : ctx.chunks) {
            if (!ch.ev_start) continue;
            dev_comm += elapsed_ms_between(ch.ev_start, ch.ev_h2d);
            dev_exec += elapsed_ms_between(ch.ev_h2d, ch.ev_kern);
            dev_comm += elapsed_ms_between(ch.ev_kern, ch.ev_stop);
        }
        double dev_total = dev_comm + dev_exec;
        max_exec_ms = std::max(max_exec_ms, dev_exec);
        max_comm_ms = std::max(max_comm_ms, dev_comm);
        max_dev_ms  = std::max(max_dev_ms, dev_total);
        min_dev_ms  = std::min(min_dev_ms, dev_total);
    }

    cleanup_all();

    if (first_err != cudaSuccess) {
        if (metrics) metrics->status_code = static_cast<int>(first_err);
        return -1;
    }

    auto wall_end = std::chrono::high_resolution_clock::now();
    double wall_ms = std::chrono::duration<double, std::milli>(wall_end - wall_start).count();
    if (wall_ms <= 0.0) wall_ms = 1e-4;
    if (min_dev_ms > max_dev_ms) min_dev_ms = max_dev_ms;

    if (metrics) {
        metrics->total_wall_time_ms = wall_ms;
        metrics->t_exec_ms = max_exec_ms;
        metrics->t_comm_ms = max_comm_ms;
        metrics->t_idle_ms = (contexts.size() > 1) ? std::max(0.0, max_dev_ms - min_dev_ms) : 0.0;
        metrics->peak_vram_mb = peak_vram_bytes / (1024.0 * 1024.0);
        metrics->checksum = static_cast<uint64_t>(output[0] * 1000.0f) ^ static_cast<uint64_t>(output[batch_size * out_dim - 1] * 1000.0f);
        metrics->status_code = 0;
    }

    return 0;
}

} // namespace gpuhive

#endif // USE_CUDA
