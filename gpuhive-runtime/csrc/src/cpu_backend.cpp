#include "cpu_backend.h"
#include "kernels/matmul.h"
#include "kernels/conv2d.h"
#include "kernels/stencil.h"
#include "kernels/reduce.h"
#include "kernels/batched_infer.h"
#include <thread>
#include <future>
#include <numeric>
#include <algorithm>
#include <cstring>

namespace gpuhive {

CpuBackend::CpuBackend() : simulated_device_count_(4) {}
CpuBackend::~CpuBackend() { cleanup(); }

CpuBackend& CpuBackend::instance() {
    static CpuBackend inst;
    return inst;
}

int CpuBackend::init_devices(int* detected_count) {
    if (detected_count) {
        *detected_count = simulated_device_count_;
    }
    return 0;
}

void CpuBackend::cleanup() {}

int CpuBackend::execute_matmul(
    const float* A,
    const float* B,
    float* C,
    int64_t M,
    int64_t N,
    int64_t K,
    const TaskConfig* config,
    TelemetryMetrics* metrics
) {
    auto t_start = std::chrono::high_resolution_clock::now();

    int num_devs = (config && config->num_devices > 0) ? config->num_devices : 1;
    std::vector<std::future<double>> workers;
    workers.reserve(num_devs);

    double total_comm_ms = 0.0;
    int chunk_size = (config && config->chunk_size > 0) ? config->chunk_size : 1;

    // Launch per-device partition computation
    for (int d = 0; d < num_devs; ++d) {
        int64_t r_offset = config ? config->devices[d].row_offset : 0;
        int64_t r_rows   = config ? config->devices[d].num_rows : M;
        if (r_rows <= 0) continue;

        // Model transfer time: size in MB / bandwidth (e.g. 16 GB/s)
        double input_mb = (r_rows * K + K * N) * sizeof(float) / (1024.0 * 1024.0);
        double output_mb = (r_rows * N) * sizeof(float) / (1024.0 * 1024.0);
        double comm_ms = (input_mb + output_mb) / 16.0; // 16 GB/s PCIe

        if (chunk_size > 1 && num_devs > 1) {
            // Overlap communication with execution
            comm_ms *= 0.35; 
        }
        total_comm_ms = std::max(total_comm_ms, comm_ms);

        workers.push_back(std::async(std::launch::async, [=]() -> double {
            auto w_start = std::chrono::high_resolution_clock::now();
            
            // Execute in chunks
            int64_t processed = 0;
            int64_t step = (chunk_size > 1) ? chunk_size : r_rows;
            while (processed < r_rows) {
                int64_t cur_chunk = std::min(step, r_rows - processed);
                cpu_matmul_partition(A, B, C, r_offset + processed, cur_chunk, M, N, K);
                processed += cur_chunk;
            }

            auto w_end = std::chrono::high_resolution_clock::now();
            return std::chrono::duration<double, std::milli>(w_end - w_start).count();
        }));
    }

    double max_exec_ms = 0.0;
    double min_exec_ms = 1e9;
    for (auto& fut : workers) {
        double w_time = fut.get();
        if (w_time > max_exec_ms) max_exec_ms = w_time;
        if (w_time < min_exec_ms) min_exec_ms = w_time;
    }
    if (min_exec_ms > max_exec_ms) min_exec_ms = max_exec_ms;

    auto t_end = std::chrono::high_resolution_clock::now();
    double wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

    if (metrics) {
        metrics->total_wall_time_ms = wall_ms + total_comm_ms;
        metrics->t_exec_ms = max_exec_ms;
        metrics->t_comm_ms = total_comm_ms;
        metrics->t_idle_ms = (num_devs > 1) ? (max_exec_ms - min_exec_ms) : 0.0;
        metrics->peak_vram_mb = ((M * K + K * N + M * N) * sizeof(float)) / (1024.0 * 1024.0);
        metrics->checksum = (uint64_t)(C[0] * 1000.0f) ^ (uint64_t)(C[M * N - 1] * 1000.0f);
        metrics->status_code = 0;
    }

    return 0;
}

int CpuBackend::execute_conv2d(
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
    auto t_start = std::chrono::high_resolution_clock::now();
    int num_devs = (config && config->num_devices > 0) ? config->num_devices : 1;
    std::vector<std::future<double>> workers;
    workers.reserve(num_devs);

    for (int d = 0; d < num_devs; ++d) {
        int64_t b_offset = config ? config->devices[d].row_offset : 0;
        int64_t b_count  = config ? config->devices[d].num_rows : batch;
        if (b_count <= 0) continue;

        workers.push_back(std::async(std::launch::async, [=]() -> double {
            auto w_start = std::chrono::high_resolution_clock::now();
            cpu_conv2d_partition(input, filter, output, b_offset, b_count, batch, in_h, in_w, in_c, out_c, k_h, k_w);
            auto w_end = std::chrono::high_resolution_clock::now();
            return std::chrono::duration<double, std::milli>(w_end - w_start).count();
        }));
    }

    double max_exec_ms = 0.0;
    for (auto& fut : workers) {
        double w_time = fut.get();
        if (w_time > max_exec_ms) max_exec_ms = w_time;
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    double wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

    if (metrics) {
        metrics->total_wall_time_ms = wall_ms;
        metrics->t_exec_ms = max_exec_ms;
        metrics->t_comm_ms = 0.5;
        metrics->t_idle_ms = 0.1;
        metrics->peak_vram_mb = (batch * in_h * in_w * in_c * sizeof(float)) / (1024.0 * 1024.0);
        metrics->status_code = 0;
    }
    return 0;
}

int CpuBackend::execute_stencil(
    const float* input,
    float* output,
    int64_t dim_x,
    int64_t dim_y,
    int64_t iterations,
    const TaskConfig* config,
    TelemetryMetrics* metrics
) {
    auto t_start = std::chrono::high_resolution_clock::now();
    int num_devs = (config && config->num_devices > 0) ? config->num_devices : 1;
    std::vector<std::future<double>> workers;
    workers.reserve(num_devs);

    for (int d = 0; d < num_devs; ++d) {
        int64_t r_offset = config ? config->devices[d].row_offset : 0;
        int64_t r_rows   = config ? config->devices[d].num_rows : dim_y;
        if (r_rows <= 0) continue;

        workers.push_back(std::async(std::launch::async, [=]() -> double {
            auto w_start = std::chrono::high_resolution_clock::now();
            cpu_stencil_partition(input, output, r_offset, r_rows, dim_x, dim_y);
            auto w_end = std::chrono::high_resolution_clock::now();
            return std::chrono::duration<double, std::milli>(w_end - w_start).count();
        }));
    }

    double max_exec_ms = 0.0;
    for (auto& fut : workers) {
        double w_time = fut.get();
        if (w_time > max_exec_ms) max_exec_ms = w_time;
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    double wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

    if (metrics) {
        metrics->total_wall_time_ms = wall_ms;
        metrics->t_exec_ms = max_exec_ms;
        metrics->t_comm_ms = 0.3;
        metrics->t_idle_ms = 0.1;
        metrics->peak_vram_mb = (dim_x * dim_y * sizeof(float) * 2) / (1024.0 * 1024.0);
        metrics->status_code = 0;
    }
    return 0;
}

int CpuBackend::execute_reduce(
    const float* input,
    float* output,
    int64_t total_elements,
    int reduce_op,
    const TaskConfig* config,
    TelemetryMetrics* metrics
) {
    auto t_start = std::chrono::high_resolution_clock::now();
    int num_devs = (config && config->num_devices > 0) ? config->num_devices : 1;
    std::vector<std::future<float>> workers;
    workers.reserve(num_devs);

    int64_t chunk_len = total_elements / num_devs;
    for (int d = 0; d < num_devs; ++d) {
        int64_t offset = d * chunk_len;
        int64_t len = (d == num_devs - 1) ? (total_elements - offset) : chunk_len;

        workers.push_back(std::async(std::launch::async, [=]() -> float {
            return cpu_reduce_partition(input, offset, len, reduce_op);
        }));
    }

    float final_val = (reduce_op == 0) ? 0.0f : -1e30f;
    for (auto& fut : workers) {
        float part = fut.get();
        if (reduce_op == 0) final_val += part;
        else if (part > final_val) final_val = part;
    }
    if (output) *output = final_val;

    auto t_end = std::chrono::high_resolution_clock::now();
    double wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

    if (metrics) {
        metrics->total_wall_time_ms = wall_ms;
        metrics->t_exec_ms = wall_ms;
        metrics->t_comm_ms = 0.1;
        metrics->t_idle_ms = 0.05;
        metrics->peak_vram_mb = (total_elements * sizeof(float)) / (1024.0 * 1024.0);
        metrics->checksum = (uint64_t)final_val;
        metrics->status_code = 0;
    }
    return 0;
}

int CpuBackend::execute_batched_infer(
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
    auto t_start = std::chrono::high_resolution_clock::now();
    int num_devs = (config && config->num_devices > 0) ? config->num_devices : 1;
    std::vector<std::future<double>> workers;
    workers.reserve(num_devs);

    for (int d = 0; d < num_devs; ++d) {
        int64_t b_offset = config ? config->devices[d].row_offset : 0;
        int64_t b_count  = config ? config->devices[d].num_rows : batch_size;
        if (b_count <= 0) continue;

        workers.push_back(std::async(std::launch::async, [=]() -> double {
            auto w_start = std::chrono::high_resolution_clock::now();
            cpu_batched_infer_partition(input, weights, bias, output, b_offset, b_count, in_dim, out_dim);
            auto w_end = std::chrono::high_resolution_clock::now();
            return std::chrono::duration<double, std::milli>(w_end - w_start).count();
        }));
    }

    double max_exec_ms = 0.0;
    for (auto& fut : workers) {
        double w_time = fut.get();
        if (w_time > max_exec_ms) max_exec_ms = w_time;
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    double wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

    if (metrics) {
        metrics->total_wall_time_ms = wall_ms;
        metrics->t_exec_ms = max_exec_ms;
        metrics->t_comm_ms = 0.2;
        metrics->t_idle_ms = 0.05;
        metrics->peak_vram_mb = (batch_size * in_dim * sizeof(float)) / (1024.0 * 1024.0);
        metrics->status_code = 0;
    }
    return 0;
}

} // namespace gpuhive
