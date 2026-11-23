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
#include <vector>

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
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0) {
        if (metrics) metrics->status_code = -1;
        return -1;
    }
    auto t_start = std::chrono::high_resolution_clock::now();

    int num_devs = (config && config->num_devices > 0) ? std::min(config->num_devices, GPUHIVE_MAX_DEVICES) : 1;
    std::vector<std::future<double>> workers;
    workers.reserve(num_devs);

    double total_comm_ms = 0.0;
    int chunk_size = (config && config->chunk_size > 0) ? config->chunk_size : 1;

    for (int d = 0; d < num_devs; ++d) {
        int64_t r_offset = config ? config->devices[d].row_offset : 0;
        int64_t r_rows   = config ? config->devices[d].num_rows : M;
        if (r_rows <= 0) continue;

        double input_mb = (r_rows * K + K * N) * sizeof(float) / (1024.0 * 1024.0);
        double output_mb = (r_rows * N) * sizeof(float) / (1024.0 * 1024.0);
        double comm_ms = (input_mb + output_mb) / 16.0; // modeled 16 GB/s PCIe for CPU sim
        if (chunk_size > 1 && num_devs > 1) {
            comm_ms *= 0.35;
        }
        total_comm_ms = std::max(total_comm_ms, comm_ms);

        workers.push_back(std::async(std::launch::async, [=]() -> double {
            auto w_start = std::chrono::high_resolution_clock::now();
            int64_t processed = 0;
            int64_t step = (chunk_size > 1) ? std::max<int64_t>(1, r_rows / chunk_size) : r_rows;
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
    double min_exec_ms = 1e18;
    for (auto& fut : workers) {
        double w_time = fut.get();
        max_exec_ms = std::max(max_exec_ms, w_time);
        min_exec_ms = std::min(min_exec_ms, w_time);
    }
    if (min_exec_ms > max_exec_ms) min_exec_ms = max_exec_ms;

    auto t_end = std::chrono::high_resolution_clock::now();
    double wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

    if (metrics) {
        metrics->total_wall_time_ms = wall_ms + total_comm_ms;
        metrics->t_exec_ms = max_exec_ms;
        metrics->t_comm_ms = total_comm_ms;
        metrics->t_idle_ms = (workers.size() > 1) ? std::max(0.0, max_exec_ms - min_exec_ms) : 0.0;
        metrics->peak_vram_mb = ((M * K + K * N + M * N) * sizeof(float)) / (1024.0 * 1024.0);
        metrics->checksum = static_cast<uint64_t>(C[0] * 1000.0f) ^ static_cast<uint64_t>(C[M * N - 1] * 1000.0f);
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
    int64_t out_h = in_h - k_h + 1;
    int64_t out_w = in_w - k_w + 1;
    if (!input || !filter || !output || batch <= 0 || out_h <= 0 || out_w <= 0) {
        if (metrics) metrics->status_code = -1;
        return -1;
    }
    auto t_start = std::chrono::high_resolution_clock::now();
    int num_devs = (config && config->num_devices > 0) ? std::min(config->num_devices, GPUHIVE_MAX_DEVICES) : 1;
    std::vector<std::future<double>> workers;
    workers.reserve(num_devs);

    double total_comm_ms = 0.0;
    int64_t filter_elems = k_h * k_w * in_c * out_c;

    for (int d = 0; d < num_devs; ++d) {
        int64_t b_offset = config ? config->devices[d].row_offset : 0;
        int64_t b_count  = config ? config->devices[d].num_rows : batch;
        if (b_count <= 0) continue;

        double bytes_mb = ((b_count * in_h * in_w * in_c + filter_elems + b_count * out_h * out_w * out_c) * sizeof(float)) / (1024.0 * 1024.0);
        total_comm_ms = std::max(total_comm_ms, bytes_mb / 16.0);

        workers.push_back(std::async(std::launch::async, [=]() -> double {
            auto w_start = std::chrono::high_resolution_clock::now();
            cpu_conv2d_partition(input, filter, output, b_offset, b_count, batch, in_h, in_w, in_c, out_c, k_h, k_w);
            auto w_end = std::chrono::high_resolution_clock::now();
            return std::chrono::duration<double, std::milli>(w_end - w_start).count();
        }));
    }

    double max_exec_ms = 0.0;
    double min_exec_ms = 1e18;
    for (auto& fut : workers) {
        double w_time = fut.get();
        max_exec_ms = std::max(max_exec_ms, w_time);
        min_exec_ms = std::min(min_exec_ms, w_time);
    }
    if (min_exec_ms > max_exec_ms) min_exec_ms = max_exec_ms;

    auto t_end = std::chrono::high_resolution_clock::now();
    double wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

    if (metrics) {
        int64_t total_out = batch * out_h * out_w * out_c;
        metrics->total_wall_time_ms = wall_ms;
        metrics->t_exec_ms = max_exec_ms;
        metrics->t_comm_ms = total_comm_ms;
        metrics->t_idle_ms = (workers.size() > 1) ? std::max(0.0, max_exec_ms - min_exec_ms) : 0.0;
        metrics->peak_vram_mb = ((batch * in_h * in_w * in_c + filter_elems + total_out) * sizeof(float)) / (1024.0 * 1024.0);
        metrics->checksum = static_cast<uint64_t>(output[0] * 1000.0f) ^ static_cast<uint64_t>(output[total_out - 1] * 1000.0f);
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
    if (!input || !output || dim_x <= 0 || dim_y <= 0) {
        if (metrics) metrics->status_code = -1;
        return -1;
    }
    if (iterations <= 0) iterations = 1;

    auto t_start = std::chrono::high_resolution_clock::now();
    int num_devs = (config && config->num_devices > 0) ? std::min(config->num_devices, GPUHIVE_MAX_DEVICES) : 1;
    int64_t total_elems = dim_x * dim_y;

    // Ping-pong staging buffer when iterations > 1 so every iteration reads the
    // full synchronized output of the previous iteration across all slices.
    std::vector<float> scratch;
    if (iterations > 1) {
        scratch.resize(static_cast<size_t>(total_elems));
    }

    double total_max_exec_ms = 0.0;
    double total_idle_ms = 0.0;

    for (int64_t it = 0; it < iterations; ++it) {
        const float* cur_in = nullptr;
        float* cur_out = nullptr;
        if (iterations == 1) {
            cur_in = input;
            cur_out = output;
        } else if (it == 0) {
            cur_in = input;
            cur_out = (iterations % 2 == 1) ? output : scratch.data();
        } else {
            bool write_to_output = ((iterations - 1 - it) % 2 == 0);
            cur_out = write_to_output ? output : scratch.data();
            cur_in  = write_to_output ? scratch.data() : output;
        }

        std::vector<std::future<double>> workers;
        workers.reserve(num_devs);
        for (int d = 0; d < num_devs; ++d) {
            int64_t r_offset = config ? config->devices[d].row_offset : 0;
            int64_t r_rows   = config ? config->devices[d].num_rows : dim_y;
            if (r_rows <= 0) continue;

            workers.push_back(std::async(std::launch::async, [=]() -> double {
                auto w_start = std::chrono::high_resolution_clock::now();
                cpu_stencil_partition(cur_in, cur_out, r_offset, r_rows, dim_x, dim_y);
                auto w_end = std::chrono::high_resolution_clock::now();
                return std::chrono::duration<double, std::milli>(w_end - w_start).count();
            }));
        }

        double iter_max = 0.0;
        double iter_min = 1e18;
        for (auto& fut : workers) {
            double w_time = fut.get();
            iter_max = std::max(iter_max, w_time);
            iter_min = std::min(iter_min, w_time);
        }
        if (iter_min > iter_max) iter_min = iter_max;
        total_max_exec_ms += iter_max;
        if (workers.size() > 1) {
            total_idle_ms += std::max(0.0, iter_max - iter_min);
        }
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    double wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

    double comm_mb = (total_elems * 2.0 * sizeof(float) + (num_devs > 1 ? (iterations - 1) * 2.0 * num_devs * dim_x * sizeof(float) : 0.0)) / (1024.0 * 1024.0);
    double total_comm_ms = comm_mb / 16.0;

    if (metrics) {
        metrics->total_wall_time_ms = wall_ms;
        metrics->t_exec_ms = total_max_exec_ms;
        metrics->t_comm_ms = total_comm_ms;
        metrics->t_idle_ms = total_idle_ms;
        metrics->peak_vram_mb = (dim_x * dim_y * sizeof(float) * 2) / (1024.0 * 1024.0);
        metrics->checksum = static_cast<uint64_t>(output[0] * 1000.0f) ^ static_cast<uint64_t>(output[total_elems - 1] * 1000.0f);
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
    if (total_elements <= 0) {
        if (output) *output = 0.0f;
        return 0;
    }
    if (!input || !output) {
        if (metrics) metrics->status_code = -1;
        return -1;
    }

    auto t_start = std::chrono::high_resolution_clock::now();
    int num_devs = (config && config->num_devices > 0) ? std::min(config->num_devices, GPUHIVE_MAX_DEVICES) : 1;

    bool has_explicit_partition = false;
    if (config && config->num_devices > 0) {
        int64_t sum_rows = 0;
        for (int d = 0; d < num_devs; ++d) {
            if (config->devices[d].num_rows > 0) sum_rows += config->devices[d].num_rows;
        }
        has_explicit_partition = (sum_rows == total_elements);
    }

    struct ReduceRes {
        float val;
        double exec_ms;
    };
    std::vector<std::future<ReduceRes>> workers;
    workers.reserve(num_devs);

    int64_t chunk_len = total_elements / num_devs;
    for (int d = 0; d < num_devs; ++d) {
        int64_t offset = has_explicit_partition ? config->devices[d].row_offset : (d * chunk_len);
        int64_t len = has_explicit_partition
            ? config->devices[d].num_rows
            : ((d == num_devs - 1) ? (total_elements - offset) : chunk_len);
        if (len <= 0) continue;

        workers.push_back(std::async(std::launch::async, [=]() -> ReduceRes {
            auto w_start = std::chrono::high_resolution_clock::now();
            float v = cpu_reduce_partition(input, offset, len, reduce_op);
            auto w_end = std::chrono::high_resolution_clock::now();
            double ms = std::chrono::duration<double, std::milli>(w_end - w_start).count();
            return {v, ms};
        }));
    }

    float final_val = (reduce_op == 0) ? 0.0f : -1e30f;
    double max_exec_ms = 0.0;
    double min_exec_ms = 1e18;
    for (auto& fut : workers) {
        ReduceRes part = fut.get();
        if (reduce_op == 0) final_val += part.val;
        else if (part.val > final_val) final_val = part.val;
        max_exec_ms = std::max(max_exec_ms, part.exec_ms);
        min_exec_ms = std::min(min_exec_ms, part.exec_ms);
    }
    if (min_exec_ms > max_exec_ms) min_exec_ms = max_exec_ms;
    *output = final_val;

    auto t_end = std::chrono::high_resolution_clock::now();
    double wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    double comm_ms = ((total_elements * sizeof(float)) / (1024.0 * 1024.0)) / 16.0;

    if (metrics) {
        metrics->total_wall_time_ms = wall_ms;
        metrics->t_exec_ms = max_exec_ms;
        metrics->t_comm_ms = comm_ms;
        metrics->t_idle_ms = (workers.size() > 1) ? std::max(0.0, max_exec_ms - min_exec_ms) : 0.0;
        metrics->peak_vram_mb = (total_elements * sizeof(float)) / (1024.0 * 1024.0);
        metrics->checksum = static_cast<uint64_t>(final_val);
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
    if (!input || !weights || !output || batch_size <= 0 || in_dim <= 0 || out_dim <= 0) {
        if (metrics) metrics->status_code = -1;
        return -1;
    }
    auto t_start = std::chrono::high_resolution_clock::now();
    int num_devs = (config && config->num_devices > 0) ? std::min(config->num_devices, GPUHIVE_MAX_DEVICES) : 1;
    std::vector<std::future<double>> workers;
    workers.reserve(num_devs);

    double total_comm_ms = 0.0;
    for (int d = 0; d < num_devs; ++d) {
        int64_t b_offset = config ? config->devices[d].row_offset : 0;
        int64_t b_count  = config ? config->devices[d].num_rows : batch_size;
        if (b_count <= 0) continue;

        double bytes_mb = ((b_count * (in_dim + out_dim) + in_dim * out_dim) * sizeof(float)) / (1024.0 * 1024.0);
        total_comm_ms = std::max(total_comm_ms, bytes_mb / 16.0);

        workers.push_back(std::async(std::launch::async, [=]() -> double {
            auto w_start = std::chrono::high_resolution_clock::now();
            cpu_batched_infer_partition(input, weights, bias, output, b_offset, b_count, in_dim, out_dim);
            auto w_end = std::chrono::high_resolution_clock::now();
            return std::chrono::duration<double, std::milli>(w_end - w_start).count();
        }));
    }

    double max_exec_ms = 0.0;
    double min_exec_ms = 1e18;
    for (auto& fut : workers) {
        double w_time = fut.get();
        max_exec_ms = std::max(max_exec_ms, w_time);
        min_exec_ms = std::min(min_exec_ms, w_time);
    }
    if (min_exec_ms > max_exec_ms) min_exec_ms = max_exec_ms;

    auto t_end = std::chrono::high_resolution_clock::now();
    double wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

    if (metrics) {
        metrics->total_wall_time_ms = wall_ms;
        metrics->t_exec_ms = max_exec_ms;
        metrics->t_comm_ms = total_comm_ms;
        metrics->t_idle_ms = (workers.size() > 1) ? std::max(0.0, max_exec_ms - min_exec_ms) : 0.0;
        metrics->peak_vram_mb = ((batch_size * (in_dim + out_dim) + in_dim * out_dim) * sizeof(float)) / (1024.0 * 1024.0);
        metrics->checksum = static_cast<uint64_t>(output[0] * 1000.0f) ^ static_cast<uint64_t>(output[batch_size * out_dim - 1] * 1000.0f);
        metrics->status_code = 0;
    }
    return 0;
}

} // namespace gpuhive
