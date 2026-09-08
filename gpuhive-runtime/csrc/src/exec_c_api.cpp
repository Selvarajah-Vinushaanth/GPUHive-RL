#include "gpuhive_exec.h"
#include "cpu_backend.h"
#include "cuda_backend.h"
#include <iostream>

static bool g_use_cuda = false;

extern "C" {

int gpuhive_init_devices(int* detected_count) {
#ifdef USE_CUDA
    int count = 0;
    int rc = gpuhive::CudaBackend::instance().init_devices(&count);
    if (rc == 0 && count > 0) {
        g_use_cuda = true;
        if (detected_count) *detected_count = count;
        return 0;
    }
#endif
    g_use_cuda = false;
    return gpuhive::CpuBackend::instance().init_devices(detected_count);
}

const char* gpuhive_get_backend_name(void) {
#ifdef USE_CUDA
    if (g_use_cuda) {
        return "CUDA_NCCL_NATIVE";
    }
#endif
    return "CPU_STREAM_SIMULATOR";
}

int gpuhive_execute_matmul(
    const float* A,
    const float* B,
    float* C,
    int64_t M,
    int64_t N,
    int64_t K,
    const TaskConfig* config,
    TelemetryMetrics* metrics
) {
#ifdef USE_CUDA
    if (g_use_cuda) {
        return gpuhive::CudaBackend::instance().execute_matmul(A, B, C, M, N, K, config, metrics);
    }
#endif
    return gpuhive::CpuBackend::instance().execute_matmul(A, B, C, M, N, K, config, metrics);
}

int gpuhive_execute_conv2d(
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
#ifdef USE_CUDA
    if (g_use_cuda) {
        return gpuhive::CudaBackend::instance().execute_conv2d(input, filter, output, batch, in_h, in_w, in_c, out_c, k_h, k_w, config, metrics);
    }
#endif
    return gpuhive::CpuBackend::instance().execute_conv2d(input, filter, output, batch, in_h, in_w, in_c, out_c, k_h, k_w, config, metrics);
}

int gpuhive_execute_stencil(
    const float* input,
    float* output,
    int64_t dim_x,
    int64_t dim_y,
    int64_t iterations,
    const TaskConfig* config,
    TelemetryMetrics* metrics
) {
#ifdef USE_CUDA
    if (g_use_cuda) {
        return gpuhive::CudaBackend::instance().execute_stencil(input, output, dim_x, dim_y, iterations, config, metrics);
    }
#endif
    return gpuhive::CpuBackend::instance().execute_stencil(input, output, dim_x, dim_y, iterations, config, metrics);
}

int gpuhive_execute_reduce(
    const float* input,
    float* output,
    int64_t total_elements,
    int reduce_op,
    const TaskConfig* config,
    TelemetryMetrics* metrics
) {
#ifdef USE_CUDA
    if (g_use_cuda) {
        return gpuhive::CudaBackend::instance().execute_reduce(input, output, total_elements, reduce_op, config, metrics);
    }
#endif
    return gpuhive::CpuBackend::instance().execute_reduce(input, output, total_elements, reduce_op, config, metrics);
}

int gpuhive_execute_batched_infer(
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
#ifdef USE_CUDA
    if (g_use_cuda) {
        return gpuhive::CudaBackend::instance().execute_batched_infer(input, weights, bias, output, batch_size, in_dim, out_dim, config, metrics);
    }
#endif
    return gpuhive::CpuBackend::instance().execute_batched_infer(input, weights, bias, output, batch_size, in_dim, out_dim, config, metrics);
}

int gpuhive_cleanup(void) {
#ifdef USE_CUDA
    if (g_use_cuda) {
        gpuhive::CudaBackend::instance().cleanup();
    }
#endif
    gpuhive::CpuBackend::instance().cleanup();
    return 0;
}

} // extern "C"
