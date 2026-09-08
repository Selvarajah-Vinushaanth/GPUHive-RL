#ifndef GPUHIVE_CPU_BACKEND_H
#define GPUHIVE_CPU_BACKEND_H

#include "gpuhive_exec.h"
#include <vector>
#include <chrono>

namespace gpuhive {

class CpuBackend {
public:
    static CpuBackend& instance();

    int init_devices(int* detected_count);
    
    int execute_matmul(
        const float* A,
        const float* B,
        float* C,
        int64_t M,
        int64_t N,
        int64_t K,
        const TaskConfig* config,
        TelemetryMetrics* metrics
    );

    int execute_conv2d(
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
    );

    int execute_stencil(
        const float* input,
        float* output,
        int64_t dim_x,
        int64_t dim_y,
        int64_t iterations,
        const TaskConfig* config,
        TelemetryMetrics* metrics
    );

    int execute_reduce(
        const float* input,
        float* output,
        int64_t total_elements,
        int reduce_op,
        const TaskConfig* config,
        TelemetryMetrics* metrics
    );

    int execute_batched_infer(
        const float* input,
        const float* weights,
        const float* bias,
        float* output,
        int64_t batch_size,
        int64_t in_dim,
        int64_t out_dim,
        const TaskConfig* config,
        TelemetryMetrics* metrics
    );

    void cleanup();

private:
    CpuBackend();
    ~CpuBackend();
    int simulated_device_count_;
};

} // namespace gpuhive

#endif // GPUHIVE_CPU_BACKEND_H
