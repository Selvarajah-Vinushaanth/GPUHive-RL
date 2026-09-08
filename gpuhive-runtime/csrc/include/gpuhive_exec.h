#ifndef GPUHIVE_EXEC_H
#define GPUHIVE_EXEC_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GPUHIVE_MAX_DEVICES 8

typedef enum {
    KERNEL_MATMUL = 0,
    KERNEL_CONV2D = 1,
    KERNEL_STENCIL = 2,
    KERNEL_REDUCE = 3,
    KERNEL_BATCHED_INFER = 4
} KernelClassCode;

typedef enum {
    EXEC_MODE_SINGLE_GPU = 0,
    EXEC_MODE_DATA_PARALLEL = 1,
    EXEC_MODE_PIPELINE_PARALLEL = 2,
    EXEC_MODE_HYBRID_CHUNKED = 3
} ExecutionModeCode;

typedef enum {
    COMM_HOST_STAGED = 0,
    COMM_NVLINK_P2P = 1,
    COMM_NCCL_RING = 2,
    COMM_NONE = 3
} CommPathCode;

typedef struct {
    int device_id;
    double work_share;
    int64_t row_offset;
    int64_t num_rows;
    int stream_id;
} DevicePartition;

typedef struct {
    KernelClassCode kernel_class;
    ExecutionModeCode execution_mode;
    CommPathCode comm_path;
    int chunk_size;
    int num_devices;
    DevicePartition devices[GPUHIVE_MAX_DEVICES];
    char config_hash[65];
} TaskConfig;

typedef struct {
    double total_wall_time_ms;
    double t_exec_ms;
    double t_comm_ms;
    double t_idle_ms;
    double peak_vram_mb;
    uint64_t checksum;
    int status_code;
} TelemetryMetrics;

/* API Functions */
int gpuhive_init_devices(int* detected_count);
const char* gpuhive_get_backend_name(void);

int gpuhive_execute_matmul(
    const float* A,
    const float* B,
    float* C,
    int64_t M,
    int64_t N,
    int64_t K,
    const TaskConfig* config,
    TelemetryMetrics* metrics
);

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
);

int gpuhive_execute_stencil(
    const float* input,
    float* output,
    int64_t dim_x,
    int64_t dim_y,
    int64_t iterations,
    const TaskConfig* config,
    TelemetryMetrics* metrics
);

int gpuhive_execute_reduce(
    const float* input,
    float* output,
    int64_t total_elements,
    int reduce_op, // 0=sum, 1=max
    const TaskConfig* config,
    TelemetryMetrics* metrics
);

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
);

int gpuhive_cleanup(void);

#ifdef __cplusplus
}
#endif

#endif /* GPUHIVE_EXEC_H */
