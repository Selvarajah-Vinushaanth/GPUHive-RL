#ifndef GPUHIVE_KERNEL_BATCHED_INFER_H
#define GPUHIVE_KERNEL_BATCHED_INFER_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void cpu_batched_infer_partition(
    const float* input,
    const float* weights,
    const float* bias,
    float* output,
    int64_t batch_start,
    int64_t num_batches,
    int64_t in_dim,
    int64_t out_dim
);

#ifdef __cplusplus
}
#endif

#endif // GPUHIVE_KERNEL_BATCHED_INFER_H
