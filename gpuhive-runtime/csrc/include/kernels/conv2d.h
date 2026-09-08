#ifndef GPUHIVE_KERNEL_CONV2D_H
#define GPUHIVE_KERNEL_CONV2D_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void cpu_conv2d_partition(
    const float* input,
    const float* filter,
    float* output,
    int64_t batch_start,
    int64_t num_batches,
    int64_t batch,
    int64_t in_h,
    int64_t in_w,
    int64_t in_c,
    int64_t out_c,
    int64_t k_h,
    int64_t k_w
);

#ifdef __cplusplus
}
#endif

#endif // GPUHIVE_KERNEL_CONV2D_H
