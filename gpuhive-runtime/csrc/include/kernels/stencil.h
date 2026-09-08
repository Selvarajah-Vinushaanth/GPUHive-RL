#ifndef GPUHIVE_KERNEL_STENCIL_H
#define GPUHIVE_KERNEL_STENCIL_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void cpu_stencil_partition(
    const float* input,
    float* output,
    int64_t row_start,
    int64_t num_rows,
    int64_t dim_x,
    int64_t dim_y
);

#ifdef __cplusplus
}
#endif

#endif // GPUHIVE_KERNEL_STENCIL_H
