#ifndef GPUHIVE_KERNEL_MATMUL_H
#define GPUHIVE_KERNEL_MATMUL_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// CPU reference implementation for partition [row_start, row_start + num_rows)
void cpu_matmul_partition(
    const float* A,
    const float* B,
    float* C,
    int64_t row_start,
    int64_t num_rows,
    int64_t M,
    int64_t N,
    int64_t K
);

#ifdef __cplusplus
}
#endif

#endif // GPUHIVE_KERNEL_MATMUL_H
