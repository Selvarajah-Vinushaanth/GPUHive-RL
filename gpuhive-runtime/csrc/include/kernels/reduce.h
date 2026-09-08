#ifndef GPUHIVE_KERNEL_REDUCE_H
#define GPUHIVE_KERNEL_REDUCE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

float cpu_reduce_partition(
    const float* input,
    int64_t offset,
    int64_t length,
    int reduce_op
);

#ifdef __cplusplus
}
#endif

#endif // GPUHIVE_KERNEL_REDUCE_H
