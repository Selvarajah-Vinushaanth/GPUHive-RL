#include "kernels/matmul.h"
#include "kernels/conv2d.h"
#include "kernels/stencil.h"
#include "kernels/reduce.h"
#include "kernels/batched_infer.h"
#include <algorithm>
#include <cmath>

void cpu_matmul_partition(
    const float* A,
    const float* B,
    float* C,
    int64_t row_start,
    int64_t num_rows,
    int64_t M,
    int64_t N,
    int64_t K
) {
    for (int64_t i = row_start; i < row_start + num_rows; ++i) {
        for (int64_t j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int64_t k = 0; k < K; ++k) {
                sum += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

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
) {
    int64_t out_h = in_h - k_h + 1;
    int64_t out_w = in_w - k_w + 1;
    if (out_h <= 0 || out_w <= 0) return;

    for (int64_t b = batch_start; b < batch_start + num_batches; ++b) {
        for (int64_t oc = 0; oc < out_c; ++oc) {
            for (int64_t oh = 0; oh < out_h; ++oh) {
                for (int64_t ow = 0; ow < out_w; ++ow) {
                    float sum = 0.0f;
                    for (int64_t ic = 0; ic < in_c; ++ic) {
                        for (int64_t kh = 0; kh < k_h; ++kh) {
                            for (int64_t kw = 0; kw < k_w; ++kw) {
                                int64_t in_idx = ((b * in_h + (oh + kh)) * in_w + (ow + kw)) * in_c + ic;
                                int64_t f_idx = ((kh * k_w + kw) * in_c + ic) * out_c + oc;
                                sum += input[in_idx] * filter[f_idx];
                            }
                        }
                    }
                    int64_t out_idx = ((b * out_h + oh) * out_w + ow) * out_c + oc;
                    output[out_idx] = sum;
                }
            }
        }
    }
}

void cpu_stencil_partition(
    const float* input,
    float* output,
    int64_t row_start,
    int64_t num_rows,
    int64_t dim_x,
    int64_t dim_y
) {
    // 5-point 2D stencil
    int64_t r_end = row_start + num_rows;
    for (int64_t y = row_start; y < r_end; ++y) {
        for (int64_t x = 0; x < dim_x; ++x) {
            float center = input[y * dim_x + x];
            float top    = (y > 0) ? input[(y - 1) * dim_x + x] : center;
            float bottom = (y < dim_y - 1) ? input[(y + 1) * dim_x + x] : center;
            float left   = (x > 0) ? input[y * dim_x + (x - 1)] : center;
            float right  = (x < dim_x - 1) ? input[y * dim_x + (x + 1)] : center;
            output[y * dim_x + x] = 0.25f * (top + bottom + left + right) - center * 0.1f;
        }
    }
}

float cpu_reduce_partition(
    const float* input,
    int64_t offset,
    int64_t length,
    int reduce_op
) {
    if (length <= 0) return 0.0f;
    float result = input[offset];
    for (int64_t i = 1; i < length; ++i) {
        float val = input[offset + i];
        if (reduce_op == 0) { // SUM
            result += val;
        } else if (reduce_op == 1) { // MAX
            if (val > result) result = val;
        }
    }
    return result;
}

void cpu_batched_infer_partition(
    const float* input,
    const float* weights,
    const float* bias,
    float* output,
    int64_t batch_start,
    int64_t num_batches,
    int64_t in_dim,
    int64_t out_dim
) {
    for (int64_t b = batch_start; b < batch_start + num_batches; ++b) {
        for (int64_t o = 0; o < out_dim; ++o) {
            float sum = bias ? bias[o] : 0.0f;
            for (int64_t i = 0; i < in_dim; ++i) {
                sum += input[b * in_dim + i] * weights[i * out_dim + o];
            }
            // ReLU activation
            output[b * out_dim + o] = (sum > 0.0f) ? sum : 0.0f;
        }
    }
}
