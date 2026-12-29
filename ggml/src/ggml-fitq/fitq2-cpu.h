// OG-FITQ-2: CPU backend public entry points (runtime dispatched).
#ifndef FITQ2_CPU_H
#define FITQ2_CPU_H

#include "fitq2-codec.h"

#ifdef __cplusplus
extern "C" {
#endif

int fitq2_cpu_has_avx2(void);

// 16-row tiled unpack + INT8 dot for input-major [K/16, N/16, W] matrices.
// a: A8 activation [K] shared by all rows; out[r] = sum_k W[r,k] * (a[k]*amax/127).
void fitq2_cpu_gemv(const fitq2_code_type * c, const uint8_t * streams,
                    int N, int K, float unit, const float * s_row,
                    const int8_t * a, int32_t sum_a, float amax, float * out);
void fitq2_cpu_gemv_plain8(const uint8_t * u8, int N, int K, const float * s_row,
                           const int8_t * a, int32_t sum_a, float amax, float * out);

// Row-sliced entry points for multi-threaded C1 MoE execution & gate_up half-splitting.
void fitq2_cpu_gemv_slice(const fitq2_code_type * c, const uint8_t * streams,
                          int N_total, int K, int row_offset, int row_begin, int row_end,
                          float unit, const float * s_row_full,
                          const int8_t * a, int32_t sum_a, float amax, float * out_slice);

void fitq2_cpu_gemv_plain8_slice(const uint8_t * u8, int N_total, int K,
                                 int row_offset, int row_begin, int row_end,
                                 const float * s_row_full,
                                 const int8_t * a, int32_t sum_a, float amax, float * out_slice);

#ifdef __cplusplus
}
#endif
#endif // FITQ2_CPU_H