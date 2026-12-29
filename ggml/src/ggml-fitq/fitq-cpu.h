// OG-FITQ-1: CPU backend public entry points (runtime dispatched).
#ifndef FITQ_CPU_H
#define FITQ_CPU_H

#include "fitq-codec.h"

#ifdef __cplusplus
extern "C" {
#endif

int fitq_cpu_has_avx2(void);

// Section 9.2 activation rotation + A8 quant, AVX2 with SSE4.2 fallback.
void fitq_cpu_rot_in(const float * x, int n, int b, const uint8_t * signs, float * out);
void fitq_cpu_a8_quant(const float * xt, int n, int8_t * a_out, float * amax_out);
void fitq_cpu_a8_quant_blocks(const float * xt, int n, int block, int8_t * a_out,
                              float * scales_out);

// Fused unpack + INT8 dot for packed matrix rows [N, K] (multiples of 16).
// streams: tile-major W words per 16x16 tile. srow: fp16 [N]. a: A8 activation
// [K] shared by all rows. out[r] = section 9.3 row value.
void fitq_cpu_gemv_packed(const fitq_code_type * c, const uint32_t * streams,
                          int N, int K, float unit, const uint16_t * srow,
                          const int8_t * a, int32_t sum_a, float amax, float * out);

// Same for plain8 rows (q = u - 128, centre 128, unit 1).
void fitq_cpu_gemv_plain8(const uint8_t * u8, int N, int K, const uint16_t * srow,
                          const int8_t * a, int32_t sum_a, float amax, float * out);

#ifdef __cplusplus
}
#endif
#endif