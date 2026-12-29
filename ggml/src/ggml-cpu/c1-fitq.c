// OG-FITQ-1: c1-moe sidecar integration shim (MIT engine side).
#include "c1-fitq.h"

#include <stdlib.h>

#include "c1-moe.h"
#include "ggml-fitq/fitq-cpu.h"

void ggml_c1_fitq_a8_blocks(const float * x, int n, int block, const uint8_t * signs,
                            int8_t * a_out, float * scales_out) {
    float * xt = (float *) malloc((size_t) n * sizeof(float));
    if (!xt) return;
    fitq_cpu_rot_in(x, n, block, signs, xt);
    fitq_cpu_a8_quant_blocks(xt, n, block, a_out, scales_out);
    free(xt);
}

void ggml_c1_fitq_gemv_packed(const fitq_code_type * c, const uint32_t * streams,
                              int N, int K, float unit, const uint16_t * srow,
                              const int8_t * a, int32_t sum_a, float amax,
                              float * out) {
    fitq_cpu_gemv_packed(c, streams, N, K, unit, srow, a, sum_a, amax, out);
    ggml_c1_moe_note_custom();
}