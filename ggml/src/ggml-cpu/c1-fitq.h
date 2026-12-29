// OG-FITQ-1: C1 MoE sidecar-loader entry points for FITQ experts.
//
// The routed-expert sidecar/shard loader calls these for FITQ-encoded
// ffn_{gate,up,down}_exps records: once-per-token activation rotation + A8
// quant, then fused branchless unpack + INT8 GEMV per expert row block.
#ifndef C1_FITQ_H
#define C1_FITQ_H

#include <stdint.h>

#include "ggml-fitq/fitq-codec.h"

#ifdef __cplusplus
extern "C" {
#endif

void ggml_c1_fitq_a8_blocks(const float * x, int n, int block, const uint8_t * signs,
                            int8_t * a_out, float * scales_out);

void ggml_c1_fitq_gemv_packed(const fitq_code_type * c, const uint32_t * streams,
                              int N, int K, float unit, const uint16_t * srow,
                              const int8_t * a, int32_t sum_a, float amax,
                              float * out);

#ifdef __cplusplus
}
#endif
#endif