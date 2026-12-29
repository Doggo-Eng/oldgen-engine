#pragma once

#include "ggml.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Opt-in AVX2 C1v4 MoE path. ggml thread 0 calls ggml_c1_moe_begin() before the
// pre-C1 barrier, then every ggml-cpu thread calls ggml_c1_moe_forward() with
// its own (ith, nth) and drains a shared (expert, row-tile) work counter. The
// caller must ggml_barrier() after forward, before mul_mat_id_scale touches dst.
bool ggml_c1_moe_can_forward(const struct ggml_tensor * dst);
bool ggml_c1_moe_takes_tiled_rows(const struct ggml_tensor * dst);
void ggml_c1_moe_begin(const struct ggml_tensor * dst);
bool ggml_c1_moe_forward(const struct ggml_tensor * dst,
                         const void * wdata,
                         const int64_t * matrix_row_counts,
                         const void * matrix_rows,
                         size_t row_size,
                         bool src1_cont,
                         int ith,
                         int nth);

// OG-3.3: EXLR8-style per-expert mixed-width routed-expert sidecar.
// Returns the vec_dot_type the MUL_MAT_ID path must use for `t` (GGML_TYPE_Q8_K)
// when `t` is served from the sidecar, else GGML_TYPE_COUNT (no override).
enum ggml_type ggml_c1_moe_mixed_dot_type(const struct ggml_tensor * t);

// Exposed for the focused mixed-K-quant regression test.
float ggml_c1_moe_row_dot(enum ggml_type type, int64_t n,
                          const void * row, const void * activation);

uint64_t ggml_c1_moe_calls(void);
uint64_t ggml_c1_moe_experts(void);
uint64_t ggml_c1_moe_rows(void);

// Track 3A dispatch assertion: custom_op_dispatches vs generic fallbacks on a
// 1-token dry run (GGML_DISPATCH_ASSERT=1 prints the line at process exit).
bool ggml_c1_moe_requested(void);
void ggml_c1_moe_note_custom(void);
void ggml_c1_moe_note_fallback(void);

#ifdef __cplusplus
}
#endif
