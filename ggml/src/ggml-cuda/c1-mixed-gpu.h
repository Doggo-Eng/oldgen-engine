// OG-4.2: on-GPU mixed-bit cold-expert path.
//
// One C ABI, consumed by the C1 GPU lane and by the OG-DDR3 streamer.
// The DDR3 host supplies the activation row already quantized to Q8_K and
// drives the copy; this side DMAs the expert's packed byte range H2D through
// a bounded pinned bounce buffer (never a whole-slab registration), runs a
// dequant + GEMV on the GPU, and writes n_tokens x ne01 F32 rows.
//
// Zero stock ggml fallback dispatch. Zero host dequant of weights.
#ifndef C1_MIXED_GPU_H
#define C1_MIXED_GPU_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct c1_mixed_gpu_tensor_view {   // one routed-expert tensor from the OG33MIX1 table
    uint32_t type;      // ggml_type when types == NULL: IQ2_XXS / IQ3_XXS / IQ1_S / IQ1_M / Q4_K
    uint32_t n_experts; // rows of expert table
    int64_t  ne00, ne01;      // cols, rows per expert
    const uint64_t * off;     // [n_experts] byte offset into the packed data slab
    const uint64_t * nbytes;  // [n_experts] byte length
    const uint32_t * types;   // optional [n_experts] per-expert ggml_type; overrides type
};

// mmap the OG33MIX1 table + data slab, validate every expert byte range,
// allocate the bounded staging ring on `device`. Returns 0 ok, <0 error.
int  c1_mixed_gpu_init(const char * table_path, const char * data_path, int device);

// DMA expert `expert`'s packed bytes H2D, dequant IQ2_XXS/IQ3_XXS/IQ1_S/
// IQ1_M/Q4_K blocks, GEMV against the Q8_K activation row(s), and write
// n_tokens x ne01 F32 rows to out_rows. q8k_activation_row holds n_tokens
// contiguous Q8_K rows of ne00 values. stream is a cudaStream_t or NULL.
// Returns 0 ok, <0 error (see c1_mixed_gpu_last_error).
int  c1_mixed_gpu_gemv(const struct c1_mixed_gpu_tensor_view * tv, int expert,
                       const void * q8k_activation_row, int n_tokens,
                       float * out_rows, void * stream);

// Convenience batch: n_experts independent GEMVs under one lock/one sync.
// q8k_rows[i] / out_rows[i] are the activation row and output for experts[i].
int  c1_mixed_gpu_gemv_batch(const struct c1_mixed_gpu_tensor_view * tv,
                             const int * experts, int n_experts,
                             const void * const * q8k_rows,
                             float * const * out_rows, void * stream);

void c1_mixed_gpu_shutdown(void);
const char * c1_mixed_gpu_last_error(void);

#ifdef __cplusplus
}
#endif
#endif // C1_MIXED_GPU_H