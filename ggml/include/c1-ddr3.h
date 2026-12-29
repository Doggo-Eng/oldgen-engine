/* OG-DDR3: pre-AVX2 runtime CPUID dispatch + zero-CPU-compute
 * PCIe cold-expert streamer public interface.
 *
 * The AVX2+FMA intrinsics live ONLY in c1-ddr3-avx2.c, compiled with
 * -mavx2 -mfma, and are entered only after __builtin_cpu_supports() says both
 * features exist.  Everything else in the binary is SSE4.2 / AVX1 baseline.
 */
#ifndef C1_DDR3_H
#define C1_DDR3_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- runtime dispatch ------------------------------------------------- */
int         c1_ddr3_has_avx2(void);      /* avx2 && fma, runtime CPUID */
int         c1_ddr3_cpu_gflops_low(void);
const char *c1_ddr3_dispatch_name(void);
int64_t     c1_ddr3_vec_dot_i8(const int8_t * a, const int8_t * b, int n);
float       c1_ddr3_fma_dot_f32(const float * a, const float * b, int n);
void        c1_ddr3_note_vec_dot(void);  /* zero-CPU-compute accounting */
int64_t     c1_ddr3_vec_dot_calls(void);

/* ---- zero-CPU-compute PCIe streamer ------------------------------------ */
typedef struct {
    const void * ptr;    /* cold-expert compressed slice in host RAM */
    size_t       bytes;
    int          quant;  /* ggml_type of the compressed slice */
    int          rows;
    int          cols;
} c1_ddr3_slice;

/* Registered by the CUDA backend.  Composes with OG-4.2's on-GPU mixed-bit
 * dequant + GEMV/GEMM path; DDR3 does not fork dequant. */
typedef int (*c1_ddr3_gpu_exec_fn)(int dev, void * stream, const void * d_slice,
                                   size_t bytes, int quant, int rows, int cols,
                                   void * d_out);

void c1_ddr3_stream_set_gpu_exec(c1_ddr3_gpu_exec_fn fn);
int  c1_ddr3_stream_config(int force);  /* force = --ddr3-gpu-stream */
int  c1_ddr3_stream_enabled(void);
int  c1_ddr3_stream_shovel_topk(int dev, const c1_ddr3_slice * slices, int n);
void c1_ddr3_stream_report(size_t * dma_bytes, int64_t * cpu_vec_dot_calls,
                           int * dispatch_avx2, int * numa_interleaved);

/* CUDA side (ggml/src/ggml-cuda/c1-ddr3-dp4a.cu) */
void c1_ddr3_cuda_register(void);

#ifdef __cplusplus
}
#endif
#endif /* C1_DDR3_H */
