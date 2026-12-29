/* OG-DDR3 selftest: runtime dispatch parity + zero-CPU-compute DMA shovel.
 * Build (from the engine root, using the CPU-baseline object files):
 *   cc -O2 -msse4.2 -mavx -Iggml/include pocs/c1_ddr3_selftest.c \
 *      build-cpu/ggml/src/ggml-cpu/CMakeFiles/ggml-cpu-ddr3.dir/*.o \
 *      build-cpu/ggml/src/ggml-cpu/CMakeFiles/ggml-cpu-ddr3-avx2.dir/*.o \
 *      -lpthread -o /tmp/c1_ddr3_selftest
 * Run natively (AVX2+FMA path) AND under qemu-x86_64 -cpu IvyBridge
 * (SSE4.2/AVX1 path); both must print DDR3_SELFTEST PASS.
 */
#include "c1-ddr3.h"

#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failed = 0;
static void chk(int ok, const char * what) {
    printf("  %-52s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) { failed++; }
}

static _Atomic int gpu_exec_calls = 0;
static _Atomic size_t gpu_exec_bytes = 0;
static int fake_gpu_exec(int dev, void * stream, const void * d_slice, size_t bytes,
                         int quant, int rows, int cols, void * d_out) {
    (void) dev; (void) stream; (void) quant; (void) rows; (void) cols; (void) d_out;
    /* Stands in for cudaMemcpyAsync + on-GPU dequant/GEMV (OG-4.2). */
    volatile unsigned char c = ((const unsigned char *) d_slice)[0];
    (void) c;
    atomic_fetch_add_explicit(&gpu_exec_calls, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&gpu_exec_bytes, bytes, memory_order_relaxed);
    return 0;
}

int main(void) {
    printf("DDR3_SELFTEST: dispatch=%s has_avx2=%d gflops_low=%d\n",
           c1_ddr3_dispatch_name(), c1_ddr3_has_avx2(), c1_ddr3_cpu_gflops_low());

    /* 1. dispatched int8 dot must match a plain scalar reference. */
    enum { N = 4096 };
    int8_t * a = malloc(N), * b = malloc(N);
    float * fa = malloc(N * sizeof(float)), * fb = malloc(N * sizeof(float));
    int64_t ref = 0;
    double fref = 0.0;
    for (int i = 0; i < N; ++i) {
        a[i] = (int8_t) ((i * 37 + 11) & 0x7f) - 64;
        b[i] = (int8_t) ((i * 19 + 5) & 0x7f) - 64;
        fa[i] = (float) a[i] / 64.0f;
        fb[i] = (float) b[i] / 64.0f;
        ref += (int64_t) a[i] * b[i];
        fref += (double) fa[i] * fb[i];
    }
    const int64_t got = c1_ddr3_vec_dot_i8(a, b, N);
    chk(got == ref, "vec_dot_i8 dispatched == scalar reference");
    const float fgot = c1_ddr3_fma_dot_f32(fa, fb, N);
    chk(fabsf((double) fgot - fref) < 1e-2, "fma_dot_f32 dispatched == scalar reference");
    printf("  dot_i8=%lld ref=%lld fma_dot=%.4f ref=%.4f\n",
           (long long) got, (long long) ref, (double) fgot, fref);

    /* 2. zero-CPU-compute shovel: register a GPU exec, force the mode, push
     *    top-k cold-expert slices and assert no CPU vec_dot happened. */
    c1_ddr3_stream_set_gpu_exec(fake_gpu_exec);
    const int enabled = c1_ddr3_stream_config(1);
    chk(enabled == 1, "--ddr3-gpu-stream forced: streamer enabled");

    const int64_t before = c1_ddr3_vec_dot_calls();
    enum { K = 4 };
    c1_ddr3_slice slices[K];
    size_t total = 0;
    for (int i = 0; i < K; ++i) {
        slices[i].ptr = (const void *) (a + (size_t) i * 512);
        slices[i].bytes = 512 + (size_t) i * 128;
        slices[i].quant = 14;   /* IQ2_XXS-ish: OG-4.2 owns the real dequant */
        slices[i].rows = 1;
        slices[i].cols = 2048;
        total += slices[i].bytes;
    }
    const int rc = c1_ddr3_stream_shovel_topk(0, slices, K);
    chk(rc == 0, "shovel_topk returned 0");
    chk(gpu_exec_calls == K, "gpu exec called once per top-k slice");
    chk(gpu_exec_bytes == total, "PCIe DMA bytes == top-k compressed bytes");

    size_t dma_bytes = 0;
    int64_t vec_calls = 0;
    int dispatch_avx2 = -1, numa_interleaved = -1;
    c1_ddr3_stream_report(&dma_bytes, &vec_calls, &dispatch_avx2, &numa_interleaved);
    chk(dma_bytes == total, "report dma_bytes == shoveled bytes");
    chk(vec_calls == before, "ZERO CPU vec_dot calls during DMA shovel");
    chk(dispatch_avx2 == c1_ddr3_has_avx2(), "report dispatch matches CPUID");
    printf("  dma_bytes=%zu vec_dot_before=%lld vec_dot_after=%lld numa_interleaved=%d\n",
           dma_bytes, (long long) before, (long long) vec_calls, numa_interleaved);

    free(a); free(b); free(fa); free(fb);
    if (failed) {
        printf("DDR3_SELFTEST FAIL (%d checks)\n", failed);
        return 1;
    }
    printf("DDR3_SELFTEST PASS (dispatch=%s, cpu_vec_dot_calls_during_shovel=0)\n",
           c1_ddr3_dispatch_name());
    return 0;
}
