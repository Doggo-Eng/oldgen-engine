/* OG-DDR3: runtime CPUID dispatcher.  Compiled with the SSE4.2 / AVX1
 * baseline ONLY -- no -mavx2, no -mfma in this translation unit. */
#include "c1-ddr3.h"

#include <stdint.h>
#include <stdlib.h>
#include <time.h>

/* Dedicated -mavx2 -mfma translation unit (c1-ddr3-avx2.c). */
int64_t c1_ddr3_vec_dot_i8_avx2(const int8_t * a, const int8_t * b, int n);
float   c1_ddr3_fma_dot_f32_avx2(const float * a, const float * b, int n);
/* SSE4.2 / AVX1 baseline translation unit (c1-ddr3-baseline.c). */
int64_t c1_ddr3_vec_dot_i8_baseline(const int8_t * a, const int8_t * b, int n);
float   c1_ddr3_fma_dot_f32_baseline(const float * a, const float * b, int n);

void c1_ddr3_note_vec_dot(void);
int64_t c1_ddr3_vec_dot_calls(void);

static int cpu_has_avx2_fma(void) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return 0;
#endif
}

int c1_ddr3_has_avx2(void) {
    return cpu_has_avx2_fma();
}

const char * c1_ddr3_dispatch_name(void) {
    return cpu_has_avx2_fma() ? "avx2+fma" : "sse4.2/avx1";
}

/* Short, lazy probe of scalar integer throughput.  A DDR3 AVX1-only Xeon
 * (~3x slower dequant FLOPs/core than AVX2) lands below the 8 GOPS budget.
 * C1_DDR3_GFLOPS overrides the measurement for deterministic CI. */
int c1_ddr3_cpu_gflops_low(void) {
    static int cached = -1;
    if (cached >= 0) {
        return cached;
    }
    const char * env = getenv("C1_DDR3_GFLOPS");
    if (!env && cpu_has_avx2_fma()) {
        cached = 0;
        return 0;
    }
    double gops = env ? atof(env) : 0.0;
    if (gops == 0.0) {
        const int iters = 4000000;
        volatile int64_t sink = 0;
        int64_t acc = 0;
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (int i = 0; i < iters; ++i) {
            acc += (int64_t)(i & 0x7f) * (int64_t)((i >> 3) & 0x7f);
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        sink = acc;
        (void) sink;
        const double sec = (double)(t1.tv_sec - t0.tv_sec) + 1e-9 * (double)(t1.tv_nsec - t0.tv_nsec);
        gops = sec > 0.0 ? (double) iters / sec / 1e9 : 0.0;
    }
    cached = (gops < 8.0) ? 1 : 0;
    return cached;
}

int64_t c1_ddr3_vec_dot_i8(const int8_t * a, const int8_t * b, int n) {
    c1_ddr3_note_vec_dot();
    return cpu_has_avx2_fma()
        ? c1_ddr3_vec_dot_i8_avx2(a, b, n)
        : c1_ddr3_vec_dot_i8_baseline(a, b, n);
}

float c1_ddr3_fma_dot_f32(const float * a, const float * b, int n) {
    c1_ddr3_note_vec_dot();
    return cpu_has_avx2_fma()
        ? c1_ddr3_fma_dot_f32_avx2(a, b, n)
        : c1_ddr3_fma_dot_f32_baseline(a, b, n);
}
