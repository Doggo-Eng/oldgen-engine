/* OG-DDR3: ISOLATED AVX2+FMA translation unit.
 * This is the ONLY file compiled with -mavx2 -mfma (see ggml-cpu/CMakeLists.txt
 * target ggml-cpu-ddr3-avx2).  It must never be entered unless the dispatcher
 * in c1-ddr3-dispatch.c has confirmed __builtin_cpu_supports("avx2") &&
 * __builtin_cpu_supports("fma").  Breaking that rule SIGILLs Ivy Bridge. */
#include <immintrin.h>
#include <stdint.h>

int64_t c1_ddr3_vec_dot_i8_avx2(const int8_t * a, const int8_t * b, int n) {
    __m256i acc = _mm256_setzero_si256();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        /* vpmovsxbw / vpmovsxbd are AVX2-only integer widening ops. */
        __m256i va = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *) (a + i)));
        __m256i vb = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *) (b + i)));
        acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(va, vb)); /* vpmulld: AVX2 */
    }
    int64_t sum = 0;
    int32_t tmp[8];
    _mm256_storeu_si256((__m256i *) tmp, acc);
    for (int j = 0; j < 8; ++j) {
        sum += tmp[j];
    }
    for (; i < n; ++i) {
        sum += (int64_t) a[i] * (int64_t) b[i];
    }
    return sum;
}

/* FMA usage is deliberately kept in the same isolated TU: -mfma must not leak
 * into the SSE4.2 / AVX1 baseline binary. */
float c1_ddr3_fma_dot_f32_avx2(const float * a, const float * b, int n) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        acc = _mm256_fmadd_ps(va, vb, acc); /* vfmadd: FMA3 */
    }
    float tmp[8];
    _mm256_storeu_ps(tmp, acc);
    float sum = 0.0f;
    for (int j = 0; j < 8; ++j) {
        sum += tmp[j];
    }
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}
