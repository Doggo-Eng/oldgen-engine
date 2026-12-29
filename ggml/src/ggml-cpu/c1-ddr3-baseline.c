/* OG-DDR3: SSE4.2 / AVX1 baseline translation unit.
 * Compiled with -msse4.2 -mavx only.  No AVX2 integer ops, no FMA. */
#include <immintrin.h>
#include <stdint.h>

int64_t c1_ddr3_vec_dot_i8_baseline(const int8_t * a, const int8_t * b, int n) {
    __m128i acc = _mm_setzero_si128();
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        /* pmovsxbd (SSE4.1) + pmulld (SSE4.1): available on Ivy Bridge. */
        __m128i va = _mm_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *) (a + i)));
        __m128i vb = _mm_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *) (b + i)));
        acc = _mm_add_epi32(acc, _mm_mullo_epi32(va, vb));
    }
    int32_t tmp[4];
    _mm_storeu_si128((__m128i *) tmp, acc);
    int64_t sum = 0;
    for (int j = 0; j < 4; ++j) {
        sum += tmp[j];
    }
    for (; i < n; ++i) {
        sum += (int64_t) a[i] * (int64_t) b[i];
    }
    return sum;
}

/* AVX1 has 256-bit float mul/add, but no 256-bit integer ops and no FMA.
 * This is the pre-AVX2 float path. */
float c1_ddr3_fma_dot_f32_baseline(const float * a, const float * b, int n) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        acc = _mm256_add_ps(acc, _mm256_mul_ps(va, vb));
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
