// OG-FITQ-2: AVX2 (+ SSE4.2 fallback) FITQ 2.0 16-row tiled GEMV.
//
// One [16 rows x 32 cols] pair of input-major 16x16 tiles is decoded at a
// time. A single ymm A8 activation load feeds 16 vpmaddubsw row dots:
//   - fq0p5..fq4p5 (q_max <= 57): zero high-bit split, 2*q*127 <= 14,478.
//   - fq5..fq6: high-bit split (q&0x7f, q&0x80), still no int16 saturation.
#include "fitq2-cpu.h"

#include <math.h>
#include <string.h>

#include <vector>

static const uint32_t FITQ2_K0_V[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
static const uint32_t FITQ2_K1_V[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

#if defined(__x86_64__) || defined(__i386__)
#define FITQ2_X86 1
#include <immintrin.h>
#endif

int fitq2_cpu_has_avx2(void) {
#if defined(FITQ2_X86) && defined(__GNUC__)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") ? 1 : 0;
#else
    return 0;
#endif
}

static inline float row_finish(int32_t acc_q, int32_t sum_a, int32_t centre256,
                               float amax, float unit, float srow) {
    const float centre = (float) centre256 / 256.0f;
    return ((float) acc_q - centre * (float) sum_a) * (amax / 127.0f) * unit * srow;
}

// --------------------------------------------------------------- scalar ref
static void gemv_scalar(const fitq2_code_type * c, const uint8_t * streams,
                        int N, int K, float unit, const float * s_row,
                        const int8_t * a, int32_t sum_a, float amax, float * out) {
    const int tn = N / 16, tk = K / 16;
    const size_t tile_bytes = (size_t) c->W * 4;
    std::vector<uint8_t> q((size_t) N * K);
    uint8_t tile[256];
    for (int tki = 0; tki < tk; ++tki) {
        for (int tni = 0; tni < tn; ++tni) {
            fitq2_decode_tile(c, streams + ((size_t) tki * tn + tni) * tile_bytes, tile);
            for (int r = 0; r < 16; ++r) {
                memcpy(&q[((size_t) (16 * tni + r)) * K + 16 * tki], tile + 16 * r, 16);
            }
        }
    }
    for (int n = 0; n < N; ++n) {
        int32_t acc = 0;
        for (int k = 0; k < K; ++k) acc += (int32_t) q[(size_t) n * K + k] * (int32_t) a[k];
        out[n] = row_finish(acc, sum_a, c->centre256, amax, unit, s_row[n]);
    }
}

static void gemv_plain8_scalar(const uint8_t * u8, int N, int K, const float * s_row,
                               const int8_t * a, int32_t sum_a, float amax, float * out) {
    for (int n = 0; n < N; ++n) {
        int32_t acc = 0;
        for (int k = 0; k < K; ++k) acc += (int32_t) u8[(size_t) n * K + k] * (int32_t) a[k];
        out[n] = row_finish(acc, sum_a, 128 * 256, amax, 1.0f, s_row[n]);
    }
}

#if defined(FITQ2_X86) && defined(__GNUC__)

__attribute__((target("avx2"))) static inline int32_t hsum256_epi32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

__attribute__((target("avx2"))) static inline int32_t dot32_avx2(__m256i qv, __m256i av,
                                                               __m256i ones, int split) {
    __m256i acc;
    if (!split) {
        const __m256i p = _mm256_maddubs_epi16(qv, av);
        acc = _mm256_madd_epi16(p, ones);
    } else {
        const __m256i lo = _mm256_and_si256(qv, _mm256_set1_epi8(0x7F));
        const __m256i hi = _mm256_and_si256(qv, _mm256_set1_epi8((char) 0x80));
        const __m256i p_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, av), ones);
        const __m256i p_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, av), ones);
        acc = _mm256_add_epi32(p_lo, p_hi);
    }
    return hsum256_epi32(acc);
}

__attribute__((target("avx2"))) static inline uint32_t tile_state_word(const uint8_t * tile,
                                                                     int wc, int kS, int L, int t) {
    const int e = (t + 1) * kS;
    const int w = (e - 1) >> 5;
    const int wp = w == 0 ? wc - 1 : w - 1;
    uint32_t p_w, c_w;
    memcpy(&p_w, tile + 4 * wp, 4);
    memcpy(&c_w, tile + 4 * w, 4);
    const int shift = 32 * (w + 1) - e;
    const uint32_t mask = L == 32 ? 0xFFFFFFFFu : ((1u << L) - 1);
    return (uint32_t) ((((uint64_t) p_w << 32) | c_w) >> shift) & mask;
}

static inline uint32_t fine_word_scalar(const uint8_t * wf, int t, int f_bits) {
    if (f_bits == 0) return 0;
    if (f_bits == 1) {
        uint32_t w; memcpy(&w, wf + 4 * (t >> 3), 4);
        return (w >> (t & 7)) & 0x01010101u;
    }
    if (f_bits == 2) {
        uint32_t w; memcpy(&w, wf + 4 * (t >> 2), 4);
        return (w >> (2 * (t & 3))) & 0x03030303u;
    }
    if (f_bits == 4) {
        uint32_t w; memcpy(&w, wf + 4 * (t >> 1), 4);
        return (t & 1) ? ((w >> 4) & 0x0F0F0F0Fu) : (w & 0x0F0F0F0Fu);
    }
    const int g = t >> 3, s = t & 7;
    uint32_t w0, w1, w2 = 0;
    memcpy(&w0, wf + 4 * (3 * g), 4);
    memcpy(&w1, wf + 4 * (3 * g + 1), 4);
    if (s >= 4) memcpy(&w2, wf + 4 * (3 * g + 2), 4);
    switch (s) {
        case 0: return w0 & 0x07070707u;
        case 1: return (w0 >> 3) & 0x07070707u;
        case 2: return w1 & 0x07070707u;
        case 3: return (w1 >> 3) & 0x07070707u;
        case 4: return w2 & 0x07070707u;
        case 5: return (w2 >> 3) & 0x07070707u;
        case 6: return ((w0 >> 6) & 0x03030303u) | ((w1 >> 4) & 0x04040404u);
        default: return ((w1 >> 7) & 0x01010101u) | ((w2 >> 5) & 0x06060606u);
    }
}

// Four steps at a time: scalar state extraction, SIMD value functions.
__attribute__((target("avx2"))) static void decode_tile_avx2(const fitq2_code_type * c,
                                                            const uint8_t * tile, uint8_t q[256]) {
    const int steps = 256 / c->V;
    const int wc = (steps * c->kS) / 32;
    const uint8_t * wf = tile + 4 * wc;
    const __m128i k0 = _mm_setr_epi32((int) FITQ2_K0_V[0], (int) FITQ2_K0_V[1],
                                      (int) FITQ2_K0_V[2], (int) FITQ2_K0_V[3]);
    const __m128i k1 = _mm_setr_epi32((int) FITQ2_K1_V[0], (int) FITQ2_K1_V[1],
                                      (int) FITQ2_K1_V[2], (int) FITQ2_K1_V[3]);
    const __m128i nibmask = _mm_set1_epi32(0x0F0F0F0F);
    for (int t0 = 0; t0 < steps; t0 += 4) {
        const __m128i x = _mm_setr_epi32(
            (int) tile_state_word(tile, wc, c->kS, c->L, t0 + 0),
            (int) tile_state_word(tile, wc, c->kS, c->L, t0 + 1),
            (int) tile_state_word(tile, wc, c->kS, c->L, t0 + 2),
            (int) tile_state_word(tile, wc, c->kS, c->L, t0 + 3));
        const __m128i a = _mm_mullo_epi32(x, k0);
        if (c->fam == FITQ2_Q2 || c->fam == FITQ2_Q3 || c->fam == FITQ2_Q4) {
            __m128i cv = _mm_add_epi32(_mm_and_si128(a, nibmask),
                                       _mm_and_si128(_mm_srli_epi32(a, 4), nibmask));
            if (c->fam != FITQ2_Q2) {
                const __m128i b = _mm_mullo_epi32(x, k1);
                if (c->fam == FITQ2_Q3) {
                    cv = _mm_add_epi32(cv, _mm_and_si128(b, nibmask));
                } else {
                    cv = _mm_add_epi32(cv, _mm_add_epi32(_mm_and_si128(b, nibmask),
                                                         _mm_and_si128(_mm_srli_epi32(b, 4), nibmask)));
                }
            }
            const __m128i fv = _mm_setr_epi32(
                (int) fine_word_scalar(wf, t0 + 0, c->f_bits),
                (int) fine_word_scalar(wf, t0 + 1, c->f_bits),
                (int) fine_word_scalar(wf, t0 + 2, c->f_bits),
                (int) fine_word_scalar(wf, t0 + 3, c->f_bits));
            const __m128i r = _mm_add_epi32(_mm_mullo_epi32(cv, _mm_set1_epi32(c->sc)),
                                            _mm_mullo_epi32(fv, _mm_set1_epi32(c->delta)));
            _mm_storeu_si128((__m128i *) (q + 4 * t0), r);
        } else if (c->fam == FITQ2_U4_V8 || c->fam == FITQ2_Q2_V8) {
            __m128i w0, w1;
            if (c->fam == FITQ2_U4_V8) {
                w0 = _mm_and_si128(a, nibmask);
                w1 = _mm_and_si128(_mm_srli_epi32(a, 4), nibmask);
            } else {
                const __m128i b = _mm_mullo_epi32(x, k1);
                w0 = _mm_add_epi32(_mm_and_si128(a, nibmask),
                                   _mm_and_si128(_mm_srli_epi32(a, 4), nibmask));
                w1 = _mm_add_epi32(_mm_and_si128(b, nibmask),
                                   _mm_and_si128(_mm_srli_epi32(b, 4), nibmask));
            }
            w0 = _mm_mullo_epi32(w0, _mm_set1_epi32(c->sc));
            w1 = _mm_mullo_epi32(w1, _mm_set1_epi32(c->sc));
            _mm_storeu_si128((__m128i *) (q + 8 * t0), _mm_unpacklo_epi32(w0, w1));
            _mm_storeu_si128((__m128i *) (q + 8 * t0 + 16), _mm_unpackhi_epi32(w0, w1));
        } else {
            const __m128i src = c->fam == FITQ2_V16_TERN
                                    ? _mm_sub_epi32(a, _mm_and_si128(_mm_srli_epi32(a, 1),
                                                                    _mm_set1_epi32(0x55555555)))
                                    : a;
            for (int qi = 0; qi < 4; ++qi) {
                const __m128i r = _mm_mullo_epi32(
                    _mm_and_si128(_mm_srli_epi32(src, 2 * qi), _mm_set1_epi32(0x03030303)),
                    _mm_set1_epi32(c->sc));
                uint32_t tmp[4];
                _mm_storeu_si128((__m128i *) tmp, r);
                for (int i = 0; i < 4; ++i) {
                    memcpy(q + 16 * (t0 + i) + 4 * qi, &tmp[i], 4);
                }
            }
        }
    }
}

__attribute__((target("avx2"))) static void gemv_avx2(const fitq2_code_type * c,
        const uint8_t * streams, int N, int K, float unit, const float * s_row,
        const int8_t * a, int32_t sum_a, float amax, float * out) {
    const int tn = N / 16, tk = K / 16;
    const size_t tile_bytes = (size_t) c->W * 4;
    const int split = c->q_max > 57;
    const __m256i ones = _mm256_set1_epi16(1);
    uint8_t tile0[256], tile1[256];
    for (int tni = 0; tni < tn; ++tni) {
        int32_t acc[16] = {0};
        for (int k0 = 0; k0 < K; k0 += 32) {
            const int tki = k0 / 16;
            decode_tile_avx2(c, streams + ((size_t) tki * tn + tni) * tile_bytes, tile0);
            decode_tile_avx2(c, streams + ((size_t) (tki + 1) * tn + tni) * tile_bytes, tile1);
            const __m256i av = _mm256_loadu_si256((const __m256i *) (a + k0));
            for (int r = 0; r < 16; ++r) {
                const __m128i q0 = _mm_loadu_si128((const __m128i *) (tile0 + 16 * r));
                const __m128i q1 = _mm_loadu_si128((const __m128i *) (tile1 + 16 * r));
                const __m256i qv = _mm256_set_m128i(q1, q0);
                acc[r] += dot32_avx2(qv, av, ones, split);
            }
        }
        for (int r = 0; r < 16; ++r) {
            const int n = 16 * tni + r;
            out[n] = row_finish(acc[r], sum_a, c->centre256, amax, unit, s_row[n]);
        }
    }
}

__attribute__((target("avx2"))) static void gemv_plain8_avx2(const uint8_t * u8, int N, int K,
        const float * s_row, const int8_t * a, int32_t sum_a, float amax, float * out) {
    const __m256i ones = _mm256_set1_epi16(1);
    for (int n = 0; n < N; ++n) {
        int32_t acc = 0;
        int k = 0;
        for (; k + 32 <= K; k += 32) {
            const __m256i qv = _mm256_loadu_si256((const __m256i *) (u8 + (size_t) n * K + k));
            const __m256i av = _mm256_loadu_si256((const __m256i *) (a + k));
            acc += dot32_avx2(qv, av, ones, 1);
        }
        for (; k < K; ++k) acc += (int32_t) u8[(size_t) n * K + k] * (int32_t) a[k];
        out[n] = row_finish(acc, sum_a, 128 * 256, amax, 1.0f, s_row[n]);
    }
}

__attribute__((target("sse4.2,ssse3"))) static inline int32_t hsum128_epi32(__m128i v) {
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4E));
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0xB1));
    return _mm_cvtsi128_si32(v);
}

__attribute__((target("sse4.2,ssse3"))) static inline int32_t dot16_sse42(__m128i qv, __m128i av,
                                                                       __m128i ones, int split) {
    __m128i acc;
    if (!split) {
        acc = _mm_madd_epi16(_mm_maddubs_epi16(qv, av), ones);
    } else {
        const __m128i lo = _mm_and_si128(qv, _mm_set1_epi8(0x7F));
        const __m128i hi = _mm_and_si128(qv, _mm_set1_epi8((char) 0x80));
        acc = _mm_add_epi32(_mm_madd_epi16(_mm_maddubs_epi16(lo, av), ones),
                            _mm_madd_epi16(_mm_maddubs_epi16(hi, av), ones));
    }
    return hsum128_epi32(acc);
}

__attribute__((target("sse4.2,ssse3"))) static void gemv_sse42(const fitq2_code_type * c,
        const uint8_t * streams, int N, int K, float unit, const float * s_row,
        const int8_t * a, int32_t sum_a, float amax, float * out) {
    const int tn = N / 16, tk = K / 16;
    const size_t tile_bytes = (size_t) c->W * 4;
    const int split = c->q_max > 57;
    const __m128i ones = _mm_set1_epi16(1);
    uint8_t tile0[256], tile1[256];
    for (int tni = 0; tni < tn; ++tni) {
        int32_t acc[16] = {0};
        for (int k0 = 0; k0 < K; k0 += 32) {
            const int tki = k0 / 16;
            decode_tile_avx2(c, streams + ((size_t) tki * tn + tni) * tile_bytes, tile0);
            decode_tile_avx2(c, streams + ((size_t) (tki + 1) * tn + tni) * tile_bytes, tile1);
            const __m128i a0 = _mm_loadu_si128((const __m128i *) (a + k0));
            const __m128i a1 = _mm_loadu_si128((const __m128i *) (a + k0 + 16));
            for (int r = 0; r < 16; ++r) {
                const __m128i q0 = _mm_loadu_si128((const __m128i *) (tile0 + 16 * r));
                const __m128i q1 = _mm_loadu_si128((const __m128i *) (tile1 + 16 * r));
                acc[r] += dot16_sse42(q0, a0, ones, split) + dot16_sse42(q1, a1, ones, split);
            }
        }
        for (int r = 0; r < 16; ++r) {
            const int n = 16 * tni + r;
            out[n] = row_finish(acc[r], sum_a, c->centre256, amax, unit, s_row[n]);
        }
    }
}

#endif // FITQ2_X86

void fitq2_cpu_gemv(const fitq2_code_type * c, const uint8_t * streams,
                    int N, int K, float unit, const float * s_row,
                    const int8_t * a, int32_t sum_a, float amax, float * out) {
#if defined(FITQ2_X86) && defined(__GNUC__)
    if (fitq2_cpu_has_avx2() && (N % 16) == 0 && (K % 32) == 0) {
        gemv_avx2(c, streams, N, K, unit, s_row, a, sum_a, amax, out);
        return;
    }
    if ((N % 16) == 0 && (K % 32) == 0) {
        gemv_sse42(c, streams, N, K, unit, s_row, a, sum_a, amax, out);
        return;
    }
#endif
    gemv_scalar(c, streams, N, K, unit, s_row, a, sum_a, amax, out);
}

void fitq2_cpu_gemv_plain8(const uint8_t * u8, int N, int K, const float * s_row,
                           const int8_t * a, int32_t sum_a, float amax, float * out) {
#if defined(FITQ2_X86) && defined(__GNUC__)
    if (fitq2_cpu_has_avx2()) {
        gemv_plain8_avx2(u8, N, K, s_row, a, sum_a, amax, out);
        return;
    }
#endif
    gemv_plain8_scalar(u8, N, K, s_row, a, sum_a, amax, out);
}

#if defined(FITQ2_X86) && defined(__GNUC__)
__attribute__((target("avx2"))) static void gemv_slice_avx2(
        const fitq2_code_type * c, const uint8_t * streams,
        int N_total, int K, int row_offset, int row_begin, int row_end,
        float unit, const float * s_row_full,
        const int8_t * a, int32_t sum_a, float amax, float * out_slice) {
    const int tn_total = N_total / 16;
    const int tni_begin = (row_offset + row_begin) / 16;
    const int tni_end   = (row_offset + row_end) / 16;
    const size_t tile_bytes = (size_t) c->W * 4;
    const int split = c->q_max > 57;
    const __m256i ones = _mm256_set1_epi16(1);
    uint8_t tile0[256], tile1[256];
    for (int tni = tni_begin; tni < tni_end; ++tni) {
        int32_t acc[16] = {0};
        for (int k0 = 0; k0 < K; k0 += 32) {
            const int tki = k0 / 16;
            decode_tile_avx2(c, streams + ((size_t) tki * tn_total + tni) * tile_bytes, tile0);
            decode_tile_avx2(c, streams + ((size_t) (tki + 1) * tn_total + tni) * tile_bytes, tile1);
            const __m256i av = _mm256_loadu_si256((const __m256i *) (a + k0));
            for (int r = 0; r < 16; ++r) {
                const __m128i q0 = _mm_loadu_si128((const __m128i *) (tile0 + 16 * r));
                const __m128i q1 = _mm_loadu_si128((const __m128i *) (tile1 + 16 * r));
                const __m256i qv = _mm256_set_m128i(q1, q0);
                acc[r] += dot32_avx2(qv, av, ones, split);
            }
        }
        const int out_base = (tni - tni_begin) * 16;
        const int full_base = 16 * tni;
        for (int r = 0; r < 16; ++r) {
            out_slice[out_base + r] = row_finish(acc[r], sum_a, c->centre256, amax, unit, s_row_full[full_base + r]);
        }
    }
}

__attribute__((target("avx2"))) static void gemv_plain8_slice_avx2(
        const uint8_t * u8, int N_total, int K,
        int row_offset, int row_begin, int row_end,
        const float * s_row_full, const int8_t * a, int32_t sum_a, float amax, float * out_slice) {
    (void) N_total;
    const __m256i ones = _mm256_set1_epi16(1);
    for (int r = row_begin; r < row_end; ++r) {
        const int n = row_offset + r;
        int32_t acc = 0;
        int k = 0;
        for (; k + 32 <= K; k += 32) {
            const __m256i qv = _mm256_loadu_si256((const __m256i *) (u8 + (size_t) n * K + k));
            const __m256i av = _mm256_loadu_si256((const __m256i *) (a + k));
            acc += dot32_avx2(qv, av, ones, 1);
        }
        for (; k < K; ++k) acc += (int32_t) u8[(size_t) n * K + k] * (int32_t) a[k];
        out_slice[r - row_begin] = row_finish(acc, sum_a, 128 * 256, amax, 1.0f, s_row_full[n]);
    }
}
#endif

void fitq2_cpu_gemv_slice(const fitq2_code_type * c, const uint8_t * streams,
                          int N_total, int K, int row_offset, int row_begin, int row_end,
                          float unit, const float * s_row_full,
                          const int8_t * a, int32_t sum_a, float amax, float * out_slice) {
#if defined(FITQ2_X86) && defined(__GNUC__)
    if (fitq2_cpu_has_avx2() && (N_total % 16) == 0 && (K % 32) == 0 &&
        ((row_offset + row_begin) % 16) == 0 && ((row_offset + row_end) % 16) == 0) {
        gemv_slice_avx2(c, streams, N_total, K, row_offset, row_begin, row_end,
                        unit, s_row_full, a, sum_a, amax, out_slice);
        return;
    }
#endif
    const int tn_total = N_total / 16, tk = K / 16;
    const int tni_begin = (row_offset + row_begin) / 16;
    const int tni_end   = (row_offset + row_end) / 16;
    const size_t tile_bytes = (size_t) c->W * 4;
    uint8_t tile[256];
    for (int tni = tni_begin; tni < tni_end; ++tni) {
        int32_t acc[16] = {0};
        for (int tki = 0; tki < tk; ++tki) {
            fitq2_decode_tile(c, streams + ((size_t) tki * tn_total + tni) * tile_bytes, tile);
            const int8_t * ak = a + 16 * tki;
            for (int r = 0; r < 16; ++r) {
                int32_t s = 0;
                for (int j = 0; j < 16; ++j) s += (int32_t) tile[16 * r + j] * (int32_t) ak[j];
                acc[r] += s;
            }
        }
        const int out_base = (tni - tni_begin) * 16;
        const int full_base = 16 * tni;
        for (int r = 0; r < 16; ++r) {
            out_slice[out_base + r] = row_finish(acc[r], sum_a, c->centre256, amax, unit, s_row_full[full_base + r]);
        }
    }
}

void fitq2_cpu_gemv_plain8_slice(const uint8_t * u8, int N_total, int K,
                                 int row_offset, int row_begin, int row_end,
                                 const float * s_row_full,
                                 const int8_t * a, int32_t sum_a, float amax, float * out_slice) {
#if defined(FITQ2_X86) && defined(__GNUC__)
    if (fitq2_cpu_has_avx2()) {
        gemv_plain8_slice_avx2(u8, N_total, K, row_offset, row_begin, row_end, s_row_full, a, sum_a, amax, out_slice);
        return;
    }
#endif
    (void) N_total;
    for (int r = row_begin; r < row_end; ++r) {
        const int n = row_offset + r;
        int32_t acc = 0;
        for (int k = 0; k < K; ++k) acc += (int32_t) u8[(size_t) n * K + k] * (int32_t) a[k];
        out_slice[r - row_begin] = row_finish(acc, sum_a, 128 * 256, amax, 1.0f, s_row_full[n]);
    }
}