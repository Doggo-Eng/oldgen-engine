// OG-FITQ-1: AVX2 (+ SSE4.2 fallback) FITQ activation + unpack/dot.
//
// Runtime dispatched: the same object runs on the DDR3 SSE4.2 hosts and on
// AVX2 Threadripper/Zen hosts. The value path is branchless 32-bit integer
// arithmetic (FORMAT.md 6.2/6.3) into _mm256_maddubs_epi16 INT8 dots; no LUTs,
// no shared-memory bank conflicts.
#include "fitq-cpu.h"

#include <math.h>
#include <string.h>

#include <vector>

#if defined(__x86_64__) || defined(__i386__)
#define FITQ_X86 1
#include <immintrin.h>
#endif

int fitq_cpu_has_avx2(void) {
#if defined(FITQ_X86) && defined(__GNUC__)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") ? 1 : 0;
#else
    return 0;
#endif
}

// --------------------------------------------------------------- scalar ref
static void rot_in_scalar(const float * x, int n, int b, const uint8_t * signs, float * out) {
    fitq_rot_in(x, n, b, signs, out);
}

static void gemv_packed_scalar(const fitq_code_type * c, const uint32_t * streams,
                               int N, int K, float unit, const uint16_t * srow,
                               const int8_t * a, int32_t sum_a, float amax, float * out) {
    const int nt_c = K / 16;
    std::vector<uint8_t> q((size_t) K);
    for (int r = 0; r < N; ++r) {
        const int tile_row = r >> 4, row_in = r & 15;
        for (int tc = 0; tc < nt_c; ++tc) {
            const uint32_t * w = streams + ((size_t) (tile_row * nt_c + tc)) * c->W;
            uint8_t tile[256];
            fitq_decode_ring(c, w, 256, tile);
            memcpy(q.data() + tc * 16, tile + row_in * 16, 16);
        }
        int32_t acc = fitq_dot_q_a8(q.data(), a, K);
        out[r] = fitq_row_finish(acc, sum_a, c->centre256, amax, unit, fitq_f16_to_f32(srow[r]));
    }
}

// ------------------------------------------------------------- x86 SIMD path
#if defined(FITQ_X86) && defined(__GNUC__)

// One 256-bit Hadamard stage group, h < 8 handled with in-lane shuffles.
__attribute__((target("avx2,fma"))) static inline void fwht8_stage(__m256 & v, int h) {
    if (h == 1) {
        __m256 s = _mm256_permute_ps(v, 0xB1);
        __m256 add = _mm256_add_ps(v, s);
        __m256 sub = _mm256_sub_ps(v, s);
        v = _mm256_blend_ps(add, sub, 0xAA);
    } else if (h == 2) {
        __m256 s = _mm256_permute_ps(v, 0x4E);
        __m256 add = _mm256_add_ps(v, s);
        __m256 sub = _mm256_sub_ps(v, s);
        v = _mm256_blend_ps(add, sub, 0xCC);
    } else { // h == 4
        __m256 s = _mm256_permute2f128_ps(v, v, 0x01);
        __m256 add = _mm256_add_ps(v, s);
        __m256 sub = _mm256_sub_ps(v, s);
        v = _mm256_blend_ps(add, sub, 0xF0);
    }
}

__attribute__((target("avx2,fma"))) static void rot_in_avx2(const float * x, int n, int b,
                                                            const uint8_t * signs, float * out) {
    for (int i = 0; i < n; ++i) {
        float v = x[i];
        if (signs && ((signs[i >> 3] >> (i & 7)) & 1)) v = -v;
        out[i] = v;
    }
    if (b <= 1) return;
    const __m256 sc = _mm256_set1_ps(1.0f / sqrtf((float) b));
    for (int base = 0; base < n; base += b) {
        float * y = out + base;
        int h = 1;
        for (; h < b && h < 8; h <<= 1) {
            for (int i = 0; i < b; i += 8) {
                __m256 v = _mm256_loadu_ps(y + i);
                fwht8_stage(v, h);
                _mm256_storeu_ps(y + i, v);
            }
        }
        for (; h < b; h <<= 1) {
            for (int i = 0; i < b; i += 2 * h) {
                for (int j = 0; j < h; j += 8) {
                    __m256 u = _mm256_loadu_ps(y + i + j);
                    __m256 v = _mm256_loadu_ps(y + i + j + h);
                    _mm256_storeu_ps(y + i + j, _mm256_add_ps(u, v));
                    _mm256_storeu_ps(y + i + j + h, _mm256_sub_ps(u, v));
                }
            }
        }
        for (int i = 0; i < b; i += 8) {
            __m256 v = _mm256_mul_ps(_mm256_loadu_ps(y + i), sc);
            _mm256_storeu_ps(y + i, v);
        }
    }
}

__attribute__((target("avx2"))) static void a8_quant_avx2(const float * xt, int n,
                                                          int8_t * a_out, float * amax_out) {
    const __m256 sign = _mm256_set1_ps(-0.0f);
    __m256 vmax = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_andnot_ps(sign, _mm256_loadu_ps(xt + i));
        vmax = _mm256_max_ps(vmax, v);
    }
    float tmp[8];
    _mm256_storeu_ps(tmp, vmax);
    float amax = 1e-8f;
    for (int k = 0; k < 8; ++k) if (tmp[k] > amax) amax = tmp[k];
    for (; i < n; ++i) { float v = fabsf(xt[i]); if (v > amax) amax = v; }
    const __m256 sc = _mm256_set1_ps(127.0f / amax);
    const __m256 lo = _mm256_set1_ps(-127.0f), hi = _mm256_set1_ps(127.0f);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_mul_ps(_mm256_loadu_ps(xt + i), sc);
        v = _mm256_max_ps(lo, _mm256_min_ps(hi, v));
        __m256i q = _mm256_cvtps_epi32(v); // RNE
        int32_t q32[8];
        _mm256_storeu_si256((__m256i *) q32, q);
        for (int k = 0; k < 8; ++k) a_out[i + k] = (int8_t) q32[k];
    }
    for (; i < n; ++i) {
        float v = nearbyintf(xt[i] * (127.0f / amax));
        if (v > 127.0f) v = 127.0f;
        if (v < -127.0f) v = -127.0f;
        a_out[i] = (int8_t) v;
    }
    *amax_out = amax;
}

__attribute__((target("avx2"))) static void a8_quant_blocks_avx2(const float * xt, int n,
                                                                int block, int8_t * a_out,
                                                                float * scales_out) {
    int nb = n / block;
    for (int b = 0; b < nb; ++b) {
        float amax;
        a8_quant_avx2(xt + (size_t) b * block, block, a_out + (size_t) b * block, &amax);
        scales_out[b] = amax / 127.0f;
    }
}

// Extract the L-bit state window ending at bit e (MSB-first circular stream).
// e is in [1, B], so one conditional add implements the tail-biting wrap.
static inline uint32_t state_window(const uint32_t * w, int nw, long B, long e, int L) {
    long s0 = e - L;
    if (s0 < 0) s0 += B;
    int j = (int) (s0 >> 5), off = (int) (s0 & 31);
    int j1 = (j + 1 == nw) ? 0 : j + 1;
    uint64_t comb = ((uint64_t) w[j] << 32) | w[j1];
    uint64_t mask = (L == 32) ? 0xFFFFFFFFull : ((1ull << L) - 1);
    return (uint32_t) ((comb >> (64 - off - L)) & mask);
}

static const uint32_t FITQ_SYA_K_V[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
static const uint32_t FITQ_K0_V[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
static const uint32_t FITQ_K1_V[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

// AVX2: decode one row's K values; the four steps of each tile row are packed
// into one 128-bit value word (branchless 32-bit trellis arithmetic).
__attribute__((target("avx2"))) static inline void unpack_row_avx2(
        const fitq_code_type * c, const uint32_t * streams, int K, int row, uint8_t * q) {
    const int nt_c = K / 16;
    const int tile_row = row >> 4, row_in = row & 15;
    const int ns = 64;
    for (int tc = 0; tc < nt_c; ++tc) {
        const uint32_t * w = streams + ((size_t) (tile_row * nt_c + tc)) * c->W;
        uint32_t xs[4];
        if (!c->f_bits) {
            __m128i x;
            if (c->kS == 8 && row_in != 0) {
                // kS=8: state t is 4 consecutive stream bytes starting at
                // byte t. One pshufb builds all four states of the tile row.
                uint32_t w0 = w[row_in - 1];
                uint32_t w1 = w[row_in];
                const __m128i v = _mm_set_epi32(0, 0, (int) w1, (int) w0);
                const __m128i m = _mm_setr_epi8(
                    7, 0, 1, 2, 6, 7, 0, 1, 5, 6, 7, 0, 4, 5, 6, 7);
                x = _mm_shuffle_epi8(v, m);
            } else if (c->kS == 8) {
                // Tile row 0 wraps into the tail of the circular stream.
                for (int s = 0; s < 4; ++s) {
                    int t = s;
                    xs[s] = state_window(w, c->W, (long) ns * c->kS,
                                         (long) (t + 1) * c->kS, c->L);
                }
                x = _mm_set_epi32((int) xs[3], (int) xs[2], (int) xs[1], (int) xs[0]);
            } else if (row_in == 0) {
                // First step windows wrap; use the general extractor.
                const long B = (long) ns * c->kS;
                for (int s = 0; s < 4; ++s) {
                    int t = s;
                    xs[s] = state_window(w, c->W, B, (long) (t + 1) * c->kS, c->L);
                }
                x = _mm_set_epi32((int) xs[3], (int) xs[2], (int) xs[1], (int) xs[0]);
            } else {
                // kS=10/12: four L-bit windows from a 4-word bit buffer.
                long start = (long) row_in * 4 * c->kS + c->kS - c->L;
                int j0 = (int) (start >> 5), sh = (int) (start & 31);
                int j1 = (j0 + 1 == c->W) ? 0 : j0 + 1;
                int j2 = (j0 + 2 >= c->W) ? j0 + 2 - c->W : j0 + 2;
                int j3 = (j0 + 3 >= c->W) ? j0 + 3 - c->W : j0 + 3;
                unsigned __int128 W = ((unsigned __int128) w[j0] << 96) |
                                      ((unsigned __int128) w[j1] << 64) |
                                      ((unsigned __int128) w[j2] << 32) | w[j3];
                for (int s = 0; s < 4; ++s)
                    xs[s] = (uint32_t) ((W >> (96 - sh - s * c->kS)) & 0xFFFFFFFFu);
                x = _mm_set_epi32((int) xs[3], (int) xs[2], (int) xs[1], (int) xs[0]);
            }
            __m128i k = _mm_set_epi32((int) FITQ_SYA_K_V[3], (int) FITQ_SYA_K_V[2],
                                      (int) FITQ_SYA_K_V[1], (int) FITQ_SYA_K_V[0]);
            __m128i r1 = _mm_mullo_epi32(x, k);
            __m128i r = _mm_add_epi32(
                _mm_mullo_epi32(_mm_and_si128(r1, _mm_set1_epi32((int) 0x87878787u)),
                                _mm_set1_epi32(0x11)), r1);
            _mm_storeu_si128((__m128i *) (q + tc * 16), r);
        } else {
            const long B_c = (long) ns * c->kS_c;
            const int W_c = (int) ((B_c + 31) / 32);
            const uint32_t * wf = w + W_c;
            uint32_t fs[4];
            for (int s = 0; s < 4; ++s) {
                int t = row_in * 4 + s;
                xs[s] = state_window(w, W_c, B_c, (long) (t + 1) * c->kS_c, c->L);
                fs[s] = fitq_fine_word(wf, t, c->f_bits);
            }
            __m128i x = _mm_set_epi32((int) xs[3], (int) xs[2], (int) xs[1], (int) xs[0]);
            __m128i k0 = _mm_set_epi32((int) FITQ_K0_V[3], (int) FITQ_K0_V[2],
                                       (int) FITQ_K0_V[1], (int) FITQ_K0_V[0]);
            __m128i A = _mm_mullo_epi32(x, k0);
            __m128i cv = _mm_add_epi32(_mm_and_si128(A, _mm_set1_epi32(0x0F0F0F0F)),
                                       _mm_and_si128(_mm_srli_epi32(A, 4),
                                                     _mm_set1_epi32(0x0F0F0F0F)));
            if (!c->is_q2) {
                __m128i k1 = _mm_set_epi32((int) FITQ_K1_V[3], (int) FITQ_K1_V[2],
                                           (int) FITQ_K1_V[1], (int) FITQ_K1_V[0]);
                __m128i Bv = _mm_mullo_epi32(x, k1);
                cv = _mm_add_epi32(cv, _mm_and_si128(Bv, _mm_set1_epi32(0x0F0F0F0F)));
            }
            __m128i fv = _mm_set_epi32((int) fs[3], (int) fs[2], (int) fs[1], (int) fs[0]);
            __m128i r = _mm_add_epi32(_mm_mullo_epi32(cv, _mm_set1_epi32((int) c->sc)),
                                      _mm_mullo_epi32(fv, _mm_set1_epi32((int) c->delta)));
            _mm_storeu_si128((__m128i *) (q + tc * 16), r);
        }
    }
}

__attribute__((target("avx2"))) static int32_t dot_q_a8_avx2(const uint8_t * q,
                                                             const int8_t * a, int n) {
    const __m256i mask7f = _mm256_set1_epi8(0x7F);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i acc = _mm256_setzero_si256();
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        __m256i qv = _mm256_loadu_si256((const __m256i *) (q + i));
        __m256i av = _mm256_loadu_si256((const __m256i *) (a + i));
        __m256i lo = _mm256_and_si256(qv, mask7f);
        __m256i hi = _mm256_and_si256(qv, _mm256_set1_epi8((char) 0x80));
        __m256i p_lo = _mm256_maddubs_epi16(lo, av);
        __m256i p_hi = _mm256_maddubs_epi16(hi, av);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p_lo, ones));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p_hi, ones));
    }
    int32_t lanes[8];
    _mm256_storeu_si256((__m256i *) lanes, acc);
    int32_t sum = 0;
    for (int k = 0; k < 8; ++k) sum += lanes[k];
    for (; i < n; ++i) sum += (int32_t) q[i] * (int32_t) a[i];
    return sum;
}

__attribute__((target("avx2"))) static void gemv_packed_avx2(const fitq_code_type * c,
        const uint32_t * streams, int N, int K, float unit, const uint16_t * srow,
        const int8_t * a, int32_t sum_a, float amax, float * out) {
    std::vector<uint8_t> q((size_t) K);
    for (int r = 0; r < N; ++r) {
        unpack_row_avx2(c, streams, K, r, q.data());
        int32_t acc = dot_q_a8_avx2(q.data(), a, K);
        out[r] = fitq_row_finish(acc, sum_a, c->centre256, amax, unit, fitq_f16_to_f32(srow[r]));
    }
}

// Scalar unpack for the SSE4.2 fallback host.
static inline void unpack_row_scalar(const fitq_code_type * c, const uint32_t * streams,
                                     int K, int row, uint8_t * q) {
    const int nt_c = K / 16;
    const int tile_row = row >> 4, row_in = row & 15;
    const int ns = 64;
    for (int tc = 0; tc < nt_c; ++tc) {
        const uint32_t * w = streams + ((size_t) (tile_row * nt_c + tc)) * c->W;
        if (!c->f_bits) {
            const long B = (long) ns * c->kS;
            for (int s = 0; s < 4; ++s) {
                int t = row_in * 4 + s;
                uint32_t x = state_window(w, c->W, B, (long) (t + 1) * c->kS, c->L);
                uint32_t r = fitq_word_syav(x, t);
                q[tc * 16 + s * 4 + 0] = (uint8_t) (r);
                q[tc * 16 + s * 4 + 1] = (uint8_t) (r >> 8);
                q[tc * 16 + s * 4 + 2] = (uint8_t) (r >> 16);
                q[tc * 16 + s * 4 + 3] = (uint8_t) (r >> 24);
            }
        } else {
            const long B_c = (long) ns * c->kS_c;
            const int W_c = (int) ((B_c + 31) / 32);
            const uint32_t * wf = w + W_c;
            for (int s = 0; s < 4; ++s) {
                int t = row_in * 4 + s;
                uint32_t x = state_window(w, W_c, B_c, (long) (t + 1) * c->kS_c, c->L);
                uint32_t cv = c->is_q2 ? fitq_coarse_q2(x, t) : fitq_coarse_q3(x, t);
                uint32_t fv = fitq_fine_word(wf, t, c->f_bits);
                uint32_t r = c->sc * cv + c->delta * fv;
                q[tc * 16 + s * 4 + 0] = (uint8_t) (r);
                q[tc * 16 + s * 4 + 1] = (uint8_t) (r >> 8);
                q[tc * 16 + s * 4 + 2] = (uint8_t) (r >> 16);
                q[tc * 16 + s * 4 + 3] = (uint8_t) (r >> 24);
            }
        }
    }
}

__attribute__((target("sse4.2,ssse3"))) static int32_t dot_q_a8_sse42(const uint8_t * q,
                                                                     const int8_t * a, int n) {
    const __m128i mask7f = _mm_set1_epi8(0x7F);
    const __m128i ones = _mm_set1_epi16(1);
    __m128i acc = _mm_setzero_si128();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m128i qv = _mm_loadu_si128((const __m128i *) (q + i));
        __m128i av = _mm_loadu_si128((const __m128i *) (a + i));
        __m128i lo = _mm_and_si128(qv, mask7f);
        __m128i hi = _mm_and_si128(qv, _mm_set1_epi8((char) 0x80));
        __m128i p_lo = _mm_maddubs_epi16(lo, av);
        __m128i p_hi = _mm_maddubs_epi16(hi, av);
        acc = _mm_add_epi32(acc, _mm_madd_epi16(p_lo, ones));
        acc = _mm_add_epi32(acc, _mm_madd_epi16(p_hi, ones));
    }
    int32_t lanes[4];
    _mm_storeu_si128((__m128i *) lanes, acc);
    int32_t sum = lanes[0] + lanes[1] + lanes[2] + lanes[3];
    for (; i < n; ++i) sum += (int32_t) q[i] * (int32_t) a[i];
    return sum;
}

__attribute__((target("sse4.2,ssse3"))) static void gemv_packed_sse42(const fitq_code_type * c,
        const uint32_t * streams, int N, int K, float unit, const uint16_t * srow,
        const int8_t * a, int32_t sum_a, float amax, float * out) {
    std::vector<uint8_t> q((size_t) K);
    for (int r = 0; r < N; ++r) {
        unpack_row_scalar(c, streams, K, r, q.data());
        int32_t acc = dot_q_a8_sse42(q.data(), a, K);
        out[r] = fitq_row_finish(acc, sum_a, c->centre256, amax, unit, fitq_f16_to_f32(srow[r]));
    }
}

__attribute__((target("avx2"))) static void gemv_plain8_avx2(const uint8_t * u8, int N, int K,
        const uint16_t * srow, const int8_t * a, int32_t sum_a, float amax, float * out) {
    for (int r = 0; r < N; ++r) {
        int32_t acc = dot_q_a8_avx2(u8 + (size_t) r * K, a, K);
        out[r] = fitq_row_finish(acc, sum_a, 128 * 256, amax, 1.0f, fitq_f16_to_f32(srow[r]));
    }
}

__attribute__((target("sse4.2,ssse3"))) static void gemv_plain8_sse42(const uint8_t * u8, int N, int K,
        const uint16_t * srow, const int8_t * a, int32_t sum_a, float amax, float * out) {
    for (int r = 0; r < N; ++r) {
        int32_t acc = dot_q_a8_sse42(u8 + (size_t) r * K, a, K);
        out[r] = fitq_row_finish(acc, sum_a, 128 * 256, amax, 1.0f, fitq_f16_to_f32(srow[r]));
    }
}

#endif // FITQ_X86

// ---------------------------------------------------------------- dispatch
void fitq_cpu_rot_in(const float * x, int n, int b, const uint8_t * signs, float * out) {
#if defined(FITQ_X86) && defined(__GNUC__)
    if (fitq_cpu_has_avx2()) { rot_in_avx2(x, n, b, signs, out); return; }
#endif
    rot_in_scalar(x, n, b, signs, out);
}

void fitq_cpu_a8_quant(const float * xt, int n, int8_t * a_out, float * amax_out) {
#if defined(FITQ_X86) && defined(__GNUC__)
    if (fitq_cpu_has_avx2()) { a8_quant_avx2(xt, n, a_out, amax_out); return; }
#endif
    fitq_a8_quant(xt, n, a_out, amax_out);
}

void fitq_cpu_a8_quant_blocks(const float * xt, int n, int block, int8_t * a_out,
                              float * scales_out) {
#if defined(FITQ_X86) && defined(__GNUC__)
    if (fitq_cpu_has_avx2()) { a8_quant_blocks_avx2(xt, n, block, a_out, scales_out); return; }
#endif
    fitq_a8_quant_blocks(xt, n, block, a_out, scales_out);
}

void fitq_cpu_gemv_packed(const fitq_code_type * c, const uint32_t * streams,
                          int N, int K, float unit, const uint16_t * srow,
                          const int8_t * a, int32_t sum_a, float amax, float * out) {
#if defined(FITQ_X86) && defined(__GNUC__)
    if (fitq_cpu_has_avx2()) { gemv_packed_avx2(c, streams, N, K, unit, srow, a, sum_a, amax, out); return; }
    gemv_packed_sse42(c, streams, N, K, unit, srow, a, sum_a, amax, out);
#else
    gemv_packed_scalar(c, streams, N, K, unit, srow, a, sum_a, amax, out);
#endif
}

void fitq_cpu_gemv_plain8(const uint8_t * u8, int N, int K, const uint16_t * srow,
                          const int8_t * a, int32_t sum_a, float amax, float * out) {
#if defined(FITQ_X86) && defined(__GNUC__)
    if (fitq_cpu_has_avx2()) { gemv_plain8_avx2(u8, N, K, srow, a, sum_a, amax, out); return; }
    gemv_plain8_sse42(u8, N, K, srow, a, sum_a, amax, out);
#else
    (void) u8; (void) N; (void) K; (void) srow; (void) a; (void) sum_a; (void) amax; (void) out;
#endif
}