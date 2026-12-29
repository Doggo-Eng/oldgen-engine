// OG-FITQ-1: FITQ decoder core (portable scalar reference).
#include "fitq-codec.h"

#include <math.h>
#include <string.h>

#include <vector>

const fitq_code_type FITQ_CODE_TYPES[7] = {
    // name    bits_x2 V   L  kS  W   centre256  kS_c f_bits is_q2 sc delta
    {"t2",     4,      4, 32,  8, 16, 32347,     0, 0, 0, 0u, 0u},
    {"t2p5",   5,      4, 32, 10, 20, 32347,     0, 0, 0, 0u, 0u},
    {"t3",     6,      4, 32, 12, 24, 32347,     0, 0, 0, 0u, 0u},
    {"t3p5",   7,      4, 24, 14, 28,  5376,     6, 2, 1, 1u, 4u},
    {"t4",     8,      4, 32, 16, 32,  7296,     8, 2, 0, 1u, 4u},
    {"t5",    10,      4, 32, 20, 40, 29312,     8, 3, 0, 4u, 7u},
    {"t6",    12,      4, 32, 24, 48, 28800,     8, 4, 0, 4u, 3u},
};

const fitq_code_type * fitq_code_type_by_name(const char * name) {
    for (int i = 0; i < 7; ++i) {
        const char * a = FITQ_CODE_TYPES[i].name;
        const char * b = name;
        while (*a && *a == *b) { ++a; ++b; }
        if (*a == 0 && *b == 0) return &FITQ_CODE_TYPES[i];
    }
    return NULL;
}

static const uint32_t FITQ_SYA_K[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
static const uint32_t FITQ_K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
static const uint32_t FITQ_K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

uint32_t fitq_word_syav(uint32_t x, int t) {
    uint32_t r1 = x * FITQ_SYA_K[t & 3];
    return (r1 & 0x87878787u) * 0x11u + r1;
}

uint32_t fitq_coarse_q2(uint32_t x, int phase) {
    uint32_t A = x * FITQ_K0[phase & 3];
    return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
}

uint32_t fitq_coarse_q3(uint32_t x, int phase) {
    uint32_t A = x * FITQ_K0[phase & 3];
    uint32_t B = x * FITQ_K1[phase & 3];
    return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
}

uint32_t fitq_fine_word(const uint32_t * wf, int t, int f_bits) {
    if (f_bits == 2) return (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
    if (f_bits == 3) {
        int g = t >> 3, s = t & 7;
        switch (s) {
            case 0: return wf[3 * g + 0] & 0x07070707u;
            case 1: return (wf[3 * g + 0] >> 3) & 0x07070707u;
            case 2: return wf[3 * g + 1] & 0x07070707u;
            case 3: return (wf[3 * g + 1] >> 3) & 0x07070707u;
            case 4: return wf[3 * g + 2] & 0x07070707u;
            case 5: return (wf[3 * g + 2] >> 3) & 0x07070707u;
            case 6: return ((wf[3 * g + 0] >> 6) & 0x03030303u) | ((wf[3 * g + 1] >> 4) & 0x04040404u);
            default: return ((wf[3 * g + 1] >> 7) & 0x01010101u) | ((wf[3 * g + 2] >> 5) & 0x06060606u);
        }
    }
    if (f_bits == 4) {
        uint32_t u = wf[t >> 1];
        return (t & 1) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
    }
    return 0u;
}

// Stream bit x of a B-bit MSB-first circular stream (FORMAT.md 6.6).
static uint32_t fitq_stream_bit(const uint32_t * w, long B, long x) {
    x %= B;
    if (x < 0) x += B;
    return (w[x >> 5] >> (31 - (x & 31))) & 1u;
}

static uint32_t fitq_window(const uint32_t * w, long B, long e, int L) {
    uint32_t s = 0;
    for (int i = 0; i < L; ++i) s = (s << 1) | fitq_stream_bit(w, B, e - L + i);
    return s;
}

int fitq_check_pad_bits(const fitq_code_type * c, const uint32_t * w, int nvals) {
    if (nvals <= 0 || (nvals & 31)) return 3;
    int n_steps = nvals / c->V;
    if (c->f_bits) {
        long B_c = (long) n_steps * c->kS_c;
        int W_c = (int) ((B_c + 31L) / 32L);
        int cpad = (int) (32L * W_c - B_c);
        return (cpad && (w[W_c - 1] & ((1u << cpad) - 1u))) ? 1 : 0;
    }
    long B = (long) n_steps * c->kS;
    int nw = (int) ((B + 31L) / 32L);
    int pad = (int) (32L * nw - B);
    return (pad && (w[nw - 1] & ((1u << pad) - 1u))) ? 1 : 0;
}

void fitq_decode_ring(const fitq_code_type * c, const uint32_t * w, int nvals, uint8_t * q) {
    int n_steps = nvals / c->V;
    if (c->f_bits) {
        long B_c = (long) n_steps * c->kS_c;
        int W_c = (int) ((B_c + 31L) / 32L);
        const uint32_t * wf = w + W_c;
        for (int t = 0; t < n_steps; ++t) {
            uint32_t x = fitq_window(w, B_c, (long) (t + 1) * c->kS_c, c->L);
            uint32_t cv = c->is_q2 ? fitq_coarse_q2(x, t) : fitq_coarse_q3(x, t);
            uint32_t fv = fitq_fine_word(wf, t, c->f_bits);
            uint32_t r = c->sc * cv + c->delta * fv;
            for (int v = 0; v < 4; ++v) q[4 * t + v] = (uint8_t) (r >> (8 * v));
        }
        return;
    }
    long B = (long) n_steps * c->kS;
    for (int t = 0; t < n_steps; ++t) {
        uint32_t r = fitq_word_syav(fitq_window(w, B, (long) (t + 1) * c->kS, c->L), t);
        for (int v = 0; v < c->V; ++v) q[t * c->V + v] = (uint8_t) (r >> (8 * v));
    }
}

float fitq_f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t) (h >> 15) << 31;
    uint32_t e = (h >> 10) & 31u;
    uint32_t m = h & 1023u;
    uint32_t f;
    if (e == 31) f = s | 0x7F800000u | (m << 13);
    else if (e) f = s | ((e + 112) << 23) | (m << 13);
    else if (!m) f = s;
    else {
        e = 113;
        while (!(m & 1024u)) { m <<= 1; e--; }
        f = s | (e << 23) | ((m & 1023u) << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return out;
}

uint16_t fitq_f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t s = (x >> 16) & 0x8000u;
    int32_t e = (int32_t) ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t m = x & 0x7FFFFFu;
    if (e >= 31) return (uint16_t) (s | 0x7C00u | (m ? 0x200u : 0u));
    if (e <= 0) {
        if (e < -10) return (uint16_t) s;
        m |= 0x800000u;
        uint32_t shift = (uint32_t) (14 - e);
        uint32_t half = 1u << (shift - 1);
        uint32_t mm = m >> shift;
        if ((m & ((1u << shift) - 1)) > half || ((m & ((1u << shift) - 1)) == half && (mm & 1))) ++mm;
        return (uint16_t) (s | mm);
    }
    uint32_t half = 0x1000u;
    uint32_t mm = m >> 13;
    if ((m & 0x1FFFu) > half || ((m & 0x1FFFu) == half && (mm & 1))) {
        ++mm;
        if (mm == 0x400u) { mm = 0; ++e; if (e >= 31) return (uint16_t) (s | 0x7C00u); }
    }
    return (uint16_t) (s | ((uint32_t) e << 10) | mm);
}

void fitq_q_to_weight(const fitq_code_type * c, const uint8_t * q, int n,
                      float unit, float srow, float * out) {
    const float centre = (float) ((double) c->centre256 / 256.0);
    for (int i = 0; i < n; ++i) {
        float v = (float) ((float) ((float) q[i] - centre) * unit);
        out[i] = (float) (v * srow);
    }
}

void fitq_u8_to_weight(const uint8_t * u, int n, float srow, float * out) {
    for (int i = 0; i < n; ++i) {
        out[i] = (float) (srow * (float) ((float) u[i] - 128.0f));
    }
}

void fitq_packed_to_q(const fitq_code_type * c, const uint32_t * streams,
                      int N, int K, uint8_t * q_out) {
    const int nt_r = N / 16, nt_c = K / 16;
    std::vector<uint8_t> tile(256);
    for (int ti = 0; ti < nt_r; ++ti) {
        for (int tj = 0; tj < nt_c; ++tj) {
            const uint32_t * w = streams + ((size_t) (ti * nt_c + tj)) * c->W;
            fitq_decode_ring(c, w, 256, tile.data());
            for (int p = 0; p < 256; ++p) {
                q_out[(size_t) (ti * 16 + p / 16) * K + tj * 16 + (p % 16)] = tile[p];
            }
        }
    }
}

int fitq_row_words(int d, const fitq_code_type * c) {
    int nfull = d / 256, r = d % 256;
    return nfull * c->W + (r ? (int) (((long) (r / c->V) * c->kS + 31) / 32) : 0);
}

void fitq_packedrow_to_q(const fitq_code_type * c, const uint32_t * streams,
                         int R, int d, uint8_t * q_out) {
    int nfull = d / 256, r = d % 256;
    int stride = fitq_row_words(d, c);
    std::vector<uint8_t> piece(256);
    for (int row = 0; row < R; ++row) {
        const uint32_t * w = streams + (size_t) row * stride;
        int col = 0;
        for (int p = 0; p < nfull; ++p) {
            fitq_decode_ring(c, w + p * c->W, 256, piece.data());
            memcpy(q_out + (size_t) row * d + col, piece.data(), 256);
            col += 256;
        }
        if (r) {
            fitq_decode_ring(c, w + nfull * c->W, r, piece.data());
            memcpy(q_out + (size_t) row * d + col, piece.data(), (size_t) r);
        }
    }
}

// fp64 Sylvester Hadamard of one vector of n values, blocks of b, then /sqrt(b).
static void fitq_had_b_f64(double * x, int n, int b) {
    if (b <= 1) return;
    for (int base = 0; base < n; base += b) {
        double * y = x + base;
        for (int h = 1; h < b; h <<= 1) {
            for (int i = 0; i < b; i += 2 * h) {
                for (int j = 0; j < h; ++j) {
                    double u = y[i + j], v = y[i + j + h];
                    y[i + j] = u + v;
                    y[i + j + h] = u - v;
                }
            }
        }
        const double sc = 1.0 / sqrt((double) b);
        for (int i = 0; i < b; ++i) y[i] *= sc;
    }
}

void fitq_unrotate(float * wt, int rows, int K, int rot_in, const uint8_t * sig_in,
                   int rot_out, const uint8_t * sig_out) {
    std::vector<double> x((size_t) rows * K);
    for (size_t i = 0; i < x.size(); ++i) x[i] = (double) wt[i];
    if (rot_in > 1) {
        for (int r = 0; r < rows; ++r) {
            double * row = x.data() + (size_t) r * K;
            fitq_had_b_f64(row, K, rot_in);
            if (sig_in) {
                for (int j = 0; j < K; ++j) {
                    if ((sig_in[j >> 3] >> (j & 7)) & 1) row[j] = -row[j];
                }
            }
        }
    }
    if (rot_out > 1) {
        std::vector<double> col(rows);
        for (int j = 0; j < K; ++j) {
            for (int r = 0; r < rows; ++r) col[r] = x[(size_t) r * K + j];
            fitq_had_b_f64(col.data(), rows, rot_out);
            if (sig_out) {
                for (int r = 0; r < rows; ++r) {
                    if ((sig_out[r >> 3] >> (r & 7)) & 1) col[r] = -col[r];
                }
            }
            for (int r = 0; r < rows; ++r) x[(size_t) r * K + j] = col[r];
        }
    }
    for (size_t i = 0; i < x.size(); ++i) wt[i] = (float) x[i];
}

void fitq_rot_in(const float * x, int n, int b, const uint8_t * signs, float * out) {
    for (int i = 0; i < n; ++i) {
        float v = x[i];
        if (signs && ((signs[i >> 3] >> (i & 7)) & 1)) v = -v;
        out[i] = v;
    }
    if (b <= 1) return;
    const float sc = 1.0f / sqrtf((float) b);
    for (int base = 0; base < n; base += b) {
        float * y = out + base;
        for (int h = 1; h < b; h <<= 1) {
            for (int i = 0; i < b; i += 2 * h) {
                for (int j = 0; j < h; ++j) {
                    float u = y[i + j], v = y[i + j + h];
                    y[i + j] = u + v;
                    y[i + j + h] = u - v;
                }
            }
        }
        for (int i = 0; i < b; ++i) y[i] = y[i] * sc;
    }
}

void fitq_a8_quant(const float * xt, int n, int8_t * a_out, float * amax_out) {
    float amax = 1e-8f;
    for (int i = 0; i < n; ++i) {
        float a = fabsf(xt[i]);
        if (a > amax) amax = a;
    }
    const float s = 127.0f / amax;
    for (int i = 0; i < n; ++i) {
        float v = nearbyintf(xt[i] * s);
        if (v > 127.0f) v = 127.0f;
        if (v < -127.0f) v = -127.0f;
        a_out[i] = (int8_t) v;
    }
    *amax_out = amax;
}

void fitq_a8_quant_blocks(const float * xt, int n, int block, int8_t * a_out,
                          float * scales_out) {
    int nb = n / block;
    for (int b = 0; b < nb; ++b) {
        float amax = 1e-8f;
        for (int i = 0; i < block; ++i) {
            float a = fabsf(xt[b * block + i]);
            if (a > amax) amax = a;
        }
        const float s = 127.0f / amax;
        for (int i = 0; i < block; ++i) {
            float v = nearbyintf(xt[b * block + i] * s);
            if (v > 127.0f) v = 127.0f;
            if (v < -127.0f) v = -127.0f;
            a_out[b * block + i] = (int8_t) v;
        }
        scales_out[b] = amax / 127.0f;
    }
}

int32_t fitq_dot_q_a8(const uint8_t * q, const int8_t * a, int n) {
    int32_t acc = 0;
    for (int i = 0; i < n; ++i) acc += (int32_t) q[i] * (int32_t) a[i];
    return acc;
}

int32_t fitq_sum_a8(const int8_t * a, int n) {
    int32_t s = 0;
    for (int i = 0; i < n; ++i) s += a[i];
    return s;
}

float fitq_row_finish(int32_t acc_q, int32_t sum_a, int32_t centre256,
                      float amax, float unit, float srow) {
    int64_t v = (int64_t) 256 * acc_q - (int64_t) centre256 * sum_a;
    float f = (float) v;
    f = (float) (f * (float) (amax / 127.0f));
    f = (float) (f * unit);
    f = (float) (f * srow);
    return (float) (f / 256.0f);
}