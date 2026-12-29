// OG-FITQ-1: FITQ (Apache-2.0, Morrowmake) decoder core.
//
// Portable C++11 implementation of FORMAT.md (CC BY 4.0 spec) sections 5-7 and
// 9.3: all seven code types (t2, t2p5, t3, t3p5, t4, t5, t6), all six storage
// kinds (packed, plain8, int8row, packedrow, exact, signs), the section 6.2
// branchless 32-bit SyAv word, the section 6.3 split-trellis coarse/fine word,
// fp16 row scales, sign/Hadamard rotation, and the section 9.3 integer dot
// form. No lookup tables, no data-dependent branches in the value path.
//
// Engine code is MIT. The FITQ codec notice is Apache-2.0 and is preserved in
// THIRD_PARTY_PORTS.md.
#ifndef FITQ_CODEC_H
#define FITQ_CODEC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const char * name;
    int bits_x2;     // 2 * bits per weight (t2p5 = 5)
    int V, L, kS, W; // values/step, state bits, step bits, words/256-tile
    int32_t centre256;
    int kS_c, f_bits, is_q2; // split-trellis params; f_bits == 0 monolithic
    uint32_t sc, delta;
} fitq_code_type;

extern const fitq_code_type FITQ_CODE_TYPES[7];

const fitq_code_type * fitq_code_type_by_name(const char * name);

// Section 6.2 / 6.3 value words. All u32 arithmetic wraps.
uint32_t fitq_word_syav(uint32_t x, int t);
uint32_t fitq_coarse_q2(uint32_t x, int phase);
uint32_t fitq_coarse_q3(uint32_t x, int phase);
uint32_t fitq_fine_word(const uint32_t * wf, int t, int f_bits);

// Decode one ring of nvals values (positive multiple of 32) into q[0..nvals).
void fitq_decode_ring(const fitq_code_type * c, const uint32_t * w, int nvals, uint8_t * q);
// 0 iff nvals is a positive multiple of 32 and all pad bits are zero.
int fitq_check_pad_bits(const fitq_code_type * c, const uint32_t * w, int nvals);

float fitq_f16_to_f32(uint16_t h);
uint16_t fitq_f32_to_f16(float f);

// Section 6.7: out[i] = fl32(fl32(fl32(q[i] - centre) * unit) * srow).
void fitq_q_to_weight(const fitq_code_type * c, const uint8_t * q, int n,
                      float unit, float srow, float * out);
// Section 5.2 / 5.3: out[i] = fl32(srow * fl32(u[i] - 128)).
void fitq_u8_to_weight(const uint8_t * u, int n, float srow, float * out);

// Section 5.1 packed matrix: tile-major streams -> row-major q [N*K].
void fitq_packed_to_q(const fitq_code_type * c, const uint32_t * streams,
                      int N, int K, uint8_t * q_out);
// Section 5.6 packedrow table: row-strided streams -> row-major q [R*d].
int fitq_row_words(int d, const fitq_code_type * c);
void fitq_packedrow_to_q(const fitq_code_type * c, const uint32_t * streams,
                         int R, int d, uint8_t * q_out);

// Section 7.2 original-basis reconstruction in fp64, rounded once to fp32.
// wt is row-major [rows*K] rotated-basis fp32, overwritten with original basis.
void fitq_unrotate(float * wt, int rows, int K, int rot_in, const uint8_t * sig_in,
                   int rot_out, const uint8_t * sig_out);

// Section 9.2 activation rotation R_in (signs, then had_b) in fp32.
void fitq_rot_in(const float * x, int n, int b, const uint8_t * signs, float * out);
// Section 9.2 A8 quant of one vector: amax over all n, s = 127/amax, RNE clamp.
void fitq_a8_quant(const float * xt, int n, int8_t * a_out, float * amax_out);
// Engine Block-128 A8: independent amax per 128-value block, scales per block.
void fitq_a8_quant_blocks(const float * xt, int n, int block, int8_t * a_out,
                          float * scales_out);

// Section 9.3 integer form.
int32_t fitq_dot_q_a8(const uint8_t * q, const int8_t * a, int n);
int32_t fitq_sum_a8(const int8_t * a, int n);
float fitq_row_finish(int32_t acc_q, int32_t sum_a, int32_t centre256,
                      float amax, float unit, float srow);

#ifdef __cplusplus
}
#endif
#endif // FITQ_CODEC_H