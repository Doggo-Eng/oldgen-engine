// OG-FITQ-2: CUDA FITQ 2.0 cold-expert backend (C ABI).
//
// sm_61..sm_89: input-major 16x16 tile decode into __dp4a INT8 dots (M<=4)
// or mma.sync.m16n8k32.s32.s8.s8.s32 (M>=8). PTX on sm_89 for Blackwell
// forward-JIT. Ada L2 access-policy window gated at >= 24 MiB.
#ifndef C1_FITQ2_GPU_H
#define C1_FITQ2_GPU_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int code_index;           // 0..14 (fq0p5..fq6)
    int N, K;                 // matrix [N,K], multiples of 16
    const uint8_t * streams;  // device, input-major [K/16, N/16, 4W] bytes
    const float * s_row;      // device fp32 row scales [N]
    float unit;
    int rot_out;              // 1 or 128 (post-GEMV FWHT block)
    const uint32_t * out_signs; // device u32 LSB-first [ceil(N/32)], may be NULL
} c1_fitq2_tensor_view;

// M routed activation rows (M<=4 dp4a, M>=8 mma). d_a [M,K], sum_a/amax [M],
// d_out [M,N]. Returns 0 on success.
int c1_fitq2_gemv(const c1_fitq2_tensor_view * tv, const int8_t * d_a,
                  const int32_t * sum_a, const float * amax, int M,
                  float * d_out, void * stream);

// Standalone post-GEMV FWHT + out_signs on [M,N] row-major outputs.
int c1_fitq2_post(float * d_out, int N, int rot_out, const uint32_t * d_signs,
                  int M, void * stream);

int c1_fitq2_l2_persist(void * stream, const void * ptr, size_t bytes, int device);
void c1_fitq2_l2_reset(void * stream, int device);
int c1_fitq2_device_caps(int device, int * l2_mb, int * max_window_mb, int * has_mma);
const char * c1_fitq2_path_name(void);
unsigned long long c1_fitq2_custom_dispatches(void);
unsigned long long c1_fitq2_generic_fallbacks(void);

#ifdef __cplusplus
}
#endif
#endif