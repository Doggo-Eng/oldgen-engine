// OG-FITQ-1: CUDA FITQ cold-expert backend (C ABI).
//
// sm_61/sm_70/sm_75: branchless register unpack -> __dp4a INT8 dot.
// sm_80/sm_86/sm_89: branchless register unpack -> mma.sync.m16n8k32 INT8
// Tensor Core GEMV. PTX is embedded on the highest arch (Blackwell sm_120
// forward-JIT); sm_120 is compiled natively when CUDART_VERSION >= 12080.
#ifndef C1_FITQ_GPU_H
#define C1_FITQ_GPU_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int code_index;          // 0=t2 1=t2p5 2=t3 3=t3p5 4=t4 5=t5 6=t6
    int N, K;                // matrix [N,K], both multiples of 16
    const uint32_t * streams;// device, tile-major, W words per 16x16 tile
    const uint16_t * s_row;  // device fp16 row scales [N]
    float unit;
} c1_fitq_tensor_view;

// One routed-expert GEMV: out[N] = W * a (A8 activation already rotated/quant).
// sum_a = sum of a[0..K); amax = activation amax. Returns 0 on success.
int c1_fitq_gemv(const c1_fitq_tensor_view * tv, const int8_t * d_a,
                 int32_t sum_a, float amax, float * d_out, void * stream);

// Attach an L2 persisting access-policy window to `stream` for an expert tile
// when the device reports >= 24 MiB L2 (Ada). Returns 1 if attached, 0 if not.
int c1_fitq_l2_persist(void * stream, const void * ptr, size_t bytes, int device);
void c1_fitq_l2_reset(void * stream, int device);

int c1_fitq_device_caps(int device, int * l2_mb, int * max_window_mb, int * has_mma);
const char * c1_fitq_path_name(void);

// Dispatch counters for cuda-dispatch-assert.py (custom > 0, fallback == 0).
unsigned long long c1_fitq_custom_dispatches(void);
unsigned long long c1_fitq_generic_fallbacks(void);

#ifdef __cplusplus
}
#endif
#endif