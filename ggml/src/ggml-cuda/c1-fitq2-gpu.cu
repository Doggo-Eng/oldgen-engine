// OG-FITQ-2: CUDA FITQ 2.0 cold-expert kernels.
//
// Input-major 16x16 tile decode (all 15 packed codes) straight into INT8
// dot products: __dp4a warp-per-row for M<=4 decode, mma.sync.m16n8k32 for
// M>=8 prefill/verify, then rot_out=128 post-GEMV FWHT + out_signs.
#include "c1-fitq2-gpu.h"

#include <cuda_runtime.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <mutex>
#include <string>

#define FITQ2_CUDA_CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "FITQ2_CUDA: %s -> %s\n", #x, cudaGetErrorString(e)); return -1; } } while (0)

struct fitq2_dev_code {
    int V, L, kS, W, f_bits, fam, sc, delta;
    int32_t centre256;
};

// fam: 0 v16_lin, 1 v16_tern, 2 u4_v8, 3 q2_v8, 4 q2, 5 q3, 6 q4
__constant__ static const fitq2_dev_code FITQ2_DEV_CODES[15] = {
    {16, 32,  8,  4, 0, 0, 1, 0,    384},
    {16, 32, 12,  6, 0, 1, 1, 0,    256},
    { 8, 32,  8,  8, 0, 2, 1, 0,   1920},
    { 8, 32, 10, 10, 0, 3, 1, 0,   3840},
    { 8, 32, 12, 12, 0, 3, 1, 0,   3840},
    { 4, 32,  7, 14, 0, 4, 1, 0,   3840},
    { 4, 32,  8, 16, 0, 5, 1, 0,   5760},
    { 4, 32, 10, 20, 0, 5, 1, 0,   5760},
    { 4, 32,  8, 24, 1, 4, 1, 8,   4864},
    { 4, 24,  6, 28, 2, 4, 1, 4,   5376},
    { 4, 32,  8, 32, 2, 5, 1, 4,   7296},
    { 4, 32, 10, 36, 2, 5, 1, 4,   7296},
    { 4, 32,  8, 40, 3, 5, 4, 7,  29312},
    { 4, 24,  6, 44, 4, 5, 3, 4,  24960},
    { 4, 32,  8, 48, 4, 6, 3, 4,  30720},
};

__device__ static const uint32_t FITQ2_K0_D[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
__device__ static const uint32_t FITQ2_K1_D[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

__device__ static inline uint32_t fitq2_nib(uint32_t u) {
    return (u & 0x0F0F0F0Fu) + ((u >> 4) & 0x0F0F0F0Fu);
}

__device__ static inline uint32_t fitq2_fine_d(const uint32_t * wf, int t, int f_bits) {
    if (f_bits == 0) return 0;
    if (f_bits == 1) return (wf[t >> 3] >> (t & 7)) & 0x01010101u;
    if (f_bits == 2) return (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
    if (f_bits == 4) {
        const uint32_t u = wf[t >> 1];
        return (t & 1) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
    }
    const int g = t >> 3, s = t & 7;
    const uint32_t w0 = wf[3 * g], w1 = wf[3 * g + 1];
    const uint32_t w2 = s >= 4 ? wf[3 * g + 2] : 0;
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

// Four consecutive q bytes at value index idx (multiple of 4) of a tile.
__device__ static inline uint32_t fitq2_unpack4_d(int ci, const uint32_t * __restrict__ w,
                                                  int idx) {
    const fitq2_dev_code c = FITQ2_DEV_CODES[ci];
    int t, sub;
    if (c.V == 4) { t = idx >> 2; sub = 0; }
    else if (c.V == 8) { t = idx >> 3; sub = (idx >> 2) & 1; }
    else { t = idx >> 4; sub = (idx >> 2) & 3; }
    const int wc = ((256 / c.V) * c.kS) >> 5;
    const int e = (t + 1) * c.kS;
    const int wi = (e - 1) >> 5;
    const uint32_t p_w = w[wi == 0 ? wc - 1 : wi - 1];
    const uint32_t c_w = w[wi];
    const int shift = 32 * (wi + 1) - e;
    uint32_t x = (uint32_t) ((((uint64_t) p_w << 32) | c_w) >> shift);
    if (c.L < 32) x &= (1u << c.L) - 1u;
    const uint32_t a = x * FITQ2_K0_D[t & 3];
    if (c.fam == 4 || c.fam == 5 || c.fam == 6) {
        uint32_t cv;
        if (c.fam == 4) cv = fitq2_nib(a);
        else {
            const uint32_t b = x * FITQ2_K1_D[t & 3];
            cv = c.fam == 5 ? fitq2_nib(a) + (b & 0x0F0F0F0Fu) : fitq2_nib(a) + fitq2_nib(b);
        }
        const uint32_t fv = fitq2_fine_d(w + wc, t, c.f_bits);
        return (uint32_t) c.sc * cv + (uint32_t) c.delta * fv;
    }
    if (c.fam == 2 || c.fam == 3) {
        uint32_t ws;
        if (c.fam == 2) ws = sub ? ((a >> 4) & 0x0F0F0F0Fu) : (a & 0x0F0F0F0Fu);
        else {
            const uint32_t b = x * FITQ2_K1_D[t & 3];
            ws = sub ? fitq2_nib(b) : fitq2_nib(a);
        }
        return (uint32_t) c.sc * ws;
    }
    const uint32_t src = c.fam == 1 ? a - ((a >> 1) & 0x55555555u) : a;
    return (uint32_t) c.sc * ((src >> (2 * sub)) & 0x03030303u);
}

__device__ static inline float fitq2_finish_d(int32_t acc_q, int32_t sum_a, int32_t centre256,
                                              float amax, float unit, float srow) {
    const float centre = (float) centre256 * (1.0f / 256.0f);
    return ((float) acc_q - centre * (float) sum_a) * (amax * (1.0f / 127.0f)) * unit * srow;
}

// ---------------------------------------------------------------- dp4a path
__global__ void __launch_bounds__(128) fitq2_gemv_dp4a_kernel(
        int ci, const uint8_t * __restrict__ streams, int N, int K, float unit,
        const float * __restrict__ srow, const int8_t * __restrict__ a,
        const int32_t * __restrict__ sum_a, const float * __restrict__ amax,
        float * __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int m = blockIdx.y;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;
    const fitq2_dev_code c = FITQ2_DEV_CODES[ci];
    const int tn = N >> 4;
    const int tile_row = row >> 4;
    const int row_in = row & 15;
    int32_t acc = 0;
    for (int col = lane * 4; col < K; col += 128) {
        const int tile = (col >> 4) * tn + tile_row;
        const uint32_t * w = (const uint32_t *) (streams + (size_t) tile * c.W * 4);
        const uint32_t q = fitq2_unpack4_d(ci, w, row_in * 16 + (col & 15));
        int32_t a4;
        memcpy(&a4, a + (size_t) m * K + col, 4);
        acc = __dp4a((int) (q ^ 0x80808080u), a4, acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) {
        const int32_t acc_q = acc + 128 * sum_a[m];
        out[(size_t) m * N + row] = fitq2_finish_d(acc_q, sum_a[m], c.centre256,
                                                   amax[m], unit, srow[row]);
    }
}

// ------------------------------------------------------------ Tensor Cores
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ static inline void fitq2_mma_s8(int32_t & c0, int32_t & c1, int32_t & c2, int32_t & c3,
                                           uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                           uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

__global__ void __launch_bounds__(128) fitq2_gemv_mma_kernel(
        int ci, const uint8_t * __restrict__ streams, int N, int K, float unit,
        const float * __restrict__ srow, const int8_t * __restrict__ a,
        const int32_t * __restrict__ sum_a, const float * __restrict__ amax,
        float * __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int m = blockIdx.y;
    const int row0 = (blockIdx.x * 4 + warp) * 16;
    if (row0 >= N) return;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const fitq2_dev_code c = FITQ2_DEV_CODES[ci];
    const int tn = N >> 4;
    const int tile_row = row0 >> 4;
    int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += 32) {
        const int tki = k0 >> 4;
        const uint32_t * tp0 = (const uint32_t *) (streams + (size_t) (tki * tn + tile_row) * c.W * 4);
        const uint32_t * tp1 = (const uint32_t *) (streams + (size_t) ((tki + 1) * tn + tile_row) * c.W * 4);
        const uint32_t a0 = fitq2_unpack4_d(ci, tp0, group * 16 + tig * 4);
        const uint32_t a1 = fitq2_unpack4_d(ci, tp0, (group + 8) * 16 + tig * 4);
        const uint32_t a2 = fitq2_unpack4_d(ci, tp1, group * 16 + tig * 4);
        const uint32_t a3 = fitq2_unpack4_d(ci, tp1, (group + 8) * 16 + tig * 4);
        int32_t b0, b1;
        memcpy(&b0, a + (size_t) m * K + k0 + tig * 4, 4);
        memcpy(&b1, a + (size_t) m * K + k0 + 16 + tig * 4, 4);
        const uint32_t x = 0x80808080u;
        fitq2_mma_s8(c0, c1, c2, c3, a0 ^ x, a1 ^ x, a2 ^ x, a3 ^ x,
                     (uint32_t) b0, (uint32_t) b1);
    }
    if (tig == 0) {
        const int row_a = row0 + group;
        const int row_b = row0 + group + 8;
        out[(size_t) m * N + row_a] = fitq2_finish_d(c0 + 128 * sum_a[m], sum_a[m],
            c.centre256, amax[m], unit, srow[row_a]);
        out[(size_t) m * N + row_b] = fitq2_finish_d(c2 + 128 * sum_a[m], sum_a[m],
            c.centre256, amax[m], unit, srow[row_b]);
    }
#else
    (void) ci; (void) streams; (void) N; (void) K; (void) unit; (void) srow; (void) a;
    (void) sum_a; (void) amax; (void) out;
#endif
}

// ------------------------------------------------------------- post-GEMV
__global__ void fitq2_post_kernel(float * out, int N, int rot_out,
                                  const uint32_t * __restrict__ signs) {
    extern __shared__ float sh[];
    const int m = blockIdx.x;
    float * y = out + (size_t) m * N;
    const float sc = rsqrtf((float) rot_out);
    for (int base = 0; base < N; base += rot_out) {
        for (int i = threadIdx.x; i < rot_out; i += blockDim.x) sh[i] = y[base + i];
        __syncthreads();
        for (int h = 1; h < rot_out; h <<= 1) {
            for (int i = threadIdx.x; i < rot_out / 2; i += blockDim.x) {
                const int j = (i & (h - 1)) + (i >> (__ffs(h) - 1)) * 2 * h;
                const float u = sh[j], v = sh[j + h];
                sh[j] = u + v;
                sh[j + h] = u - v;
            }
            __syncthreads();
        }
        for (int i = threadIdx.x; i < rot_out; i += blockDim.x) {
            const int row = base + i;
            float v = sh[i] * sc;
            if (signs && ((signs[row >> 5] >> (row & 31)) & 1u)) v = -v;
            y[row] = v;
        }
        __syncthreads();
    }
}

// ------------------------------------------------------------------ host
int c1_fitq2_post(float * d_out, int N, int rot_out, const uint32_t * d_signs,
                  int M, void * stream) {
    if (!d_out || N <= 0 || rot_out <= 1 || (N % rot_out) != 0) return -1;
    fitq2_post_kernel<<<M, 128, (size_t) rot_out * sizeof(float), (cudaStream_t) stream>>>(
        d_out, N, rot_out, d_signs);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

static std::mutex g_mtx;
static unsigned long long g_custom = 0, g_fallback = 0;
static std::string g_path = "uninit";

int c1_fitq2_device_caps(int device, int * l2_mb, int * max_window_mb, int * has_mma) {
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, device) != cudaSuccess) return -1;
    if (l2_mb) *l2_mb = p.l2CacheSize / (1024 * 1024);
    if (max_window_mb) *max_window_mb = (int) (p.accessPolicyMaxWindowSize / (1024 * 1024));
    if (has_mma) *has_mma = p.major >= 8 ? 1 : 0;
    return 0;
}

int c1_fitq2_l2_persist(void * stream, const void * ptr, size_t bytes, int device) {
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, device) != cudaSuccess) return 0;
    if (p.l2CacheSize < 24 * 1024 * 1024 || p.accessPolicyMaxWindowSize == 0) return 0;
    cudaStreamAttrValue attr;
    memset(&attr, 0, sizeof(attr));
    attr.accessPolicyWindow.base_ptr = (void *) ptr;
    attr.accessPolicyWindow.num_bytes = bytes < p.accessPolicyMaxWindowSize ? bytes : p.accessPolicyMaxWindowSize;
    attr.accessPolicyWindow.hitRatio = 1.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    if (cudaStreamSetAttribute((cudaStream_t) stream, cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess)
        return 0;
    return 1;
}

void c1_fitq2_l2_reset(void * stream, int device) {
    (void) device;
    cudaStreamAttrValue attr;
    memset(&attr, 0, sizeof(attr));
    attr.accessPolicyWindow.num_bytes = 0;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
    cudaStreamSetAttribute((cudaStream_t) stream, cudaStreamAttributeAccessPolicyWindow, &attr);
}

int c1_fitq2_gemv(const c1_fitq2_tensor_view * tv, const int8_t * d_a,
                  const int32_t * sum_a, const float * amax, int M,
                  float * d_out, void * stream) {
    if (!tv || tv->code_index < 0 || tv->code_index > 14 || (tv->K & 15) || (tv->N & 15) || M < 1) {
        g_fallback++;
        return -1;
    }
    int device = 0;
    FITQ2_CUDA_CHECK(cudaGetDevice(&device));
    static int cached_device = -1;
    static cudaDeviceProp cached_prop;
    if (device != cached_device) {
        FITQ2_CUDA_CHECK(cudaGetDeviceProperties(&cached_prop, device));
        cached_device = device;
    }
    const cudaDeviceProp & p = cached_prop;
    cudaStream_t st = (cudaStream_t) stream;
    std::lock_guard<std::mutex> lock(g_mtx);
    const char * force_dp4a = getenv("FITQ2_FORCE_DP4A");
    const bool use_mma = p.major >= 8 && M >= 8 && !(force_dp4a && force_dp4a[0] == '1');
    if (use_mma) {
        dim3 grid((tv->N + 63) / 64, M);
        fitq2_gemv_mma_kernel<<<grid, 128, 0, st>>>(tv->code_index, tv->streams, tv->N, tv->K,
                                                    tv->unit, tv->s_row, d_a, sum_a, amax, d_out);
        g_path = "mma.sync.m16n8k32.s8.s8.s32";
    } else {
        dim3 grid((tv->N + 3) / 4, M);
        fitq2_gemv_dp4a_kernel<<<grid, 128, 0, st>>>(tv->code_index, tv->streams, tv->N, tv->K,
                                                     tv->unit, tv->s_row, d_a, sum_a, amax, d_out);
        g_path = "__dp4a";
    }
    if (tv->rot_out > 1) {
        const int threads = 128;
        fitq2_post_kernel<<<M, threads, (size_t) tv->rot_out * sizeof(float), st>>>(
            d_out, tv->N, tv->rot_out, tv->out_signs);
    }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        fprintf(stderr, "FITQ2_CUDA: launch failed: %s\n", cudaGetErrorString(e));
        g_fallback++;
        return -1;
    }
    g_custom++;
    return 0;
}

const char * c1_fitq2_path_name(void) { return g_path.c_str(); }
unsigned long long c1_fitq2_custom_dispatches(void) { return g_custom; }
unsigned long long c1_fitq2_generic_fallbacks(void) { return g_fallback; }