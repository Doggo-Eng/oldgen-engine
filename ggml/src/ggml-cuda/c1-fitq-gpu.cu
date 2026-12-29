// OG-FITQ-1: CUDA FITQ cold-expert kernels.
//
// Branchless 32-bit trellis unpack straight into INT8 dots:
//   - __dp4a on sm_61..sm_75 (Pascal P40 / 1080 Ti DDR3 lane, Volta, Turing)
//   - mma.sync.m16n8k32.s8.s8.s32 on sm_80/sm_86/sm_89 (A4000/A6000/Ada)
// No LUTs, no shared-memory bank conflicts: state windows are two-word
// funnel shifts, the SyAv/split-trellis value word is 1-2 multiplies.
#include "c1-fitq-gpu.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <stdio.h>
#include <string.h>

#include <mutex>
#include <string>

#define FITQ_CUDA_CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "FITQ_CUDA: %s -> %s\n", #x, cudaGetErrorString(e)); return -1; } } while (0)

struct fitq_dev_code {
    int V, L, kS, W;
    int32_t centre256;
    int kS_c, f_bits, is_q2;
    uint32_t sc, delta;
};

__constant__ static const fitq_dev_code FITQ_DEV_CODES[7] = {
    {4, 32,  8, 16, 32347, 0, 0, 0, 0u, 0u},
    {4, 32, 10, 20, 32347, 0, 0, 0, 0u, 0u},
    {4, 32, 12, 24, 32347, 0, 0, 0, 0u, 0u},
    {4, 24, 14, 28,  5376, 6, 2, 1, 1u, 4u},
    {4, 32, 16, 32,  7296, 8, 2, 0, 1u, 4u},
    {4, 32, 20, 40, 29312, 8, 3, 0, 4u, 7u},
    {4, 32, 24, 48, 28800, 8, 4, 0, 4u, 3u},
};

__device__ static const uint32_t FITQ_SYA_K_D[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
__device__ static const uint32_t FITQ_K0_D[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
__device__ static const uint32_t FITQ_K1_D[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

__device__ static inline uint32_t fitq_state_window(const uint32_t * w, int nw, long B,
                                                    long e, int L) {
    long s0 = e - L;
    if (s0 < 0) s0 += B;
    int j = (int) (s0 >> 5), off = (int) (s0 & 31);
    int j1 = (j + 1 == nw) ? 0 : j + 1;
    uint64_t comb = ((uint64_t) w[j] << 32) | w[j1];
    uint64_t mask = (L == 32) ? 0xFFFFFFFFull : ((1ull << L) - 1);
    return (uint32_t) ((comb >> (64 - off - L)) & mask);
}

__device__ static inline uint32_t fitq_fine_word_d(const uint32_t * wf, int t, int f_bits) {
    if (f_bits == 2) return (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
    if (f_bits == 4) {
        uint32_t u = wf[t >> 1];
        return (t & 1) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
    }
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

// 4 consecutive q bytes for (row, col) of a packed matrix.
__device__ static inline uint32_t fitq_unpack4_tile(int ci, const uint32_t * w,
                                                    int row_in, int s_in) {
    const fitq_dev_code c = FITQ_DEV_CODES[ci];
    const int t = row_in * 4 + s_in;
    if (!c.f_bits) {
        const long B = 64L * c.kS;
        uint32_t x = fitq_state_window(w, c.W, B, (long) (t + 1) * c.kS, c.L);
        uint32_t r1 = x * FITQ_SYA_K_D[t & 3];
        return (r1 & 0x87878787u) * 0x11u + r1;
    }
    const long B_c = 64L * c.kS_c;
    const int W_c = (int) ((B_c + 31) / 32);
    uint32_t x = fitq_state_window(w, W_c, B_c, (long) (t + 1) * c.kS_c, c.L);
    uint32_t A = x * FITQ_K0_D[t & 3];
    uint32_t cv = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
    if (!c.is_q2) {
        uint32_t Bv = x * FITQ_K1_D[t & 3];
        cv += Bv & 0x0F0F0F0Fu;
    }
    uint32_t fv = fitq_fine_word_d(w + W_c, t, c.f_bits);
    return c.sc * cv + c.delta * fv;
}

__device__ static inline uint32_t fitq_unpack4(int ci, const uint32_t * streams,
                                               int K, int row, int col) {
    const fitq_dev_code c = FITQ_DEV_CODES[ci];
    const int nt_c = K >> 4;
    const int tile = (row >> 4) * nt_c + (col >> 4);
    const uint32_t * w = streams + (size_t) tile * c.W;
    return fitq_unpack4_tile(ci, w, row & 15, (col >> 2) & 3);
}

__device__ static inline float fitq_finish_d(int32_t acc_q, int32_t sum_a, int32_t centre256,
                                             float amax, float unit, float srow) {
    int64_t v = (int64_t) 256 * acc_q - (int64_t) centre256 * sum_a;
    float f = (float) v;
    f = f * (amax / 127.0f);
    f = f * unit;
    f = f * srow;
    return f / 256.0f;
}

// ---------------------------------------------------------------- dp4a path
__global__ void __launch_bounds__(128) fitq_gemv_dp4a_kernel(
        int ci, const uint32_t * __restrict__ streams, int N, int K, float unit,
        const uint16_t * __restrict__ srow, const int8_t * __restrict__ a,
        int32_t sum_a, float amax, float * __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= N) return;
    const int steps = K >> 2;
    int32_t acc = 0;
    for (int s = lane; s < steps; s += 32) {
        int col = s << 2;
        uint32_t q = fitq_unpack4(ci, streams, K, row, col);
        int32_t a4;
        memcpy(&a4, a + col, 4);
        acc = __dp4a((int) (q ^ 0x80808080u), a4, acc); // (q-128) . a
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) {
        const fitq_dev_code c = FITQ_DEV_CODES[ci];
        int32_t acc_q = acc + 128 * sum_a;
        float sr = __half2float(__ushort_as_half(srow[row]));
        out[row] = fitq_finish_d(acc_q, sum_a, c.centre256, amax, unit, sr);
    }
}

// ------------------------------------------------------------ Tensor Cores
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ static inline void fitq_mma_s8(int32_t & c0, int32_t & c1, int32_t & c2, int32_t & c3,
                                          uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                          uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

__global__ void __launch_bounds__(128) fitq_gemv_mma_kernel(
        int ci, const uint32_t * __restrict__ streams, int N, int K, float unit,
        const uint16_t * __restrict__ srow, const int8_t * __restrict__ a,
        int32_t sum_a, float amax, float * __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row0 = (blockIdx.x * 4 + warp) * 16;
    if (row0 >= N) return;
    const int group = lane >> 2;   // 0..7: row within 16 / B column
    const int tig = lane & 3;      // 0..3: 4-byte group within 16
    __shared__ uint32_t sh_tiles[4][96]; // two 16x16 tiles per warp
    const fitq_dev_code c = FITQ_DEV_CODES[ci];
    const int nt_c = K >> 4;
    const int tile_row = row0 >> 4;
    int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    for (int k0 = 0; k0 < K; k0 += 32) {
        const int tc0 = k0 >> 4;
        const uint32_t * tp = streams + (size_t) (tile_row * nt_c + tc0) * c.W;
        for (int i = lane; i < 2 * c.W; i += 32) sh_tiles[warp][i] = tp[i];
        __syncwarp();
        uint32_t a0 = fitq_unpack4_tile(ci, sh_tiles[warp], group, tig);
        uint32_t a1 = fitq_unpack4_tile(ci, sh_tiles[warp], group + 8, tig);
        uint32_t a2 = fitq_unpack4_tile(ci, sh_tiles[warp] + c.W, group, tig);
        uint32_t a3 = fitq_unpack4_tile(ci, sh_tiles[warp] + c.W, group + 8, tig);
        int32_t b0, b1;
        memcpy(&b0, a + k0 + tig * 4, 4);
        memcpy(&b1, a + k0 + 16 + tig * 4, 4);
        const uint32_t x = 0x80808080u;
        fitq_mma_s8(c0, c1, c2, c3, a0 ^ x, a1 ^ x, a2 ^ x, a3 ^ x,
                    (uint32_t) b0, (uint32_t) b1);
    }
    // All 8 B columns hold the same activation, so every C column is the dot.
    if (tig == 0) {
        const fitq_dev_code c = FITQ_DEV_CODES[ci];
        float sr0 = __half2float(__ushort_as_half(srow[row0 + group]));
        float sr1 = __half2float(__ushort_as_half(srow[row0 + group + 8]));
        out[row0 + group]     = fitq_finish_d(c0 + 128 * sum_a, sum_a, c.centre256, amax, unit, sr0);
        out[row0 + group + 8] = fitq_finish_d(c2 + 128 * sum_a, sum_a, c.centre256, amax, unit, sr1);
    }
#else
    (void) ci; (void) streams; (void) N; (void) K; (void) unit; (void) srow; (void) a;
    (void) sum_a; (void) amax; (void) out;
#endif
}

// ------------------------------------------------------------------ host
static std::mutex g_mtx;
static unsigned long long g_custom = 0, g_fallback = 0;
static std::string g_path = "uninit";

int c1_fitq_device_caps(int device, int * l2_mb, int * max_window_mb, int * has_mma) {
    cudaDeviceProp p;
    cudaError_t e = cudaGetDeviceProperties(&p, device);
    if (e != cudaSuccess) return -1;
    if (l2_mb) *l2_mb = p.l2CacheSize / (1024 * 1024);
    if (max_window_mb) *max_window_mb = (int) (p.accessPolicyMaxWindowSize / (1024 * 1024));
    if (has_mma) *has_mma = (p.major >= 8) ? 1 : 0;
    return 0;
}

int c1_fitq_l2_persist(void * stream, const void * ptr, size_t bytes, int device) {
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

void c1_fitq_l2_reset(void * stream, int device) {
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, device) != cudaSuccess) return;
    cudaStreamAttrValue attr;
    memset(&attr, 0, sizeof(attr));
    attr.accessPolicyWindow.num_bytes = 0;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
    cudaStreamSetAttribute((cudaStream_t) stream, cudaStreamAttributeAccessPolicyWindow, &attr);
}

int c1_fitq_gemv(const c1_fitq_tensor_view * tv, const int8_t * d_a,
                 int32_t sum_a, float amax, float * d_out, void * stream) {
    if (!tv || tv->code_index < 0 || tv->code_index > 6 || (tv->K & 15) || (tv->N & 15)) {
        g_fallback++;
        return -1;
    }
    int device = 0;
    FITQ_CUDA_CHECK(cudaGetDevice(&device));
    static int cached_device = -1;
    static cudaDeviceProp cached_prop;
    if (device != cached_device) {
        FITQ_CUDA_CHECK(cudaGetDeviceProperties(&cached_prop, device));
        cached_device = device;
    }
    const cudaDeviceProp & p = cached_prop;
    cudaStream_t st = (cudaStream_t) stream;
    std::lock_guard<std::mutex> lock(g_mtx);
    const char * force_dp4a = getenv("FITQ_FORCE_DP4A");
    if (p.major >= 8 && !(force_dp4a && force_dp4a[0] == '1')) {
        dim3 grid((tv->N + 63) / 64);
        fitq_gemv_mma_kernel<<<grid, 128, 0, st>>>(tv->code_index, tv->streams, tv->N, tv->K,
                                                   tv->unit, tv->s_row, d_a, sum_a, amax, d_out);
        g_path = "mma.sync.m16n8k32.s8.s8.s32";
    } else {
        dim3 grid((tv->N + 3) / 4);
        fitq_gemv_dp4a_kernel<<<grid, 128, 0, st>>>(tv->code_index, tv->streams, tv->N, tv->K,
                                                    tv->unit, tv->s_row, d_a, sum_a, amax, d_out);
        g_path = "__dp4a";
    }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        fprintf(stderr, "FITQ_CUDA: launch failed: %s\n", cudaGetErrorString(e));
        g_fallback++;
        return -1;
    }
    g_custom++;
    return 0;
}

const char * c1_fitq_path_name(void) { return g_path.c_str(); }
unsigned long long c1_fitq_custom_dispatches(void) { return g_custom; }
unsigned long long c1_fitq_generic_fallbacks(void) { return g_fallback; }