// OG-FITQ-2B fitq2-encoder: local FITQ 2.0 fq1p75/fq2p5 sidecar tile encoder.
//
// Reads DS-1214 L04 top-32 routed experts (MXFP4) from the read-only GGUF,
// rotates (sign+FWHT block 128), scales per row, and runs a tail-biting beam
// search (keep=256) per 16x16 tile on 2x RTX A4000. Writes a FITQ 2.0
// input_major sidecar (fitq_manifest.json + safetensors) readable by the
// OG-FITQ-2 reader on branch og-fitq-2.
#include "fitq2-codec.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <omp.h>

#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

extern "C" {
#include "sha256.h"
}
#include "ggml.h"
#include "ggml-impl.h"

// ---------------------------------------------------------------- GGUF
struct GgufTensor { std::string name; uint32_t type = 0, nd = 0; uint64_t dims[4] = {1,1,1,1}; uint64_t offset = 0; };
struct GgufShard {
    std::string path;
    const uint8_t * map = nullptr;
    size_t map_len = 0;
    uint64_t data_offset = 0;
    std::vector<GgufTensor> tensors;
};
static uint32_t rd_u32(FILE * f) { uint32_t v = 0; if (fread(&v, 4, 1, f) != 1) exit(2); return v; }
static uint64_t rd_u64(FILE * f) { uint64_t v = 0; if (fread(&v, 8, 1, f) != 1) exit(2); return v; }
static uint16_t rd_u16(FILE * f) { uint16_t v = 0; if (fread(&v, 2, 1, f) != 1) exit(2); return v; }
static uint8_t rd_u8(FILE * f) { uint8_t v = 0; if (fread(&v, 1, 1, f) != 1) exit(2); return v; }
static std::string rd_str(FILE * f) { uint64_t n = rd_u64(f); std::string s(n, '\0'); if (n && fread(&s[0], 1, n, f) != n) exit(2); return s; }

static bool parse_shard(const std::string & path, GgufShard & sh) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) return false;
    char magic[4];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "GGUF", 4) != 0) { fclose(f); return false; }
    rd_u32(f);
    const uint64_t n_tens = rd_u64(f), n_kv = rd_u64(f);
    uint32_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string k = rd_str(f);
        const uint32_t vt = rd_u32(f);
        switch (vt) {
            case 0: case 1: case 7: rd_u8(f); break;
            case 2: case 3: rd_u16(f); break;
            case 4: case 5: case 6: { uint32_t v = rd_u32(f); if (k == "general.alignment") alignment = v; break; }
            case 8: rd_str(f); break;
            case 9: {
                const uint32_t at = rd_u32(f); const uint64_t n = rd_u64(f);
                if (at == 8) { for (uint64_t j = 0; j < n; ++j) rd_str(f); }
                else { size_t sz = (at == 2 || at == 3) ? 2 : (at == 4 || at == 5 || at == 6) ? 4 : (at >= 10 && at <= 12) ? 8 : 1; fseek(f, (long) (n * sz), SEEK_CUR); }
                break;
            }
            case 10: case 11: case 12: rd_u64(f); break;
            default: fclose(f); return false;
        }
    }
    sh.tensors.clear();
    sh.tensors.reserve(n_tens);
    for (uint64_t i = 0; i < n_tens; ++i) {
        GgufTensor t;
        t.name = rd_str(f);
        t.nd = rd_u32(f);
        for (uint32_t d = 0; d < t.nd; ++d) t.dims[d] = rd_u64(f);
        t.type = rd_u32(f);
        t.offset = rd_u64(f);
        sh.tensors.push_back(std::move(t));
    }
    const long pos = ftell(f);
    sh.data_offset = (uint64_t) (((pos + alignment - 1) / alignment) * alignment);
    fclose(f);
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return false; }
    void * m = mmap(nullptr, (size_t) st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m == MAP_FAILED) return false;
    sh.map = (const uint8_t *) m;
    sh.map_len = (size_t) st.st_size;
    sh.path = path;
    return true;
}

// ---------------------------------------------------------------- MXFP4
static const int8_t KV_MXFP4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
static inline float e8m0_half(uint8_t x) {
    uint32_t bits;
    if (x < 2) bits = 0x00200000u << x;
    else bits = (uint32_t) (x - 1) << 23;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}
static void dequant_mxfp4(const uint8_t * src, float * dst, int64_t n) {
    const int nb = (int) (n / 32);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < nb; ++i) {
        const uint8_t * blk = src + (size_t) i * 17;
        const float d = e8m0_half(blk[0]);
        const uint8_t * qs = blk + 1;
        for (int j = 0; j < 16; ++j) {
            dst[i * 32 + j] = KV_MXFP4[qs[j] & 0xF] * d;
            dst[i * 32 + j + 16] = KV_MXFP4[qs[j] >> 4] * d;
        }
    }
}

// ---------------------------------------------------------------- rotation
static uint32_t xorshift32(uint32_t & s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
struct SignVec {
    int n = 0;
    std::vector<uint32_t> bits;
    void init(int n_, uint32_t seed) {
        n = n_;
        bits.assign((n + 31) / 32, 0);
        uint32_t s = seed ? seed : 0x9E3779B9u;
        for (int i = 0; i < n; ++i) {
            if (xorshift32(s) & 1u) bits[i / 32] |= 1u << (i % 32);
        }
    }
    int get(int i) const { return (bits[i / 32] >> (i % 32)) & 1; }
};
static void fwht128(float * x) {
    for (int h = 1; h < 128; h <<= 1)
        for (int i = 0; i < 128; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                const float a = x[j], b = x[j + h];
                x[j] = a + b; x[j + h] = a - b;
            }
    const float sc = 1.0f / sqrtf(128.0f);
    for (int j = 0; j < 128; ++j) x[j] *= sc;
}
// Forward: W~ = W S H on the input side (sign then FWHT per row block).
static void rotate_input(float * w, int N, int K, const SignVec & sgn) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < N; ++r) {
        float * row = w + (size_t) r * K;
        for (int b = 0; b < K; b += 128) {
            for (int j = 0; j < 128; ++j) if (sgn.get(b + j)) row[b + j] = -row[b + j];
            fwht128(row + b);
        }
    }
}
// Forward: W~ = H S W on the output side (row sign then FWHT across rows).
static void rotate_output(float * w, int N, int K, const SignVec & sgn) {
    std::vector<float> tmp((size_t) 128 * K);
    for (int r0 = 0; r0 < N; r0 += 128) {
        #pragma omp parallel for schedule(static)
        for (int k = 0; k < K; ++k) {
            for (int i = 0; i < 128; ++i) {
                float v = w[(size_t) (r0 + i) * K + k];
                tmp[(size_t) k * 128 + i] = sgn.get(r0 + i) ? -v : v;
            }
            fwht128(&tmp[(size_t) k * 128]);
        }
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < 128; ++i)
            for (int k = 0; k < K; ++k) w[(size_t) (r0 + i) * K + k] = tmp[(size_t) k * 128 + i];
    }
}

// ---------------------------------------------------------------- beam
#define KEEP 256
#define MAX_M 2
#define MAX_CANDS (KEEP * MAX_M)
struct Cand { uint32_t cost; uint16_t parent; uint16_t neu; };
__device__ __constant__ uint32_t D_K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
__device__ __constant__ uint32_t D_K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
__device__ __forceinline__ uint32_t dec_cv(uint32_t x, int phase, int fam) {
    const uint32_t a = x * D_K0[phase];
    uint32_t cv = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
    if (fam == 1) { const uint32_t b = x * D_K1[phase]; cv += b & 0x0F0F0F0Fu; }
    return cv;
}
template<int M>
__device__ __forceinline__ void local_top(uint32_t c, uint16_t neu, uint32_t * bc, uint16_t * bn) {
    if (M == 1) { if (c < bc[0]) { bc[0] = c; bn[0] = neu; } return; }
    if (c < bc[M - 1]) {
        int p = M - 1;
        while (p > 0 && bc[p - 1] > c) { bc[p] = bc[p - 1]; bn[p] = bn[p - 1]; --p; }
        bc[p] = c; bn[p] = neu;
    }
}
// Tail-biting beam. Initial state 0; last 32 emitted bits forced to 0.
// Cheap greedy prepass: one path per tile, returns the final 32-bit state
// (the tile's tail bits). The full beam then starts and ends in this state,
// so the stream is tail-biting consistent without forcing zeros.
template<int KS, int FAM, int CHILD_STRIDE>
__global__ void greedy_tail_kernel(const uint8_t * __restrict__ target, int tiles,
                                   uint32_t * __restrict__ tail_state) {
    const int tile = blockIdx.x * blockDim.x + threadIdx.x;
    if (tile >= tiles) return;
    const uint8_t * tgt = target + (size_t) tile * 256;
    const int nchild = 1 << KS;
    uint32_t x = 0;
    for (int step = 0; step < 64; ++step) {
        const int phase = step & 3;
        const uint32_t t4 = *(const uint32_t *)(tgt + 4 * step);
        uint32_t best = 0xFFFFFFFFu, best_neu = 0;
        const uint32_t off = (x * 2654435761u) & (nchild - 1);
        for (int k = 0; k < nchild / CHILD_STRIDE; ++k) {
            const uint32_t neu = (k * 2654435761u + off) & (nchild - 1);
            const uint32_t xp = (x << KS) | neu;
            const uint32_t cv = dec_cv(xp, phase, FAM);
            const uint32_t d = __vsub4(cv, t4);
            const uint32_t c = (uint32_t) __dp4a((int) d, (int) d, 0);
            if (c < best) { best = c; best_neu = neu; }
        }
        x = (x << KS) | best_neu;
    }
    tail_state[tile] = x;
}

// Beam-16 tail prepass: better tail state than greedy for ~1/16 of full cost.
#define TB 16
template<int KS, int FAM, int CHILD_STRIDE>
__global__ void tail_beam_kernel(const uint8_t * __restrict__ target, int tiles,
                                 uint32_t * __restrict__ tail_state) {
    __shared__ uint32_t sh_state[TB];
    __shared__ uint32_t sh_cost[TB];
    __shared__ Cand sh_cand[TB * 2];
    const int tile = blockIdx.x;
    const int tid = threadIdx.x;
    const uint8_t * tgt = target + (size_t) tile * 256;
    const int nchild = 1 << KS;
    sh_state[tid] = 0;
    sh_cost[tid] = tid == 0 ? 0u : 0xFFFFFFFFu;
    __syncthreads();
    for (int step = 0; step < 64; ++step) {
        const int phase = step & 3;
        const uint32_t t4 = *(const uint32_t *)(tgt + 4 * step);
        const uint32_t base = sh_cost[tid];
        const uint32_t x = sh_state[tid];
        uint32_t bc[2] = {0xFFFFFFFFu, 0xFFFFFFFFu};
        uint16_t bn[2] = {0, 0};
        if (base != 0xFFFFFFFFu) {
            const uint32_t off = (x * 2654435761u) & (nchild - 1);
            for (int k = 0; k < nchild / CHILD_STRIDE; ++k) {
                const uint32_t neu = (k * 2654435761u + off) & (nchild - 1);
                const uint32_t xp = (x << KS) | neu;
                const uint32_t cv = dec_cv(xp, phase, FAM);
                const uint32_t d = __vsub4(cv, t4);
                const uint32_t c = base + (uint32_t) __dp4a((int) d, (int) d, 0);
                if (c < bc[1]) {
                    if (c < bc[0]) { bc[1] = bc[0]; bn[1] = bn[0]; bc[0] = c; bn[0] = (uint16_t) neu; }
                    else { bc[1] = c; bn[1] = (uint16_t) neu; }
                }
            }
        }
        Cand c0; c0.cost = bc[0]; c0.parent = (uint16_t) tid; c0.neu = bn[0];
        Cand c1; c1.cost = bc[1]; c1.parent = (uint16_t) tid; c1.neu = bn[1];
        sh_cand[tid * 2] = c0; sh_cand[tid * 2 + 1] = c1;
        __syncthreads();
        for (int k = 2; k <= TB * 2; k <<= 1)
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int i = tid; i < TB * 2; i += TB) {
                    int ixj = i ^ j;
                    if (ixj > i) {
                        bool up = (i & k) == 0;
                        uint32_t ci = sh_cand[i].cost, cj = sh_cand[ixj].cost;
                        if ((ci > cj) == up) { Cand tmp = sh_cand[i]; sh_cand[i] = sh_cand[ixj]; sh_cand[ixj] = tmp; }
                    }
                }
                __syncthreads();
            }
        const Cand win = sh_cand[tid];
        const uint32_t ps = sh_state[win.parent];
        __syncthreads();
        sh_state[tid] = (ps << KS) | (uint32_t) win.neu;
        sh_cost[tid] = win.cost;
        __syncthreads();
    }
    if (tid == 0) tail_state[tile] = sh_state[0];
}

template<int KS, int FAM, int M, int CHILD_STRIDE, int SORT_INTERVAL>
__global__ void beam_kernel(const uint8_t * __restrict__ target, int tiles,
                            const uint32_t * __restrict__ init_state,
                            uint16_t * __restrict__ bp_parent,
                            uint16_t * __restrict__ bp_new,
                            uint32_t * __restrict__ final_cost) {
    __shared__ uint32_t sh_state[KEEP];
    __shared__ uint32_t sh_cost[KEEP];
    __shared__ Cand sh_cand[MAX_CANDS];
    const int tile = blockIdx.x;
    const int tid = threadIdx.x;
    const uint8_t * tgt = target + (size_t) tile * 256;
    const int nchild = 1 << KS;
    const int total_bits = 64 * KS;
    const int tail_start = total_bits - 32;
    const int NC = KEEP * M;
    sh_state[tid] = init_state[tile];
    sh_cost[tid] = tid == 0 ? 0u : 0xFFFFFFFFu;
    __syncthreads();
    for (int step = 0; step < 64; ++step) {
        const int phase = step & 3;
        const uint32_t t4 = *(const uint32_t *)(tgt + 4 * step);
        int force = 0;
        if ((step + 1) * KS > tail_start) {
            int lo = step * KS > tail_start ? step * KS : tail_start;
            force = (step + 1) * KS - lo;
        }
        const uint32_t base = sh_cost[tid];
        const uint32_t x = sh_state[tid];
        uint32_t bc[M]; uint16_t bn[M];
        #pragma unroll
        for (int m = 0; m < M; ++m) { bc[m] = 0xFFFFFFFFu; bn[m] = 0; }
        if (base != 0xFFFFFFFFu) {
            if (force > 0) {
                const int fstride = 1 << force;
                const int base_bit = total_bits - (step + 1) * KS;
                const uint32_t req = (init_state[tile] >> base_bit) & (uint32_t) (fstride - 1);
                for (int neu = (int) req; neu < nchild; neu += fstride) {
                    const uint32_t xp = (x << KS) | (uint32_t) neu;
                    const uint32_t cv = dec_cv(xp, phase, FAM);
                    const uint32_t d = __vsub4(cv, t4);
                    const uint32_t c = base + (uint32_t) __dp4a((int) d, (int) d, 0);
                    local_top<M>(c, (uint16_t) neu, bc, bn);
                }
            } else {
                const int stride = CHILD_STRIDE;
                const uint32_t off = (x * 2654435761u) & (nchild - 1);
                for (int k = 0; k < nchild / stride; ++k) {
                    const uint32_t neu = (k * 2654435761u + off) & (nchild - 1);
                    const uint32_t xp = (x << KS) | neu;
                    const uint32_t cv = dec_cv(xp, phase, FAM);
                    const uint32_t d = __vsub4(cv, t4);
                    const uint32_t c = base + (uint32_t) __dp4a((int) d, (int) d, 0);
                    local_top<M>(c, (uint16_t) neu, bc, bn);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            Cand c; c.cost = bc[m]; c.parent = (uint16_t) tid; c.neu = bn[m];
            sh_cand[tid * M + m] = c;
        }
        __syncthreads();
        const bool do_sort = (step % SORT_INTERVAL) == (SORT_INTERVAL - 1) || step == 63;
        if (do_sort) {
            for (int k = 2; k <= NC; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    for (int i = tid; i < NC; i += KEEP) {
                        int ixj = i ^ j;
                        if (ixj > i) {
                            bool up = (i & k) == 0;
                            uint32_t ci = sh_cand[i].cost, cj = sh_cand[ixj].cost;
                            if ((ci > cj) == up) { Cand tmp = sh_cand[i]; sh_cand[i] = sh_cand[ixj]; sh_cand[ixj] = tmp; }
                        }
                    }
                    __syncthreads();
                }
            }
            const Cand win = sh_cand[tid];
            const uint32_t parent_state = sh_state[win.parent];
            bp_parent[((size_t) tile * 64 + step) * KEEP + tid] = win.parent;
            bp_new[((size_t) tile * 64 + step) * KEEP + tid] = win.neu;
            __syncthreads();
            sh_state[tid] = (parent_state << KS) | (uint32_t) win.neu;
            sh_cost[tid] = win.cost;
        } else {
            const Cand win = sh_cand[tid * M];
            bp_parent[((size_t) tile * 64 + step) * KEEP + tid] = win.parent;
            bp_new[((size_t) tile * 64 + step) * KEEP + tid] = win.neu;
            sh_state[tid] = (x << KS) | (uint32_t) win.neu;
            sh_cost[tid] = win.cost;
        }
        __syncthreads();
    }
    if (tid == 0) final_cost[tile] = sh_cost[0];
}
template<int KS, int W>
__global__ void reconstruct_kernel(const uint16_t * __restrict__ bp_parent,
                                   const uint16_t * __restrict__ bp_new,
                                   int tiles, uint32_t * __restrict__ out_words) {
    const int tile = blockIdx.x * blockDim.x + threadIdx.x;
    if (tile >= tiles) return;
    uint16_t path[64];
    int slot = 0;
    for (int step = 63; step >= 0; --step) {
        const size_t idx = ((size_t) tile * 64 + step) * KEEP + slot;
        path[step] = bp_new[idx];
        slot = bp_parent[idx];
    }
    uint32_t w[W];
    #pragma unroll
    for (int i = 0; i < W; ++i) w[i] = 0;
    for (int step = 0; step < 64; ++step) {
        const uint32_t neu = path[step];
        for (int j = 0; j < KS; ++j) {
            const int b = (neu >> (KS - 1 - j)) & 1;
            const int p = step * KS + j;
            w[p >> 5] |= (uint32_t) b << (31 - (p & 31));
        }
    }
    #pragma unroll
    for (int i = 0; i < W; ++i) out_words[(size_t) tile * W + i] = w[i];
}

// ---------------------------------------------------------------- encode one matrix
struct EncResult {
    std::vector<uint32_t> streams; // [tiles][W]
    std::vector<float> s_row;      // [N]
    double mse = 0, cosine = 0;
    int tiles = 0;
};

static void gpu_encode_tiles(const uint8_t * tgt, int tiles, const fitq2_code_type * code,
                             std::vector<uint32_t> & out, int device) {
    cudaSetDevice(device);
    const int W = code->W;
    const size_t bp_bytes = (size_t) tiles * 64 * KEEP * 2;
    uint8_t * d_tgt = nullptr;
    uint16_t * d_bp = nullptr, * d_bn = nullptr;
    uint32_t * d_out = nullptr;
    uint32_t * d_cost = nullptr;
    uint32_t * d_tail = nullptr;
    cudaMalloc(&d_tgt, (size_t) tiles * 256);
    cudaMalloc(&d_bp, bp_bytes);
    cudaMalloc(&d_bn, bp_bytes);
    cudaMalloc(&d_out, (size_t) tiles * W * 4);
    cudaMalloc(&d_cost, (size_t) tiles * 4);
    cudaMalloc(&d_tail, (size_t) tiles * 4);
    cudaMemcpy(d_tgt, tgt, (size_t) tiles * 256, cudaMemcpyHostToDevice);
    dim3 grid(tiles), block(KEEP);
    if (code->kS == 7) {
        tail_beam_kernel<7, 0, 1><<<tiles, TB>>>(d_tgt, tiles, d_tail);
        beam_kernel<7, 0, 2, 1, 1><<<grid, block>>>(d_tgt, tiles, d_tail, d_bp, d_bn, d_cost);
        reconstruct_kernel<7, 14><<<(tiles + 255) / 256, 256>>>(d_bp, d_bn, tiles, d_out);
    } else {
        tail_beam_kernel<10, 1, 4><<<tiles, TB>>>(d_tgt, tiles, d_tail);
        beam_kernel<10, 1, 2, 4, 2><<<grid, block>>>(d_tgt, tiles, d_tail, d_bp, d_bn, d_cost);
        reconstruct_kernel<10, 20><<<(tiles + 255) / 256, 256>>>(d_bp, d_bn, tiles, d_out);
    }
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) { fprintf(stderr, "CUDA encode failed: %s\n", cudaGetErrorString(err)); exit(1); }
    out.resize((size_t) tiles * W);
    cudaMemcpy(out.data(), d_out, (size_t) tiles * W * 4, cudaMemcpyDeviceToHost);
    std::vector<uint32_t> costs(tiles);
    cudaMemcpy(costs.data(), d_cost, (size_t) tiles * 4, cudaMemcpyDeviceToHost);
    double avg = 0;
    for (int i = 0; i < tiles; ++i) avg += costs[i];
    fprintf(stderr, "BEAM_COST tiles=%d avg_cost_per_weight=%.4f\n", tiles, avg / tiles / 256.0);
    cudaFree(d_tgt); cudaFree(d_bp); cudaFree(d_bn); cudaFree(d_out); cudaFree(d_cost); cudaFree(d_tail);
}

struct Prepared {
    int N = 0, K = 0, tiles = 0;
    std::vector<float> w;      // rotated weights
    std::vector<float> s_row;  // [N]
    std::vector<uint8_t> tgt;  // [tiles][256]
};

static Prepared prepare_matrix(const uint8_t * src_bytes, uint32_t gguf_type, int N, int K,
                               const fitq2_code_type * code,
                               const SignVec & sign_in, const SignVec & sign_out,
                               float scale_mult) {
    Prepared p;
    p.N = N; p.K = K;
    p.tiles = (N / 16) * (K / 16);
    p.s_row.resize(N);
    p.w.resize((size_t) N * K);
    if (gguf_type == 39 /* GGML_TYPE_MXFP4 */) {
        dequant_mxfp4(src_bytes, p.w.data(), (int64_t) N * K);
    } else {
        const ggml_type gt = (ggml_type) gguf_type;
        const auto * tr = ggml_get_type_traits(gt);
        if (!tr || !tr->to_float) {
            fprintf(stderr, "unsupported gguf quant type %u\n", gguf_type);
            exit(2);
        }
        const size_t row_bytes = ggml_row_size(gt, K);
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < N; ++r) {
            tr->to_float(src_bytes + (size_t) r * row_bytes, p.w.data() + (size_t) r * K, K);
        }
    }
    rotate_input(p.w.data(), N, K, sign_in);
    rotate_output(p.w.data(), N, K, sign_out);
    const float centre = code->centre256 / 256.0f;
    p.tgt.resize((size_t) p.tiles * 256);
    const int tn = N / 16;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < N; ++r) {
        float mx = 0.0f;
        const float * row = &p.w[(size_t) r * K];
        for (int k = 0; k < K; ++k) mx = std::max(mx, fabsf(row[k]));
        float sr = mx / (centre * scale_mult);
        if (!(sr > 1e-12f)) sr = 1.0f;
        p.s_row[r] = sr;
        const int tni = r / 16, ri = r % 16;
        for (int tki = 0; tki < K / 16; ++tki) {
            uint8_t * td = &p.tgt[((size_t) tki * tn + tni) * 256 + ri * 16];
            const float * rp = row + tki * 16;
            for (int j = 0; j < 16; ++j) {
                float q = rp[j] / sr + centre;
                int qi = (int) lrintf(q);
                if (qi < 0) qi = 0;
                if (qi > 255) qi = 255;
                td[j] = (uint8_t) qi;
            }
        }
    }
    return p;
}

static EncResult finish_matrix(Prepared && p, const fitq2_code_type * code, int device) {
    EncResult res;
    res.tiles = p.tiles;
    res.s_row = std::move(p.s_row);
    const int batch = 16384;
    res.streams.resize((size_t) res.tiles * code->W);
    for (int t0 = 0; t0 < res.tiles; t0 += batch) {
        const int n = std::min(batch, res.tiles - t0);
        std::vector<uint32_t> part;
        gpu_encode_tiles(&p.tgt[(size_t) t0 * 256], n, code, part, device);
        memcpy(&res.streams[(size_t) t0 * code->W], part.data(), (size_t) n * code->W * 4);
    }
    // Sampled rotated-domain MSE/cosine (diagnostic; full fidelity is a
    // separate gate). Evenly spaced tiles, single-threaded.
    const float centre = code->centre256 / 256.0f;
    const int tn = p.N / 16;
    const int sample = std::min(256, p.tiles);
    double se = 0, dot = 0, na = 0, nb = 0, qse = 0;
    std::vector<uint8_t> q(256);
    for (int si = 0; si < sample; ++si) {
        const int tile = (int) ((int64_t) si * p.tiles / sample);
        const int tki = tile / tn, tni = tile % tn;
        fitq2_decode_tile(code, (const uint8_t *) &res.streams[(size_t) tile * code->W], q.data());
        for (int i = 0; i < 16; ++i) {
            const int r = tni * 16 + i;
            const float sr = res.s_row[r];
            for (int j = 0; j < 16; ++j) {
                const double orig = p.w[(size_t) r * p.K + tki * 16 + j];
                const double rec = ((double) q[i * 16 + j] - centre) * sr;
                const double d = orig - rec;
                const double dq = (double) q[i * 16 + j] - (double) p.tgt[(size_t) tile * 256 + i * 16 + j];
                qse += dq * dq;
                se += d * d; dot += orig * rec; na += orig * orig; nb += rec * rec;
            }
        }
    }
    const double cnt = (double) sample * 256;
    res.mse = se / cnt;
    res.cosine = dot / (sqrt(na) * sqrt(nb) + 1e-30);
    fprintf(stderr, "QDIAG N=%d K=%d q_mse=%.4f (sampled %d tiles)\n", p.N, p.K, qse / cnt, sample);
    return res;
}

// ---------------------------------------------------------------- safetensors
struct OutTensor { std::string name, dtype; std::vector<int64_t> shape; std::vector<uint8_t> data; };
static std::string hex32(const unsigned char * d) {
    static const char * h = "0123456789abcdef";
    std::string s(64, '0');
    for (int i = 0; i < 32; ++i) { s[2 * i] = h[d[i] >> 4]; s[2 * i + 1] = h[d[i] & 15]; }
    return s;
}
static std::string sha_bytes(const uint8_t * p, size_t n) {
    unsigned char d[32];
    sha256_hash(d, p, n);
    return hex32(d);
}
static std::string json_escape(const std::string & s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') o += '\\', o += c;
        else o += c;
    }
    return o;
}
struct ShardOut {
    std::string file, sha;
    uint64_t bytes = 0, data_offset = 0;
    std::string records_json;      // tensor records for this shard
    std::string tensor_sha_json;   // "name":"sha", ...
};
static ShardOut write_shard(const std::string & dir, const std::string & file,
                            std::vector<OutTensor> & tensors) {
    // Header JSON.
    std::string hdr = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const OutTensor & t = tensors[i];
        if (i) hdr += ",";
        hdr += "\"" + json_escape(t.name) + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
        for (size_t d = 0; d < t.shape.size(); ++d) { if (d) hdr += ","; hdr += std::to_string(t.shape[d]); }
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + t.data.size()) + "]}";
        off += t.data.size();
    }
    hdr += "}";
    uint64_t hlen = hdr.size();
    uint64_t padded = (8 + hlen + 255) & ~255ULL;
    uint64_t data_offset = padded;
    uint64_t hlen_pad = data_offset - 8;
    hdr.append((size_t) (hlen_pad - hlen), ' ');
    ShardOut so;
    so.file = file;
    so.data_offset = data_offset;
    so.bytes = data_offset + off;
    const std::string path = dir + "/" + file;
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) { perror("shard open"); exit(1); }
    fwrite(&hlen_pad, 8, 1, f);
    fwrite(hdr.data(), 1, hdr.size(), f);
    for (auto & t : tensors) fwrite(t.data.data(), 1, t.data.size(), f);
    fclose(f);
    // Whole-file sha.
    std::vector<uint8_t> all(so.bytes);
    FILE * rf = fopen(path.c_str(), "rb");
    if (fread(all.data(), 1, all.size(), rf) != all.size()) { fclose(rf); exit(1); }
    fclose(rf);
    so.sha = sha_bytes(all.data(), all.size());
    return so;
}
static void append_u32_tensor(std::vector<OutTensor> & ts, const std::string & name,
                              const uint32_t * p, size_t count) {
    OutTensor t;
    t.name = name; t.dtype = "U32"; t.shape = {(int64_t) count};
    t.data.resize(count * 4);
    memcpy(t.data.data(), p, count * 4);
    ts.push_back(std::move(t));
}
static void append_f32_tensor(std::vector<OutTensor> & ts, const std::string & name,
                              const float * p, size_t count) {
    OutTensor t;
    t.name = name; t.dtype = "F32"; t.shape = {(int64_t) count};
    t.data.resize(count * 4);
    memcpy(t.data.data(), p, count * 4);
    ts.push_back(std::move(t));
}
static std::string sha_parts(const std::vector<const OutTensor *> & parts) {
    sha256_t s;
    sha256_init(&s);
    for (auto * p : parts) sha256_update(&s, p->data.data(), p->data.size());
    unsigned char d[32];
    sha256_final(&s, d);
    return hex32(d);
}

// ---------------------------------------------------------------- main
struct ExpertWork {
    int expert = 0;
    double energy = 0;
};
static std::vector<ExpertWork> select_experts(const std::string & energy_path, int layer, int topn) {
    if (energy_path == "none" || energy_path.empty()) {
        std::vector<ExpertWork> seq;
        for (int e = 0; e < topn; ++e) seq.push_back({e, 1.0});
        return seq;
    }
    std::map<int, double> emax;
    FILE * f = fopen(energy_path.c_str(), "r");
    if (!f) {
        fprintf(stderr, "energy %s not found; falling back to experts 0..%d\n", energy_path.c_str(), topn - 1);
        std::vector<ExpertWork> seq;
        for (int e = 0; e < topn; ++e) seq.push_back({e, 1.0});
        return seq;
    }
    char line[512];
    while (fgets(line, sizeof(line), f)) {
        char name[256], proj[32];
        int e, l;
        double E, Nv;
        if (sscanf(line, "%255s %d %31s %d %lf %lf", name, &e, proj, &l, &E, &Nv) != 6) continue;
        if (l != layer) continue;
        auto it = emax.find(e);
        if (it == emax.end() || E > it->second) emax[e] = E;
    }
    fclose(f);
    std::vector<ExpertWork> all;
    for (auto & kv : emax) all.push_back({kv.first, kv.second});
    std::sort(all.begin(), all.end(), [](const ExpertWork & a, const ExpertWork & b) {
        if (a.energy != b.energy) return a.energy > b.energy;
        return a.expert < b.expert;
    });
    if ((int) all.size() > topn) all.resize(topn);
    return all;
}

struct ThreadResult {
    ShardOut shard;
    std::string records_json;
    std::string tensor_sha_json;
    double encode_s = 0;
    double mse = 0, cosine = 0;
    int matrices = 0;
    int64_t tiles = 0;
    uint64_t payload_bytes = 0;
};

static void encode_thread(int device, int shard_index, int shard_count,
                          const std::vector<ExpertWork> & experts,
                          const std::vector<GgufShard> & shards,
                          const std::string & out_dir, const std::string & code_name,
                          float scale_mult, int layer, ThreadResult & tr) {
    const fitq2_code_type * code = fitq2_code_type_by_name(code_name.c_str());
    if (!code) { fprintf(stderr, "bad code %s\n", code_name.c_str()); exit(2); }
    // Locate the three L04 expert tensors.
    const GgufTensor * tg = nullptr, * tu = nullptr, * td = nullptr;
    const GgufShard * sg = nullptr, * su = nullptr, * sd = nullptr;
    const std::string ng = "blk." + std::to_string(layer) + ".ffn_gate_exps.weight";
    const std::string nu = "blk." + std::to_string(layer) + ".ffn_up_exps.weight";
    const std::string nd = "blk." + std::to_string(layer) + ".ffn_down_exps.weight";
    for (auto & sh : shards) for (auto & t : sh.tensors) {
        if (t.name == ng) { tg = &t; sg = &sh; }
        if (t.name == nu) { tu = &t; su = &sh; }
        if (t.name == nd) { td = &t; sd = &sh; }
    }
    if (!tg || !tu || !td) { fprintf(stderr, "layer %d expert tensors missing\n", layer); exit(1); }
    const int N_g = (int) tg->dims[1], K_g = (int) tg->dims[0];
    const int N_d = (int) td->dims[1], K_d = (int) td->dims[0];
    const size_t expert_bytes_g = (size_t) N_g * ggml_row_size((ggml_type) tg->type, K_g);
    const size_t expert_bytes_d = (size_t) N_d * ggml_row_size((ggml_type) td->type, K_d);
    SignVec si_g, si_u, si_d, so_g, so_u, so_d;
    si_g.init(K_g, 0x1001); si_u.init(K_g, 0x1002); si_d.init(K_d, 0x1003);
    so_g.init(N_g, 0x2001); so_u.init(N_g, 0x2002); so_d.init(N_d, 0x2003);
    std::vector<OutTensor> tensors;
    std::string records, tsha;
    double sum_mse = 0, sum_cos = 0;
    int matrices = 0;
    int64_t tiles_total = 0;
    uint64_t payload = 0;
    const auto t_start = std::chrono::steady_clock::now();
    for (size_t ei = 0; ei < experts.size(); ++ei) {
        const int e = experts[ei].expert;
        struct Mat { const char * proj; const GgufTensor * t; const GgufShard * sh; int N, K; size_t ebytes; const SignVec * si; const SignVec * so; };
        const Mat mats[3] = {
            {"gate", tg, sg, N_g, K_g, expert_bytes_g, &si_g, &so_g},
            {"up",   tu, su, N_g, K_g, expert_bytes_g, &si_u, &so_u},
            {"down", td, sd, N_d, K_d, expert_bytes_d, &si_d, &so_d},
        };
        Prepared cur = prepare_matrix(
            mats[0].sh->map + mats[0].sh->data_offset + mats[0].t->offset + (uint64_t) e * mats[0].ebytes,
            mats[0].t->type, mats[0].N, mats[0].K, code, *mats[0].si, *mats[0].so, scale_mult);
        for (int mi = 0; mi < 3; ++mi) {
            const Mat & m = mats[mi];
            Prepared nxt;
            std::thread prep;
            const auto tp0 = std::chrono::steady_clock::now();
            if (mi + 1 < 3) {
                const Mat & nm = mats[mi + 1];
                const uint8_t * nsrc = nm.sh->map + nm.sh->data_offset + nm.t->offset + (uint64_t) e * nm.ebytes;
                prep = std::thread([&, nsrc]() {
                    nxt = prepare_matrix(nsrc, nm.t->type, nm.N, nm.K, code, *nm.si, *nm.so, scale_mult);
                });
            }
            const auto tf0 = std::chrono::steady_clock::now();
            EncResult r = finish_matrix(std::move(cur), code, device);
            const auto tf1 = std::chrono::steady_clock::now();
            if (prep.joinable()) prep.join();
            const auto tj = std::chrono::steady_clock::now();
            fprintf(stderr, "PIPE dev=%d expert=%d mi=%d finish_ms=%.1f prep_wait_ms=%.1f\n",
                    device, e, mi,
                    std::chrono::duration<double, std::milli>(tf1 - tf0).count(),
                    std::chrono::duration<double, std::milli>(tj - tf1).count());
            cur = std::move(nxt);
            const std::string base = "model.language_model.layers." + std::to_string(layer) +
                                     ".mlp.experts." + std::to_string(e) + "." + m.proj;
            const std::string n_streams = base + ".streams";
            const std::string n_srow = base + ".s_row";
            const std::string n_out = base + ".out_signs";
            const std::string n_sin = base + ".sign_in";
            const std::string n_sin_rec = base + ".sign_in";
            append_u32_tensor(tensors, n_streams, r.streams.data(), r.streams.size());
            append_f32_tensor(tensors, n_srow, r.s_row.data(), r.s_row.size());
            append_u32_tensor(tensors, n_out, m.so->bits.data(), m.so->bits.size());
            append_u32_tensor(tensors, n_sin, m.si->bits.data(), m.si->bits.size());
            // Locate the just-added tensors for sha.
            const OutTensor * p_stream = &tensors[tensors.size() - 4];
            const OutTensor * p_srow = &tensors[tensors.size() - 3];
            const OutTensor * p_out = &tensors[tensors.size() - 2];
            const OutTensor * p_sin = &tensors[tensors.size() - 1];
            const std::string sha_rec = sha_parts({p_out, p_srow, p_stream}); // codepoint order
            const std::string sha_sin = sha_parts({p_sin});
            if (!tsha.empty()) tsha += ",";
            tsha += "\"" + base + "\":\"" + sha_rec + "\",\"" + n_sin_rec + "\":\"" + sha_sin + "\"";
            char rec[2048];
            snprintf(rec, sizeof(rec),
                "\"%s\":{\"code\":\"%s\",\"effort\":\"1x\",\"kind\":\"packed\",\"layer\":%d,"
                "\"parts\":{\"out_signs\":\"%s\",\"s_row\":\"%s\",\"streams\":\"%s\"},"
                "\"role\":\"experts\",\"rot_in\":128,\"rot_out\":128,\"shape\":[%d,%d],"
                "\"shard\":%d,\"sign_in\":\"%s\",\"tile_order\":\"input_major\",\"unit\":1.0},"
                "\"%s\":{\"block\":128,\"kind\":\"signs\",\"layer\":%d,\"n\":%d,"
                "\"parts\":{\"bits\":\"%s\"},\"role\":\"signs\",\"shape\":[%d],\"shard\":%d}",
                base.c_str(), code_name.c_str(), layer,
                n_out.c_str(), n_srow.c_str(), n_streams.c_str(),
                m.N, m.K, shard_index, n_sin_rec.c_str(),
                n_sin_rec.c_str(), layer, m.K, n_sin.c_str(), m.K, shard_index);
            if (!records.empty()) records += ",";
            records += rec;
            sum_mse += r.mse; sum_cos += r.cosine; ++matrices;
            tiles_total += r.tiles;
            payload += (uint64_t) r.streams.size() * 4 + r.s_row.size() * 4 + m.so->bits.size() * 4 + m.si->bits.size() * 4;
            fprintf(stderr, "ENC dev=%d expert=%d proj=%s N=%d K=%d tiles=%d mse=%.6g cos=%.6f\n",
                    device, e, m.proj, m.N, m.K, r.tiles, r.mse, r.cosine);
        }
    }
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    ShardOut so = write_shard(out_dir, "model-" + std::string(shard_index == 0 ? "00001" : "00002") +
                                       "-of-00002.safetensors", tensors);
    tr.shard = so;
    tr.records_json = records;
    tr.tensor_sha_json = tsha;
    tr.encode_s = dt;
    tr.mse = sum_mse / matrices;
    tr.cosine = sum_cos / matrices;
    tr.matrices = matrices;
    tr.tiles = tiles_total;
    tr.payload_bytes = payload;
    fprintf(stderr, "ENC_THREAD dev=%d shard=%d matrices=%d encode_s=%.2f\n", device, shard_index, matrices, dt);
}

int main(int argc, char ** argv) {
    omp_set_num_threads(32);
    std::string gguf_dir = "/models/DeepSeek-V4.1-Flash-1214/UD-Q8_K_XL";
    std::string energy = "/models/og33/energy.tsv";
    std::string out_dir, code_name = "fq1p75", devices = "0,1";
    int layer = 4, topn = 32;
    float scale_mult = 2.0f;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--gguf-dir") gguf_dir = next();
        else if (a == "--energy") energy = next();
        else if (a == "--out") out_dir = next();
        else if (a == "--code") code_name = next();
        else if (a == "--devices") devices = next();
        else if (a == "--layer") layer = atoi(next().c_str());
        else if (a == "--experts") topn = atoi(next().c_str());
        else if (a == "--scale-mult") scale_mult = atof(next().c_str());
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    if (out_dir.empty()) { fprintf(stderr, "--out required\n"); return 2; }
    const fitq2_code_type * code = fitq2_code_type_by_name(code_name.c_str());
    if (!code || (code->kS != 7 && code->kS != 10) || code->f_bits != 0) {
        fprintf(stderr, "only fq1p75/fq2p5 supported\n"); return 2;
    }
    std::vector<int> devs;
    for (size_t p = 0; p < devices.size();) {
        size_t q = devices.find(',', p);
        devs.push_back(atoi(devices.substr(p, q == std::string::npos ? q : q - p).c_str()));
        if (q == std::string::npos) break;
        p = q + 1;
    }
    std::vector<std::string> paths;
    DIR * dd = opendir(gguf_dir.c_str());
    if (!dd) { perror("gguf dir"); return 1; }
    for (struct dirent * e = readdir(dd); e; e = readdir(dd)) {
        std::string n = e->d_name;
        if (n.size() > 5 && n.substr(n.size() - 5) == ".gguf") paths.push_back(gguf_dir + "/" + n);
    }
    closedir(dd);
    std::sort(paths.begin(), paths.end());
    std::vector<GgufShard> shards;
    for (auto & p : paths) { GgufShard sh; if (parse_shard(p, sh)) shards.push_back(std::move(sh)); }
    std::vector<ExpertWork> experts = select_experts(energy, layer, topn);
    fprintf(stderr, "SELECT layer=%d experts=%zu:", layer, experts.size());
    for (auto & e : experts) fprintf(stderr, " %d", e.expert);
    fprintf(stderr, "\n");
    if ((int) experts.size() < topn) { fprintf(stderr, "not enough experts\n"); return 1; }
    mkdir(out_dir.c_str(), 0755);
    const int ndev = (int) devs.size();
    std::vector<ThreadResult> results(ndev);
    std::vector<std::thread> threads;
    for (int d = 0; d < ndev; ++d) {
        std::vector<ExpertWork> sub;
        for (size_t i = d; i < experts.size(); i += ndev) sub.push_back(experts[i]);
        threads.emplace_back(encode_thread, devs[d], d, ndev, sub, std::cref(shards),
                             std::cref(out_dir), std::cref(code_name), scale_mult, layer,
                             std::ref(results[d]));
    }
    for (auto & t : threads) t.join();
    // Assemble partial manifest.
    std::string shards_json, records, tsha;
    double total_s = 0, sum_mse = 0, sum_cos = 0;
    int matrices = 0;
    int64_t tiles = 0;
    uint64_t payload = 0;
    for (int d = 0; d < ndev; ++d) {
        ThreadResult & r = results[d];
        if (d) { shards_json += ","; }
        shards_json += "{\"bytes\":" + std::to_string(r.shard.bytes) +
                       ",\"data_offset\":" + std::to_string(r.shard.data_offset) +
                       ",\"file\":\"" + r.shard.file + "\",\"group\":\"experts\",\"sha256\":\"" + r.shard.sha + "\"}";
        if (!records.empty() && !r.records_json.empty()) records += ",";
        records += r.records_json;
        if (!tsha.empty() && !r.tensor_sha_json.empty()) tsha += ",";
        tsha += r.tensor_sha_json;
        total_s = std::max(total_s, r.encode_s);
        sum_mse += r.mse * r.matrices; sum_cos += r.cosine * r.matrices;
        matrices += r.matrices; tiles += r.tiles; payload += r.payload_bytes;
    }
    char scale_buf[64];
    snprintf(scale_buf, sizeof(scale_buf), "%.4g", scale_mult);
    const std::string manifest =
        std::string("{\"format\":\"FITQ\",\"version\":2,\"tile_order\":\"input_major\",") +
        "\"meta\":{\"snapshot\":\"2.0-dev\",\"encoder\":{\"card\":\"fitq2-encoder\","
        "\"keep\":256,\"scale_mult\":" + scale_buf +
        ",\"code\":\"" + code_name + "\",\"layer\":" + std::to_string(layer) +
        ",\"experts\":" + std::to_string(topn) + "}," +
        "\"shards\":[" + shards_json + "],\"tensor_sha256\":{" + tsha + "}}," +
        "\"tensors\":{" + records + "}}";
    const std::string mpath = out_dir + "/manifest_partial.json";
    FILE * mf = fopen(mpath.c_str(), "wb");
    fwrite(manifest.data(), 1, manifest.size(), mf);
    fclose(mf);
    const std::string fpath = out_dir + "/fitq_manifest.json";
    FILE * ff = fopen(fpath.c_str(), "wb");
    if (ff) {
        fwrite(manifest.data(), 1, manifest.size(), ff);
        fclose(ff);
    }
    printf("FITQ2B_ENCODE: code=%s experts=%d matrices=%d tiles=%lld payload_bytes=%llu "
           "encode_s=%.2f rotated_mse=%.6g rotated_cosine=%.6f dir=%s\n",
           code_name.c_str(), topn, matrices, (long long) tiles,
           (unsigned long long) payload, total_s, sum_mse / matrices, sum_cos / matrices,
           out_dir.c_str());
    return 0;
}