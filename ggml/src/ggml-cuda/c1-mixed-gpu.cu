// OG-4.2: on-GPU mixed-bit cold-expert DMA + dequant GEMV.
//
// Bounded staging only: the 132-166 GB sidecar is never registered with CUDA.
// Each expert's validated byte range is copied through a pinned bounce buffer
// into a device staging allocation, then a warp-per-row GEMV runs the same
// vec_dot_*_q8_1 device math as stock MMVQ. This is the path DDR3 hosts use;
// on a DDR4 host the CPU lane is faster because DDR4 bandwidth > PCIe.
#include "common.cuh"
#include "vecdotq.cuh"

#include "c1-mixed-gpu.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

struct c1_mixed_expert_rec {
    uint32_t type;
    uint32_t pad;
    uint64_t offset;
    uint64_t nbytes;
};
static_assert(sizeof(c1_mixed_expert_rec) == 24, "OG33MIX1 expert record must be 24 bytes");

namespace {

struct c1_qtrait { int qk, qi, vdr; };

__host__ __device__ constexpr c1_qtrait c1_qtraits(uint32_t t) {
    switch (t) {
        case GGML_TYPE_IQ2_XXS: return {QK_K, QI2_XXS, VDR_IQ2_XXS_Q8_1_MMVQ};
        case GGML_TYPE_IQ3_XXS: return {QK_K, QI3_XXS, VDR_IQ3_XXS_Q8_1_MMVQ};
        case GGML_TYPE_IQ1_S:   return {QK_K, QI1_S,   VDR_IQ1_S_Q8_1_MMVQ};
        case GGML_TYPE_IQ1_M:   return {QK_K, QI1_M,   VDR_IQ1_M_Q8_1_MMVQ};
        case GGML_TYPE_Q4_K:    return {QK_K, QI4_K,   VDR_Q4_K_Q8_1_MMVQ};
        default:                return {0, 0, 0};
    }
}

typedef float (*c1_vec_dot_t)(const void * __restrict__ vbq,
                               const block_q8_1 * __restrict__ bq8_1,
                               const int & kbx, const int & iqs);

constexpr __device__ c1_vec_dot_t c1_vec_dot_for(uint32_t t) {
    switch (t) {
        case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1;
        case GGML_TYPE_IQ1_S:   return vec_dot_iq1_s_q8_1;
        case GGML_TYPE_IQ1_M:   return vec_dot_iq1_m_q8_1;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1;
        default:                return nullptr;
    }
}

// One warp per output row; the thread map matches stock MMVQ.
template<uint32_t type>
__global__ void __launch_bounds__(32, 1) c1_mixed_gemv_kernel(const void * __restrict__ w,
                                     const block_q8_1 * __restrict__ y,
                                     float * __restrict__ out,
                                     int ncols, int nrows) {
    const int row = (int) blockIdx.x;
    if (row >= nrows) return;
    constexpr c1_qtrait t = c1_qtraits(type);
    constexpr c1_vec_dot_t vdot = c1_vec_dot_for(type);
    const int blocks_per_row  = ncols / t.qk;
    const int blocks_per_iter = t.vdr * 32 / t.qi;
    const block_q8_1 * yrow = y + (size_t) blockIdx.y * (ncols / QK8_1);
    float acc = 0.0f;
    for (int kbx = (int) threadIdx.x / (t.qi / t.vdr); kbx < blocks_per_row; kbx += blocks_per_iter) {
        const int kby = kbx * (t.qk / QK8_1);
        const int kqs = t.vdr * ((int) threadIdx.x % (t.qi / t.vdr));
        acc += vdot(w, &yrow[kby], row * blocks_per_row + kbx, kqs);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    if (threadIdx.x == 0) {
        out[(size_t) blockIdx.y * nrows + row] = acc;
    }
}

void c1_mixed_gemv_launch(uint32_t type, dim3 grid, const void * w,
                          const block_q8_1 * y, float * out, int ncols,
                          int nrows, cudaStream_t stream) {
    switch (type) {
        case GGML_TYPE_IQ2_XXS:
            c1_mixed_gemv_kernel<GGML_TYPE_IQ2_XXS><<<grid, 32, 0, stream>>>(w, y, out, ncols, nrows); break;
        case GGML_TYPE_IQ3_XXS:
            c1_mixed_gemv_kernel<GGML_TYPE_IQ3_XXS><<<grid, 32, 0, stream>>>(w, y, out, ncols, nrows); break;
        case GGML_TYPE_IQ1_S:
            c1_mixed_gemv_kernel<GGML_TYPE_IQ1_S><<<grid, 32, 0, stream>>>(w, y, out, ncols, nrows); break;
        case GGML_TYPE_IQ1_M:
            c1_mixed_gemv_kernel<GGML_TYPE_IQ1_M><<<grid, 32, 0, stream>>>(w, y, out, ncols, nrows); break;
        case GGML_TYPE_Q4_K:
            c1_mixed_gemv_kernel<GGML_TYPE_Q4_K><<<grid, 32, 0, stream>>>(w, y, out, ncols, nrows); break;
        default:
            break;
    }
}

struct tensor_rec {
    std::string name;
    int64_t n_experts = 0, ne00 = 0, ne01 = 0;
    std::vector<uint32_t> types;
    std::vector<uint64_t> off, nbytes;
};

struct state {
    std::mutex mtx;
    bool inited = false;
    int device = 0;
    int fd = -1;
    const uint8_t * data = nullptr;
    size_t data_len = 0;
    std::vector<tensor_rec> tensors;
    uint8_t * bounce = nullptr;   // pinned host staging
    size_t bounce_cap = 0;
    void * dev_w = nullptr;       // device weight staging
    size_t dev_w_cap = 0;
    block_q8_1 * dev_y = nullptr; // device Q8_1 activation
    size_t dev_y_cap = 0;
    float * dev_out = nullptr;    // device output rows
    size_t dev_out_cap = 0;
    std::vector<uint8_t> y81;
    std::string err;
};

state g;

void set_err(const char * fmt, const char * a = "", long long b = 0) {
    char buf[512];
    std::snprintf(buf, sizeof(buf), fmt, a, b);
    g.err = buf;
}

bool ensure_caps(size_t wbytes, size_t ybytes, size_t obytes) {
    cudaError_t rc;
    if (wbytes > g.bounce_cap) {
        if (g.bounce) { cudaFreeHost(g.bounce); g.bounce = nullptr; g.bounce_cap = 0; }
        rc = cudaHostAlloc((void **) &g.bounce, wbytes, cudaHostAllocDefault);
        if (rc != cudaSuccess) { set_err("cudaHostAlloc bounce failed", cudaGetErrorString(rc)); return false; }
        g.bounce_cap = wbytes;
    }
    if (wbytes > g.dev_w_cap) {
        if (g.dev_w) { cudaFree(g.dev_w); g.dev_w = nullptr; g.dev_w_cap = 0; }
        rc = cudaMalloc(&g.dev_w, wbytes);
        if (rc != cudaSuccess) { set_err("cudaMalloc dev_w failed", cudaGetErrorString(rc)); return false; }
        g.dev_w_cap = wbytes;
    }
    if (ybytes > g.dev_y_cap) {
        if (g.dev_y) { cudaFree(g.dev_y); g.dev_y = nullptr; g.dev_y_cap = 0; }
        rc = cudaMalloc((void **) &g.dev_y, ybytes);
        if (rc != cudaSuccess) { set_err("cudaMalloc dev_y failed", cudaGetErrorString(rc)); return false; }
        g.dev_y_cap = ybytes;
    }
    if (obytes > g.dev_out_cap) {
        if (g.dev_out) { cudaFree(g.dev_out); g.dev_out = nullptr; g.dev_out_cap = 0; }
        rc = cudaMalloc((void **) &g.dev_out, obytes);
        if (rc != cudaSuccess) { set_err("cudaMalloc dev_out failed", cudaGetErrorString(rc)); return false; }
        g.dev_out_cap = obytes;
    }
    return true;
}

// Q8_K (float d, 256 int8) -> Q8_1 (half2 d/s, 32 int8) on the host.
void q8k_to_q81(const block_q8_K * q8k, block_q8_1 * q81, int64_t ncols) {
    const int nb = (int) (ncols / QK_K);
    for (int b = 0; b < nb; ++b) {
        const float d = q8k[b].d;
        for (int j = 0; j < QK_K; j += QK8_1) {
            float x[QK8_1];
            float amax = 0.0f, sum = 0.0f;
            for (int l = 0; l < QK8_1; ++l) {
                x[l] = d * (float) q8k[b].qs[j + l];
                amax = std::max(amax, std::fabs(x[l]));
                sum += x[l];
            }
            const float qd = amax / 127.0f;
            const float iqd = qd != 0.0f ? 1.0f / qd : 0.0f;
            block_q8_1 & out = q81[b * (QK_K / QK8_1) + j / QK8_1];
            out.data.d = __float2half(qd);
            out.data.s = __float2half(sum);
            for (int l = 0; l < QK8_1; ++l) {
                out.qs[l] = (int8_t) std::lrintf(x[l] * iqd);
            }
        }
    }
}

int gemv_locked(const c1_mixed_gpu_tensor_view * tv, int expert,
                const void * q8k_row, int n_tokens, float * out_rows,
                cudaStream_t stream) {
    if (!g.inited) { set_err("c1_mixed_gpu_init not called"); return -1; }
    if (!tv || !q8k_row || !out_rows || n_tokens <= 0) { set_err("bad argument"); return -1; }
    if (expert < 0 || (uint32_t) expert >= tv->n_experts) { set_err("expert index out of range", "", expert); return -1; }
    const uint32_t type = tv->types ? tv->types[expert] : tv->type;
    const c1_qtrait t = c1_qtraits(type);
    if (t.qk == 0) { set_err("unsupported mixed expert type", "", type); return -1; }
    if (tv->ne00 <= 0 || tv->ne00 % t.qk != 0 || tv->ne01 <= 0) { set_err("bad tensor shape"); return -1; }
    const size_t row_bytes = (size_t) (tv->ne00 / t.qk) * ggml_type_size((ggml_type) type);
    if ((uint64_t) row_bytes > UINT64_MAX / (uint64_t) tv->ne01) {
        set_err("expert byte size overflow");
        return -1;
    }
    const size_t need = row_bytes * (size_t) tv->ne01;
    const uint64_t off = tv->off[expert];
    const uint64_t nb  = tv->nbytes[expert];
    if (off > g.data_len || need > g.data_len - (size_t) off) {
        set_err("expert byte range outside data slab", "", (long long) off);
        return -1;
    }
    if (nb < need) { set_err("expert nbytes smaller than tensor shape", "", (long long) nb); return -1; }

    const size_t ybytes = (size_t) n_tokens * (tv->ne00 / QK8_1) * sizeof(block_q8_1);
    const size_t obytes = (size_t) n_tokens * tv->ne01 * sizeof(float);
    if (!ensure_caps(need, ybytes, obytes)) return -1;

    g.y81.resize((size_t) n_tokens * (tv->ne00 / QK8_1) * sizeof(block_q8_1));
    q8k_to_q81((const block_q8_K *) q8k_row, (block_q8_1 *) g.y81.data(), tv->ne00 * n_tokens);

    std::memcpy(g.bounce, g.data + off, need);
    cudaError_t rc;
    rc = cudaMemcpyAsync(g.dev_w, g.bounce, need, cudaMemcpyHostToDevice, stream);
    if (rc != cudaSuccess) { set_err("cudaMemcpyAsync H2D weights", cudaGetErrorString(rc)); return -1; }
    rc = cudaMemcpyAsync(g.dev_y, g.y81.data(), ybytes, cudaMemcpyHostToDevice, stream);
    if (rc != cudaSuccess) { set_err("cudaMemcpyAsync H2D activation", cudaGetErrorString(rc)); return -1; }

    dim3 grid((unsigned) tv->ne01, (unsigned) n_tokens, 1);
    c1_mixed_gemv_launch(type, grid, g.dev_w, g.dev_y, g.dev_out,
                         (int) tv->ne00, (int) tv->ne01, stream);
    rc = cudaGetLastError();
    if (rc != cudaSuccess) { set_err("c1_mixed_gemv_kernel launch", cudaGetErrorString(rc)); return -1; }
    rc = cudaMemcpyAsync(out_rows, g.dev_out, obytes, cudaMemcpyDeviceToHost, stream);
    if (rc != cudaSuccess) { set_err("cudaMemcpyAsync D2H out", cudaGetErrorString(rc)); return -1; }
    rc = cudaStreamSynchronize(stream);
    if (rc != cudaSuccess) { set_err("cudaStreamSynchronize", cudaGetErrorString(rc)); return -1; }
    return 0;
}

} // namespace

extern "C" int c1_mixed_gpu_init(const char * table_path, const char * data_path, int device) {
    std::lock_guard<std::mutex> lk(g.mtx);
    if (g.inited) return 0;
    g.err.clear();
    if (!table_path || !data_path) { set_err("null table/data path"); return -1; }

    FILE * f = std::fopen(table_path, "rb");
    if (!f) { set_err("cannot open table", table_path); return -1; }
    char magic[8];
    uint32_t ver = 0, nt = 0;
    bool ok = std::fread(magic, 1, 8, f) == 8 && std::memcmp(magic, "OG33MIX1", 8) == 0 &&
              std::fread(&ver, 4, 1, f) == 1 && std::fread(&nt, 4, 1, f) == 1 && ver == 1;
    if (!ok) { std::fclose(f); set_err("bad OG33MIX1 table header", table_path); return -1; }
    if (nt > 4096) { std::fclose(f); set_err("too many OG33MIX1 tensors"); return -1; }
    g.tensors.clear();
    g.tensors.resize(nt);
    for (uint32_t i = 0; i < nt; ++i) {
        tensor_rec & t = g.tensors[i];
        char name[96];
        uint64_t ne = 0, n00 = 0, n01 = 0;
        if (std::fread(name, 1, 96, f) != 96 || std::fread(&ne, 8, 1, f) != 1 ||
            std::fread(&n00, 8, 1, f) != 1 || std::fread(&n01, 8, 1, f) != 1) {
            std::fclose(f); set_err("short OG33MIX1 tensor record"); return -1;
        }
        name[95] = 0;
        if (ne == 0 || ne > 1024) { std::fclose(f); set_err("bad OG33MIX1 expert count"); return -1; }
        t.name = name; t.n_experts = (int64_t) ne; t.ne00 = (int64_t) n00; t.ne01 = (int64_t) n01;
        t.types.resize(ne); t.off.resize(ne); t.nbytes.resize(ne);
        for (uint64_t e = 0; e < ne; ++e) {
            c1_mixed_expert_rec r;
            if (std::fread(&r, sizeof(r), 1, f) != 1) {
                std::fclose(f); set_err("short OG33MIX1 expert record"); return -1;
            }
            t.types[e] = r.type; t.off[e] = r.offset; t.nbytes[e] = r.nbytes;
        }
    }
    std::fclose(f);

    g.fd = open(data_path, O_RDONLY);
    if (g.fd < 0) { set_err("cannot open data", data_path); return -1; }
    struct stat st;
    if (fstat(g.fd, &st) != 0 || st.st_size <= 0) { set_err("stat data failed", data_path); return -1; }
    g.data_len = (size_t) st.st_size;
    void * map = mmap(nullptr, g.data_len, PROT_READ, MAP_SHARED, g.fd, 0);
    if (map == MAP_FAILED) { set_err("mmap data failed", data_path); return -1; }
    g.data = (const uint8_t *) map;

    // Validate every expert range before any GPU work: a bad table must never
    // turn into an out-of-range DMA.
    for (const tensor_rec & t : g.tensors) {
        for (int64_t e = 0; e < t.n_experts; ++e) {
            const c1_qtrait qt = c1_qtraits(t.types[e]);
            if (qt.qk == 0) { set_err("unsupported type in table", t.name.c_str(), t.types[e]); return -1; }
            if (t.ne00 <= 0 || t.ne00 % qt.qk != 0 || t.ne01 <= 0) { set_err("bad shape in table", t.name.c_str()); return -1; }
            const uint64_t row_bytes = (uint64_t) (t.ne00 / qt.qk) * (uint64_t) ggml_type_size((ggml_type) t.types[e]);
            if (row_bytes > UINT64_MAX / (uint64_t) t.ne01) { set_err("expert byte size overflow", t.name.c_str()); return -1; }
            const uint64_t need = row_bytes * (uint64_t) t.ne01;
            if (t.off[e] > (uint64_t) g.data_len || need > (uint64_t) g.data_len - t.off[e] || t.nbytes[e] < need) {
                set_err("expert range outside data slab", t.name.c_str(), (long long) e);
                return -1;
            }
        }
    }

    cudaError_t rc = cudaSetDevice(device);
    if (rc != cudaSuccess) { set_err("cudaSetDevice", cudaGetErrorString(rc)); return -1; }
    g.device = device;
    g.inited = true;
    std::fprintf(stderr, "C1_MIXED_GPU: init table=%s tensors=%zu data=%s bytes=%zu device=%d\n",
                 table_path, g.tensors.size(), data_path, g.data_len, device);
    return 0;
}

extern "C" int c1_mixed_gpu_gemv(const c1_mixed_gpu_tensor_view * tv, int expert,
                                  const void * q8k_activation_row, int n_tokens,
                                  float * out_rows, void * stream) {
    std::lock_guard<std::mutex> lk(g.mtx);
    return gemv_locked(tv, expert, q8k_activation_row, n_tokens, out_rows, (cudaStream_t) stream);
}

extern "C" int c1_mixed_gpu_gemv_batch(const c1_mixed_gpu_tensor_view * tv,
                                        const int * experts, int n_experts,
                                        const void * const * q8k_rows,
                                        float * const * out_rows, void * stream) {
    if (!experts || !q8k_rows || !out_rows || n_experts <= 0) {
        std::lock_guard<std::mutex> lk(g.mtx);
        set_err("bad batch argument");
        return -1;
    }
    std::lock_guard<std::mutex> lk(g.mtx);
    for (int i = 0; i < n_experts; ++i) {
        const int rc = gemv_locked(tv, experts[i], q8k_rows[i], 1, out_rows[i], (cudaStream_t) stream);
        if (rc != 0) return rc;
    }
    return 0;
}

extern "C" void c1_mixed_gpu_shutdown(void) {
    std::lock_guard<std::mutex> lk(g.mtx);
    if (g.bounce) { cudaFreeHost(g.bounce); g.bounce = nullptr; g.bounce_cap = 0; }
    if (g.dev_w) { cudaFree(g.dev_w); g.dev_w = nullptr; g.dev_w_cap = 0; }
    if (g.dev_y) { cudaFree(g.dev_y); g.dev_y = nullptr; g.dev_y_cap = 0; }
    if (g.dev_out) { cudaFree(g.dev_out); g.dev_out = nullptr; g.dev_out_cap = 0; }
    if (g.data) { munmap((void *) g.data, g.data_len); g.data = nullptr; g.data_len = 0; }
    if (g.fd >= 0) { close(g.fd); g.fd = -1; }
    g.tensors.clear();
    g.inited = false;
}

extern "C" const char * c1_mixed_gpu_last_error(void) {
    return g.err.c_str();
}