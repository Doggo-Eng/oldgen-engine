// OG-4.2: 1-layer synthetic-or-real c1_mixed_gpu_gemv test.
//
// Picks one real expert of each mixed type from the OG33MIX1 sidecars, runs
// c1_mixed_gpu_gemv on it, and checks it against a CPU dequant+dot that uses
// the identical Q8_1 activation the GPU sees. Also times repeated streamed
// GEMVs so the DDR3 card has a PCIe number for this path.
//
// Exit 0 = every type present passed. Prints C1_MIXED_GPU_TEST lines.
#include "c1-mixed-gpu.h"
#include "ggml.h"

#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

extern "C" void dequantize_row_q8_K(const void * x, float * y, int64_t k);

struct rec { uint32_t type; uint64_t off, nbytes; };
struct tens { std::string name; int64_t ne, n00, n01; std::vector<rec> r; };

static bool load_table(const char * path, std::vector<tens> & out) {
    FILE * f = fopen(path, "rb");
    if (!f) return false;
    char magic[8]; uint32_t ver = 0, nt = 0;
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "OG33MIX1", 8) ||
        fread(&ver, 4, 1, f) != 1 || fread(&nt, 4, 1, f) != 1 || ver != 1) { fclose(f); return false; }
    out.resize(nt);
    for (uint32_t i = 0; i < nt; ++i) {
        char name[96]; uint64_t ne = 0, n00 = 0, n01 = 0;
        if (fread(name, 1, 96, f) != 96 || fread(&ne, 8, 1, f) != 1 ||
            fread(&n00, 8, 1, f) != 1 || fread(&n01, 8, 1, f) != 1) { fclose(f); return false; }
        name[95] = 0;
        out[i].name = name; out[i].ne = (int64_t) ne; out[i].n00 = (int64_t) n00; out[i].n01 = (int64_t) n01;
        out[i].r.resize(ne);
        for (uint64_t e = 0; e < ne; ++e) {
            uint32_t pad = 0;
            if (fread(&out[i].r[e].type, 4, 1, f) != 1 || fread(&pad, 4, 1, f) != 1 ||
                fread(&out[i].r[e].off, 8, 1, f) != 1 || fread(&out[i].r[e].nbytes, 8, 1, f) != 1) { fclose(f); return false; }
        }
    }
    fclose(f);
    return true;
}

// Same Q8_K -> Q8_1 requant the GPU path does, then back to float.
static void q81_roundtrip(const float * x, float * y, int64_t n) {
    for (int64_t j = 0; j < n; j += QK8_1) {
        float amax = 0.0f;
        for (int l = 0; l < QK8_1; ++l) amax = std::max(amax, std::fabs(x[j + l]));
        const float qd = amax / 127.0f;
        const float iqd = qd != 0.0f ? 1.0f / qd : 0.0f;
        for (int l = 0; l < QK8_1; ++l) {
            const int q = (int) std::lrintf(x[j + l] * iqd);
            y[j + l] = qd * q;
        }
    }
}

// Minimal Q8_K quantizer (ggml_quantize_chunk has no Q8_K case in this tree).
static void q8k_quant(const float * x, uint8_t * out, int64_t n) {
    block_q8_K * y = (block_q8_K *) out;
    for (int64_t b = 0; b < n / QK_K; ++b) {
        float amax = 0.0f;
        for (int l = 0; l < QK_K; ++l) amax = std::max(amax, std::fabs(x[b * QK_K + l]));
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        y[b].d = d;
        for (int l = 0; l < QK_K; ++l) y[b].qs[l] = (int8_t) std::lrintf(x[b * QK_K + l] * id);
        std::memset(y[b].bsums, 0, sizeof(y[b].bsums));
    }
}

static int test_one(const char * label, uint32_t type, int64_t n00, int64_t n01,
                    uint64_t off, uint64_t nbytes, int n_tokens) {
    const size_t row_size = ggml_row_size((ggml_type) type, n00);
    if (row_size * (size_t) n01 > nbytes) {
        std::printf("C1_MIXED_GPU_TEST %s type=%u SKIP nbytes too small\n", label, type);
        return 0;
    }
    std::vector<float> act((size_t) n00 * n_tokens);
    uint32_t seed = 1234u + type * 7u + n_tokens;
    for (size_t i = 0; i < act.size(); ++i) {
        seed = seed * 1664525u + 1013904223u;
        act[i] = 2.0f * (float) (seed >> 8) / 16777216.0f - 1.0f;
    }
    const size_t q8k_row = ggml_row_size(GGML_TYPE_Q8_K, n00);
    std::vector<uint8_t> q8k(q8k_row * n_tokens);
    for (int t = 0; t < n_tokens; ++t) {
        q8k_quant(act.data() + (size_t) t * n00, q8k.data() + (size_t) t * q8k_row, n00);
    }
    std::vector<float> q8k_f((size_t) n00 * n_tokens), act_q81((size_t) n00 * n_tokens);
    for (int t = 0; t < n_tokens; ++t) {
        dequantize_row_q8_K(q8k.data() + (size_t) t * q8k_row, q8k_f.data() + (size_t) t * n00, n00);
        q81_roundtrip(q8k_f.data() + (size_t) t * n00, act_q81.data() + (size_t) t * n00, n00);
    }

    c1_mixed_gpu_tensor_view tv;
    std::memset(&tv, 0, sizeof(tv));
    tv.type = type; tv.n_experts = 1; tv.ne00 = n00; tv.ne01 = n01;
    tv.off = &off; tv.nbytes = &nbytes; tv.types = nullptr;

    std::vector<float> gpu((size_t) n01 * n_tokens, -999.0f);
    const int rc = c1_mixed_gpu_gemv(&tv, 0, q8k.data(), n_tokens, gpu.data(), nullptr);
    if (rc != 0) {
        std::printf("C1_MIXED_GPU_TEST %s type=%u FAIL gemv: %s\n", label, type, c1_mixed_gpu_last_error());
        return 1;
    }

    const ggml_type_traits * tt = ggml_get_type_traits((ggml_type) type);
    std::vector<float> wf(n00);
    double max_abs = 0.0, max_ref = 0.0;
    const uint8_t * base = nullptr; // gemv already validated; re-read via mmap below
    (void) base;
    // Re-open the data slab for the CPU reference row bytes.
    static std::vector<uint8_t> dummy;
    (void) dummy;
    // The caller passes the slab through a file-scope mmap set in main.
    extern const uint8_t * g_test_data;
    for (int t = 0; t < n_tokens; ++t) {
        const float * y = act_q81.data() + (size_t) t * n00;
        for (int64_t r = 0; r < n01; ++r) {
            tt->to_float(g_test_data + off + (size_t) r * row_size, wf.data(), n00);
            double ref = 0.0;
            for (int64_t i = 0; i < n00; ++i) ref += (double) wf[i] * y[i];
            const double got = gpu[(size_t) t * n01 + r];
            max_abs = std::max(max_abs, std::fabs(got - ref));
            max_ref = std::max(max_ref, std::fabs(ref));
        }
    }
    const double tol = 2e-3 * (1.0 + max_ref);
    const bool pass = max_abs <= tol;
    std::printf("C1_MIXED_GPU_TEST %s type=%u n_tokens=%d rows=%lld max_abs=%.6g max_ref=%.6g tol=%.6g %s\n",
                label, type, n_tokens, (long long) n01, max_abs, max_ref, tol, pass ? "PASS" : "FAIL");

    if (n_tokens == 1) {
        const int iters = 20;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            if (c1_mixed_gpu_gemv(&tv, 0, q8k.data(), 1, gpu.data(), nullptr) != 0) return 1;
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
        const double gbps = (double) nbytes / us / 1e3;
        std::printf("C1_MIXED_GPU_PERF %s type=%u bytes=%llu us=%.1f gbps=%.3f\n",
                    label, type, (unsigned long long) nbytes, us, gbps);
    }
    return pass ? 0 : 1;
}

const uint8_t * g_test_data = nullptr;

static int run_sidecar(const char * label, const char * table, const char * data,
                       const std::vector<uint32_t> & wanted) {
    std::vector<tens> ts;
    if (!load_table(table, ts)) { std::printf("C1_MIXED_GPU_TEST %s TABLE_FAIL\n", label); return 1; }
    if (c1_mixed_gpu_init(table, data, 0) != 0) {
        std::printf("C1_MIXED_GPU_TEST %s INIT_FAIL %s\n", label, c1_mixed_gpu_last_error());
        return 1;
    }
    FILE * f = fopen(data, "rb");
    if (!f) { std::printf("C1_MIXED_GPU_TEST %s DATA_OPEN_FAIL\n", label); return 1; }
    fseek(f, 0, SEEK_END);
    const long long len = ftell(f);
    fclose(f);
    int fd = open(data, O_RDONLY);
    if (fd < 0) { std::printf("C1_MIXED_GPU_TEST %s DATA_OPEN_FAIL\n", label); return 1; }
    void * map = mmap(nullptr, (size_t) len, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (map == MAP_FAILED) { std::printf("C1_MIXED_GPU_TEST %s MMAP_FAIL\n", label); return 1; }
    g_test_data = (const uint8_t *) map;

    int fails = 0;
    for (uint32_t type : wanted) {
        bool found = false;
        for (const tens & t : ts) {
            for (int64_t e = 0; e < t.ne; ++e) {
                if (t.r[e].type != type) continue;
                found = true;
                fails += test_one(label, type, t.n00, t.n01, t.r[e].off, t.r[e].nbytes, 1);
                if (type == GGML_TYPE_IQ2_XXS) {
                    fails += test_one(label, type, t.n00, t.n01, t.r[e].off, t.r[e].nbytes, 2);
                }
                break;
            }
            if (found) break;
        }
        if (!found) std::printf("C1_MIXED_GPU_TEST %s type=%u NOT_PRESENT\n", label, type);
    }
    munmap((void *) map, (size_t) len);
    g_test_data = nullptr;
    c1_mixed_gpu_shutdown();
    return fails;
}

int main(int argc, char ** argv) {
    const char * t245 = argc > 1 ? argv[1] : "/models/og33/mixed.table";
    const char * d245 = argc > 2 ? argv[2] : "/models/og33/mixed.data";
    const char * t195 = argc > 3 ? argv[3] : "/models/og33/mixed195.table";
    const char * d195 = argc > 4 ? argv[4] : "/models/og33/mixed195.data";
    int fails = 0;
    fails += run_sidecar("2.45", t245, d245,
                         {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ3_XXS, GGML_TYPE_Q4_K});
    fails += run_sidecar("1.95", t195, d195,
                         {GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS});
    std::printf("C1_MIXED_GPU_TEST: %s\n", fails ? "FAIL" : "ALL_PASS");
    return fails ? 1 : 0;
}