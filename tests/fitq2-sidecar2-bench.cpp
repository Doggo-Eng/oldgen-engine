// OG-FITQ-2B: DS-1214 L04 top-32 FITQ2 sidecar bench.
// P620 CPU AVX2 + RTX A4000 PCIe-streamed/resident dp4a/mma GB/s and
// 58-layer projected ms/tok. One process per GPU/shard.
// --cpu64 N adds a 64-thread MPOL_INTERLEAVE cold-RAM CPU AVX2 pass with a
// >=4 GiB flush arena (no CUDA init); GPU paths stay single-stream per shard.
#include "fitq2-codec.h"
#include "fitq2-cpu.h"
#include "c1-fitq2-gpu.h"
#include <cuda_runtime.h>
#include <omp.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static double now_us(void) { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static uint32_t rng_state = 0xC001D00Du;
static uint32_t xr(void) { uint32_t x = rng_state; x ^= x << 13; x ^= x >> 17; x ^= x << 5; rng_state = x; return x; }
static void fwht_block(float * y, int b) {
    for (int h = 1; h < b; h <<= 1) for (int i = 0; i < b; i += 2 * h) for (int j = i; j < i + h; ++j) {
        const float u = y[j], v = y[j + h]; y[j] = u + v; y[j + h] = u - v;
    }
    const float sc = 1.0f / sqrtf((float) b);
    for (int j = 0; j < b; ++j) y[j] *= sc;
}
static void rotate_activation(const float * x, int K, int rot_in, const uint32_t * sb, float * out) {
    for (int i = 0; i < K; ++i) { float v = x[i]; if (sb && ((sb[i / 32] >> (i % 32)) & 1u)) v = -v; out[i] = v; }
    if (rot_in > 1) for (int j = 0; j < K; j += rot_in) fwht_block(out + j, rot_in);
}
static void a8_quant(const float * x, int K, int8_t * a, int32_t * sum_a, float * amax_out) {
    float amax = 1e-8f;
    for (int k = 0; k < K; ++k) if (fabsf(x[k]) > amax) amax = fabsf(x[k]);
    int32_t sum = 0;
    for (int k = 0; k < K; ++k) {
        float v = nearbyintf(x[k] * (127.0f / amax));
        if (v > 127) v = 127; if (v < -127) v = -127;
        a[k] = (int8_t) v; sum += (int8_t) v;
    }
    *sum_a = sum; *amax_out = amax;
}

struct CpuRec {
    const fitq2_code_type * code = nullptr;
    const uint8_t * streams = nullptr;
    const float * s_row = nullptr;
    int N = 0, K = 0;
    float unit = 1.0f;
    std::vector<int8_t> a;
    int32_t sum_a = 0;
    float amax = 0;
    std::vector<float> out;
};

// 64-thread cold-RAM CPU AVX2 pass. No CUDA call happens on this path.
static int run_cpu64(const std::string & dir, int shard, int iters, int threads,
                     double flush_gib, int layers_total) {
    fitq2::Container c;
    fitq2::OpenOptions opts; opts.roles = {"experts", "signs"}; opts.verify_tensor_sha = false;
    std::string err;
    if (!fitq2::open_dir(dir, c, err, opts)) { printf("FITQ2B_CPU64: FAIL open %s\n", err.c_str()); return 1; }
    std::vector<CpuRec> recs;
    double bytes = 0;
    for (const fitq2::Record & r : c.records) {
        if (r.kind != "packed" || !r.bound) continue;
        if (shard >= 0 && r.shard != shard) continue;
        const fitq2::Part * st = r.part("streams");
        const fitq2::Part * sr = r.part("s_row");
        if (!st || !sr) continue;
        CpuRec cr;
        cr.code = r.code_type;
        cr.streams = st->data;
        cr.s_row = (const float *) sr->data;
        cr.N = (int) r.shape[0]; cr.K = (int) r.shape[1]; cr.unit = r.unit;
        const uint32_t * si = nullptr;
        if (!r.sign_in.empty()) { const fitq2::Record * sir = c.find(r.sign_in); if (sir && sir->bound) si = (const uint32_t *) sir->part("bits")->data; }
        std::vector<float> x(cr.K), xt(cr.K);
        for (int k = 0; k < cr.K; ++k) x[k] = 2.0f * (float) (xr() >> 8) / 16777216.0f - 1.0f;
        rotate_activation(x.data(), cr.K, r.rot_in, si, xt.data());
        cr.a.resize(cr.K);
        a8_quant(xt.data(), cr.K, cr.a.data(), &cr.sum_a, &cr.amax);
        cr.out.resize(cr.N);
        bytes += (double) (st->size + sr->size);
        recs.push_back(std::move(cr));
    }
    if (recs.empty()) { printf("FITQ2B_CPU64: FAIL no records\n"); return 1; }
    omp_set_num_threads(threads);
    const size_t flush_bytes = (size_t) (flush_gib * 1073741824.0);
    std::vector<uint8_t> arena(flush_bytes, 0);
    double total_us = 0;
    for (int it = 0; it < iters; ++it) {
        memset(arena.data(), it, flush_bytes);  // evict sidecar from cache
        const double t0 = now_us();
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < (int) recs.size(); ++i) {
            fitq2_cpu_gemv(recs[i].code, recs[i].streams, recs[i].N, recs[i].K, recs[i].unit,
                           recs[i].s_row, recs[i].a.data(), recs[i].sum_a, recs[i].amax,
                           recs[i].out.data());
        }
        total_us += now_us() - t0;
    }
    const double per_us = total_us / iters;
    printf("FITQ2B_CPU64: threads=%d records=%zu bytes=%.0f flush_gib=%.1f iters=%d "
           "cpu_ms_tok=%.3f cpu_GBps=%.2f\n",
           threads, recs.size(), bytes, flush_gib, iters,
           per_us * layers_total / 1000.0, bytes / (per_us * 1e-6) / 1e9);
    return 0;
}

int main(int argc, char ** argv) {
    std::string dir;
    int device = 0, shard = -1, iters = 20, layers_total = 58, cpu64 = 0;
    double flush_gib = 4.0;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--dir") && i + 1 < argc) dir = argv[++i];
        else if (!strcmp(argv[i], "--device") && i + 1 < argc) device = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--shard") && i + 1 < argc) shard = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--layers-total") && i + 1 < argc) layers_total = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cpu64") && i + 1 < argc) cpu64 = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--flush-gib") && i + 1 < argc) flush_gib = atof(argv[++i]);
        else { fprintf(stderr, "bad arg %s\n", argv[i]); return 2; }
    }
    if (dir.empty()) {
        fprintf(stderr, "usage: %s --dir <sidecar-dir> [--device N] [--shard N] [--iters N] [--layers-total N] [--cpu64 N] [--flush-gib F]\n", argv[0]);
        return 2;
    }
    if (cpu64 > 0) return run_cpu64(dir, shard, iters, cpu64, flush_gib, layers_total);
    fitq2::Container c;
    fitq2::OpenOptions opts; opts.roles = {"experts", "signs"}; opts.verify_tensor_sha = false;
    std::string err;
    if (!fitq2::open_dir(dir, c, err, opts)) { printf("FITQ2B_BENCH: FAIL open %s\n", err.c_str()); return 1; }
    cudaSetDevice(device);
    double cpu_us = 0, stream_us = 0, resident_us = 0, mma_us = 0, bytes = 0;
    int records = 0;
    for (const fitq2::Record & r : c.records) {
        if (r.kind != "packed" || !r.bound) continue;
        if (shard >= 0 && r.shard != shard) continue;
        const int N = (int) r.shape[0], K = (int) r.shape[1];
        const fitq2::Part * st = r.part("streams");
        const fitq2::Part * sr = r.part("s_row");
        if (!st || !sr) continue;
        const uint32_t * si = nullptr, * os = nullptr;
        if (!r.sign_in.empty()) { const fitq2::Record * sir = c.find(r.sign_in); if (sir && sir->bound) si = (const uint32_t *) sir->part("bits")->data; }
        if (const fitq2::Part * op = r.part("out_signs")) os = (const uint32_t *) op->data;
        std::vector<float> x(K), xt(K);
        for (int k = 0; k < K; ++k) x[k] = 2.0f * (float) (xr() >> 8) / 16777216.0f - 1.0f;
        rotate_activation(x.data(), K, r.rot_in, si, xt.data());
        std::vector<int8_t> a(K);
        int32_t sum_a = 0; float amax = 0;
        a8_quant(xt.data(), K, a.data(), &sum_a, &amax);
        std::vector<float> out(N);
        const double c0 = now_us();
        for (int it = 0; it < iters; ++it) fitq2_cpu_gemv(r.code_type, st->data, N, K, r.unit, (const float *) sr->data, a.data(), sum_a, amax, out.data());
        const double cpu = (now_us() - c0) / iters;
        // GPU buffers.
        uint8_t * d_streams = nullptr; float * d_srow = nullptr, * d_out = nullptr;
        int8_t * d_a = nullptr; int32_t * d_sum = nullptr; float * d_amax = nullptr;
        uint32_t * d_os = nullptr;
        cudaMalloc(&d_streams, st->size); cudaMalloc(&d_srow, sr->size);
        cudaMalloc(&d_out, (size_t) N * 4); cudaMalloc(&d_a, K);
        cudaMalloc(&d_sum, 4); cudaMalloc(&d_amax, 4);
        if (os) { cudaMalloc(&d_os, ((N + 31) / 32) * 4); cudaMemcpy(d_os, os, ((N + 31) / 32) * 4, cudaMemcpyHostToDevice); }
        cudaMemcpy(d_srow, sr->data, sr->size, cudaMemcpyHostToDevice);
        cudaMemcpy(d_a, a.data(), K, cudaMemcpyHostToDevice);
        cudaMemcpy(d_sum, &sum_a, 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_amax, &amax, 4, cudaMemcpyHostToDevice);
        uint8_t * pinned = nullptr;
        cudaHostAlloc(&pinned, st->size, cudaHostAllocDefault);
        memcpy(pinned, st->data, st->size);
        c1_fitq2_tensor_view tv;
        memset(&tv, 0, sizeof(tv));
        tv.code_index = (int) (r.code_type - FITQ2_CODE_TYPES);
        tv.N = N; tv.K = K; tv.streams = d_streams; tv.s_row = d_srow;
        tv.unit = r.unit; tv.rot_out = r.rot_out; tv.out_signs = d_os;
        cudaMemcpy(d_streams, pinned, st->size, cudaMemcpyHostToDevice);
        for (int it = 0; it < 3; ++it) c1_fitq2_gemv(&tv, d_a, d_sum, d_amax, 1, d_out, nullptr);
        cudaDeviceSynchronize();
        const double r0 = now_us();
        for (int it = 0; it < iters; ++it) c1_fitq2_gemv(&tv, d_a, d_sum, d_amax, 1, d_out, nullptr);
        cudaDeviceSynchronize();
        const double resident = (now_us() - r0) / iters;
        const double s0 = now_us();
        for (int it = 0; it < iters; ++it) {
            cudaMemcpyAsync(d_streams, pinned, st->size, cudaMemcpyHostToDevice, 0);
            c1_fitq2_gemv(&tv, d_a, d_sum, d_amax, 1, d_out, nullptr);
        }
        cudaDeviceSynchronize();
        const double stream = (now_us() - s0) / iters;
        // mma M=8
        std::vector<int8_t> a8((size_t) 8 * K);
        std::vector<int32_t> sum8(8, sum_a);
        std::vector<float> amax8(8, amax);
        for (int m = 0; m < 8; ++m) memcpy(&a8[(size_t) m * K], a.data(), K);
        int8_t * d_a8 = nullptr; int32_t * d_sum8 = nullptr; float * d_amax8 = nullptr, * d_out8 = nullptr;
        cudaMalloc(&d_a8, a8.size()); cudaMalloc(&d_sum8, 32); cudaMalloc(&d_amax8, 32); cudaMalloc(&d_out8, (size_t) 8 * N * 4);
        cudaMemcpy(d_a8, a8.data(), a8.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_sum8, sum8.data(), 32, cudaMemcpyHostToDevice);
        cudaMemcpy(d_amax8, amax8.data(), 32, cudaMemcpyHostToDevice);
        setenv("FITQ2_FORCE_DP4A", "0", 1);
        for (int it = 0; it < 3; ++it) c1_fitq2_gemv(&tv, d_a8, d_sum8, d_amax8, 8, d_out8, nullptr);
        cudaDeviceSynchronize();
        const double m0 = now_us();
        for (int it = 0; it < iters; ++it) c1_fitq2_gemv(&tv, d_a8, d_sum8, d_amax8, 8, d_out8, nullptr);
        cudaDeviceSynchronize();
        const double mma = (now_us() - m0) / iters;
        cpu_us += cpu; stream_us += stream; resident_us += resident; mma_us += mma;
        bytes += (double) (st->size + sr->size);
        ++records;
        cudaFree(d_streams); cudaFree(d_srow); cudaFree(d_out); cudaFree(d_a); cudaFree(d_sum); cudaFree(d_amax);
        if (d_os) cudaFree(d_os);
        cudaFree(d_a8); cudaFree(d_sum8); cudaFree(d_amax8); cudaFree(d_out8); cudaFreeHost(pinned);
    }
    const double scale = layers_total;
    printf("FITQ2B_BENCH: device=%d shard=%d records=%d bytes=%.0f cpu_ms_tok=%.3f "
           "stream_ms_tok=%.3f resident_ms_tok=%.3f mma8_ms_tok=%.3f "
           "stream_GBps=%.2f resident_GBps=%.2f cpu_GBps=%.2f\n",
           device, shard, records, bytes, cpu_us * scale / 1000.0,
           stream_us * scale / 1000.0, resident_us * scale / 1000.0, mma_us * scale / 1000.0,
           bytes / (stream_us * 1e-6) / 1e9, bytes / (resident_us * 1e-6) / 1e9,
           bytes / (cpu_us * 1e-6) / 1e9);
    return records > 0 ? 0 : 1;
}