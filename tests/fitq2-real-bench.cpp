// OG-FITQ-2: real-weight Arm A benchmark.
//
// Loads real Qwen4-35B-A3B FITQ2 MoE layers from a staged manifest, rotates
// and A8-quantizes one activation, and measures CPU AVX2, CUDA streamed
// (__dp4a decode / mma prefill) and CUDA device-resident GB/s and ms/tok,
// plus A8-vs-FP32 rotated dot cosine/relative error.
//
//   fitq2-real-bench --dir DIR --label 1p75 [--layer 0] [--experts 8]
//                    [--iters 20] [--layers-total 40]
#include "fitq2-codec.h"
#include "fitq2-cpu.h"
#include "c1-fitq2-gpu.h"

#include <cuda_runtime.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <chrono>
#include <string>
#include <vector>

static double now_us(void) {
    return std::chrono::duration<double, std::micro>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

static uint32_t rng_state = 0xC001D00Du;
static uint32_t xr(void) {
    uint32_t x = rng_state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    rng_state = x;
    return x;
}

static void fwht_block(float * y, int b) {
    for (int h = 1; h < b; h <<= 1)
        for (int i = 0; i < b; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                const float u = y[j], v = y[j + h];
                y[j] = u + v;
                y[j + h] = u - v;
            }
    const float sc = 1.0f / sqrtf((float) b);
    for (int j = 0; j < b; ++j) y[j] *= sc;
}

// R_in: signs then orthonormal FWHT per rot_in block.
static void rotate_activation(const float * x, int K, int rot_in,
                              const uint32_t * sign_bits, float * out) {
    for (int i = 0; i < K; ++i) {
        float v = x[i];
        if (sign_bits && ((sign_bits[i / 32] >> (i % 32)) & 1u)) v = -v;
        out[i] = v;
    }
    if (rot_in > 1) for (int j = 0; j < K; j += rot_in) fwht_block(out + j, rot_in);
}

static void a8_quant(const float * x, int K, int8_t * a, int32_t * sum_a, float * amax_out) {
    float amax = 1e-8f;
    for (int k = 0; k < K; ++k) if (fabsf(x[k]) > amax) amax = fabsf(x[k]);
    int32_t sum = 0;
    for (int k = 0; k < K; ++k) {
        float v = nearbyintf(x[k] * (127.0f / amax));
        if (v > 127.0f) v = 127.0f;
        if (v < -127.0f) v = -127.0f;
        a[k] = (int8_t) v;
        sum += (int8_t) v;
    }
    *sum_a = sum;
    *amax_out = amax;
}

struct Mat {
    const fitq2::Record * rec = nullptr;
    int N = 0, K = 0;
    const uint8_t * streams = nullptr;
    const float * srow = nullptr;
    const uint32_t * signs_in = nullptr;
    const uint32_t * out_signs = nullptr;
    float unit = 0.0f;
    size_t bytes = 0;
};

static bool resolve_mat(fitq2::Container & c, const std::string & name, Mat & m) {
    const fitq2::Record * r = c.find(name);
    if (!r || !r->bound || r->kind != "packed") return false;
    m.rec = r;
    m.N = (int) r->shape[0];
    m.K = (int) r->shape[1];
    const fitq2::Part * st = r->part("streams");
    const fitq2::Part * sr = r->part("s_row");
    if (!st || !sr) return false;
    m.streams = st->data;
    m.srow = (const float *) sr->data;
    m.unit = r->unit;
    const fitq2::Part * os = r->part("out_signs");
    m.out_signs = os ? (const uint32_t *) os->data : nullptr;
    if (!r->sign_in.empty()) {
        const fitq2::Record * sir = c.find(r->sign_in);
        if (sir && sir->bound) m.signs_in = (const uint32_t *) sir->part("bits")->data;
    }
    m.bytes = st->size + sr->size;
    return true;
}

struct GpuBuf {
    uint8_t * streams = nullptr;
    float * srow = nullptr;
    float * out = nullptr;
    int8_t * a = nullptr;
    int32_t * sum = nullptr;
    float * amax = nullptr;
    uint32_t * out_signs = nullptr;
    uint8_t * pinned = nullptr;
    size_t pinned_bytes = 0;

    void free_all() {
        if (streams) cudaFree(streams);
        if (srow) cudaFree(srow);
        if (out) cudaFree(out);
        if (a) cudaFree(a);
        if (sum) cudaFree(sum);
        if (amax) cudaFree(amax);
        if (out_signs) cudaFree(out_signs);
        if (pinned) cudaFreeHost(pinned);
        *this = GpuBuf();
    }
};

int main(int argc, char ** argv) {
    std::string dir, label = "1p75";
    int layer = 0, n_experts = 8, iters = 20, layers_total = 40;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--dir") && i + 1 < argc) dir = argv[++i];
        else if (!strcmp(argv[i], "--label") && i + 1 < argc) label = argv[++i];
        else if (!strcmp(argv[i], "--layer") && i + 1 < argc) layer = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--experts") && i + 1 < argc) n_experts = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--layers-total") && i + 1 < argc) layers_total = atoi(argv[++i]);
        else { fprintf(stderr, "unknown arg %s\n", argv[i]); return 2; }
    }
    fitq2::Container c;
    fitq2::OpenOptions opts;
    opts.roles = {"experts", "signs"};
    opts.verify_tensor_sha = false; // conformance already checked every part
    std::string err;
    if (!fitq2::open_dir(dir, c, err, opts)) {
        printf("FITQ2_REAL: FAIL label=%s open: %s\n", label.c_str(), err.c_str());
        return 1;
    }
    cudaSetDevice(0);
    int l2 = 0, win = 0, mma = 0;
    c1_fitq2_device_caps(0, &l2, &win, &mma);
    const int l2_attached = (l2 >= 24) ? 1 : 0;
    printf("FITQ2_REAL_DEVICE: label=%s l2_mb=%d max_window_mb=%d has_mma=%d l2_hint_attached=%d\n",
           label.c_str(), l2, win, mma, l2_attached);

    double total_cpu_us = 0.0, total_stream_us = 0.0, total_resident_us = 0.0;
    double total_mma_us = 0.0, total_bytes = 0.0;
    int failures = 0;
    for (int e = 0; e < n_experts; ++e) {
        for (int mk = 0; mk < 2; ++mk) {
            const char * suffix = mk == 0 ? "gate_up" : "down";
            const std::string name = "model.language_model.layers." + std::to_string(layer) +
                                     ".mlp.experts." + std::to_string(e) + "." + suffix;
            Mat m;
            if (!resolve_mat(c, name, m)) {
                printf("FITQ2_REAL: FAIL label=%s missing %s\n", label.c_str(), name.c_str());
                return 1;
            }
            const int N = m.N, K = m.K;
            // Deterministic activation, rotated by the record's own signs.
            std::vector<float> x(K), xt(K);
            for (int k = 0; k < K; ++k)
                x[k] = 2.0f * (float) (xr() >> 8) / 16777216.0f - 1.0f;
            rotate_activation(x.data(), K, m.rec->rot_in, m.signs_in, xt.data());
            std::vector<int8_t> a(K);
            int32_t sum_a = 0;
            float amax = 0.0f;
            a8_quant(xt.data(), K, a.data(), &sum_a, &amax);
            // CPU AVX2 (A8).
            std::vector<float> out_cpu(N);
            const double c0 = now_us();
            for (int it = 0; it < iters; ++it) {
                fitq2_cpu_gemv(m.rec->code_type, m.streams, N, K, m.unit, m.srow,
                               a.data(), sum_a, amax, out_cpu.data());
            }
            const double cpu_us = (now_us() - c0) / iters;
            if (m.rec->rot_out > 1) fitq2_post_gemv(out_cpu.data(), N, m.rec->rot_out, m.out_signs);
            // Exact FP32 rotated dot reference (no A8), same post-rotation.
            std::vector<float> wref((size_t) N * K);
            fitq2_decode_matrix_rotated(m.rec->code_type, m.streams, m.srow, N, K, m.unit, wref.data());
            std::vector<float> out_exact(N, 0.0f);
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                const float * wr = &wref[(size_t) n * K];
                for (int k = 0; k < K; ++k) acc += (double) wr[k] * xt[k];
                out_exact[n] = (float) acc;
            }
            if (m.rec->rot_out > 1) fitq2_post_gemv(out_exact.data(), N, m.rec->rot_out, m.out_signs);
            double dot = 0.0, na = 0.0, nb = 0.0, absdiff = 0.0, absref = 0.0;
            for (int n = 0; n < N; ++n) {
                dot += (double) out_cpu[n] * out_exact[n];
                na += (double) out_cpu[n] * out_cpu[n];
                nb += (double) out_exact[n] * out_exact[n];
                absdiff += fabs((double) out_cpu[n] - out_exact[n]);
                absref += fabs((double) out_exact[n]);
            }
            const double cosine = dot / (sqrt(na) * sqrt(nb) + 1e-30);
            const double rel_err = absdiff / (absref + 1e-30);
            // GPU buffers.
            GpuBuf g;
            cudaMalloc(&g.streams, m.bytes);
            cudaMalloc(&g.srow, (size_t) N * 4);
            cudaMalloc(&g.out, (size_t) N * 4);
            cudaMalloc(&g.a, (size_t) K);
            cudaMalloc(&g.sum, 4);
            cudaMalloc(&g.amax, 4);
            if (m.out_signs) {
                const size_t os_bytes = (size_t) ((N + 31) / 32) * 4;
                cudaMalloc(&g.out_signs, os_bytes);
                cudaMemcpy(g.out_signs, m.out_signs, os_bytes, cudaMemcpyHostToDevice);
            }
            cudaMemcpy(g.srow, m.srow, (size_t) N * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(g.a, a.data(), (size_t) K, cudaMemcpyHostToDevice);
            cudaMemcpy(g.sum, &sum_a, 4, cudaMemcpyHostToDevice);
            cudaMemcpy(g.amax, &amax, 4, cudaMemcpyHostToDevice);
            cudaHostAlloc(&g.pinned, m.bytes, cudaHostAllocDefault);
            memcpy(g.pinned, m.streams, m.bytes);
            c1_fitq2_tensor_view tv;
            memset(&tv, 0, sizeof(tv));
            tv.code_index = (int) (m.rec->code_type - FITQ2_CODE_TYPES);
            tv.N = N; tv.K = K; tv.streams = g.streams; tv.s_row = g.srow;
            tv.unit = m.unit; tv.rot_out = m.rec->rot_out; tv.out_signs = g.out_signs;
            // Device-resident dp4a decode (weights copied once).
            cudaMemcpy(g.streams, g.pinned, m.bytes, cudaMemcpyHostToDevice);
            for (int it = 0; it < 3; ++it) c1_fitq2_gemv(&tv, g.a, g.sum, g.amax, 1, g.out, nullptr);
            cudaDeviceSynchronize();
            const double r0 = now_us();
            for (int it = 0; it < iters; ++it)
                c1_fitq2_gemv(&tv, g.a, g.sum, g.amax, 1, g.out, nullptr);
            cudaDeviceSynchronize();
            const double resident_us = (now_us() - r0) / iters;
            std::vector<float> out_gpu(N);
            cudaMemcpy(out_gpu.data(), g.out, (size_t) N * 4, cudaMemcpyDeviceToHost);
            // PCIe-streamed dp4a decode: copy weights each iteration.
            const double s0 = now_us();
            for (int it = 0; it < iters; ++it) {
                cudaMemcpyAsync(g.streams, g.pinned, m.bytes, cudaMemcpyHostToDevice, 0);
                c1_fitq2_gemv(&tv, g.a, g.sum, g.amax, 1, g.out, nullptr);
            }
            cudaDeviceSynchronize();
            const double stream_us = (now_us() - s0) / iters;
            // mma prefill/verify throughput at M=8 (same weights, 8 rows).
            std::vector<int8_t> a8((size_t) 8 * K);
            std::vector<int32_t> sum8(8, sum_a);
            std::vector<float> amax8(8, amax);
            for (int m8 = 0; m8 < 8; ++m8) memcpy(&a8[(size_t) m8 * K], a.data(), K);
            int8_t * d_a8 = nullptr;
            int32_t * d_sum8 = nullptr;
            float * d_amax8 = nullptr, * d_out8 = nullptr;
            cudaMalloc(&d_a8, a8.size());
            cudaMalloc(&d_sum8, 32);
            cudaMalloc(&d_amax8, 32);
            cudaMalloc(&d_out8, (size_t) 8 * N * 4);
            cudaMemcpy(d_a8, a8.data(), a8.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(d_sum8, sum8.data(), 32, cudaMemcpyHostToDevice);
            cudaMemcpy(d_amax8, amax8.data(), 32, cudaMemcpyHostToDevice);
            setenv("FITQ2_FORCE_DP4A", "0", 1);
            for (int it = 0; it < 3; ++it) c1_fitq2_gemv(&tv, d_a8, d_sum8, d_amax8, 8, d_out8, nullptr);
            cudaDeviceSynchronize();
            const double m0 = now_us();
            for (int it = 0; it < iters; ++it)
                c1_fitq2_gemv(&tv, d_a8, d_sum8, d_amax8, 8, d_out8, nullptr);
            cudaDeviceSynchronize();
            const double mma_us = (now_us() - m0) / iters;
            cudaFree(d_a8); cudaFree(d_sum8); cudaFree(d_amax8); cudaFree(d_out8);
            double gdot = 0.0, gna = 0.0, gnb = 0.0;
            for (int n = 0; n < N; ++n) {
                gdot += (double) out_gpu[n] * out_exact[n];
                gna += (double) out_gpu[n] * out_gpu[n];
                gnb += (double) out_exact[n] * out_exact[n];
            }
            const double gpu_cos = gdot / (sqrt(gna) * sqrt(gnb) + 1e-30);
            const double stream_gbps = (double) m.bytes / (stream_us * 1e-6) / 1e9;
            const double resident_gbps = (double) m.bytes / (resident_us * 1e-6) / 1e9;
            const bool pass = cosine > 0.9999 && gpu_cos > 0.9999;
            if (!pass) ++failures;
            printf("FITQ2_REAL: %s label=%s layer=%d expert=%d matrix=%s code=%s N=%d K=%d "
                   "cpu_us=%.2f stream_us=%.2f resident_us=%.2f mma8_us=%.2f "
                   "stream_GBps=%.2f resident_GBps=%.2f a8_cosine=%.6f gpu_cosine=%.6f a8_rel=%.3g\n",
                   pass ? "PASS" : "FAIL", label.c_str(), layer, e, suffix, m.rec->code.c_str(),
                   N, K, cpu_us, stream_us, resident_us, mma_us, stream_gbps, resident_gbps,
                   cosine, gpu_cos, rel_err);
            total_cpu_us += cpu_us;
            total_stream_us += stream_us;
            total_resident_us += resident_us;
            total_mma_us += mma_us;
            total_bytes += (double) m.bytes;
            g.free_all();
        }
    }
    // One layer measured n_experts; project to layers_total with the same top-8.
    const double scale = (double) layers_total;
    printf("FITQ2_REAL_PROJ: label=%s layer=%d experts=%d layers=%d bytes=%.0f "
           "cpu_ms_tok=%.3f dp4a_stream_ms_tok=%.3f dp4a_resident_ms_tok=%.3f "
           "mma8_ms_tok=%.3f stream_GBps_total=%.2f resident_GBps_total=%.2f failures=%d\n",
           label.c_str(), layer, n_experts, layers_total, total_bytes,
           total_cpu_us * scale / 1000.0, total_stream_us * scale / 1000.0,
           total_resident_us * scale / 1000.0, total_mma_us * scale / 1000.0,
           total_bytes / (total_stream_us * 1e-6) / 1e9,
           total_bytes / (total_resident_us * 1e-6) / 1e9, failures);
    return failures == 0 ? 0 : 1;
}