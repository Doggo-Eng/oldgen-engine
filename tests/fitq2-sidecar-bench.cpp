// OG-FITQ-2: DS-1214 real-weight cold-expert sidecar benchmark.
//
// Reads the zero-waste HTTP-Range slice produced by
// scripts/fitq/ds1214_sidecar_extract.py (L04 top-N routed experts of the
// MIT AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw, FITQ 1.0 t3) and
// measures P620 CPU AVX2 + RTX A4000 PCIe-streamed / resident __dp4a / mma
// GB/s, 40-layer projected ms/tok, and CPU-vs-GPU cosine.
//
// This is the real DS-1214 sidecar measurement; it uses the upstream
// pre-calibrated FITQ 1.0 t3 tiles because Morrowmake's FITQ 2.0 encoder is
// not public yet. It is not a substitute for a local fq1p75/fq2p5 encode.
#include "fitq-codec.h"
#include "fitq-cpu.h"
#include "fitq2-codec.h"
#include "c1-fitq-gpu.h"

#include <cuda_runtime.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <chrono>
#include <string>
#include <vector>

#include "json.hpp"

using json = nlohmann::json;

static double now_us(void) {
    return std::chrono::duration<double, std::micro>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

static uint32_t rng_state = 0x51DECAFEu;
static uint32_t xr(void) {
    uint32_t x = rng_state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    rng_state = x;
    return x;
}

struct Part { size_t off = 0, len = 0; };

static Part part_of(const json & j) {
    Part p;
    p.off = j.value("off", (size_t) 0);
    p.len = j.value("len", (size_t) 0);
    return p;
}

int main(int argc, char ** argv) {
    std::string dir;
    int iters = 20, layers_total = 40;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--dir") && i + 1 < argc) dir = argv[++i];
        else if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--layers-total") && i + 1 < argc) layers_total = atoi(argv[++i]);
        else { fprintf(stderr, "unknown arg %s\n", argv[i]); return 2; }
    }
    if (dir.empty()) {
        fprintf(stderr, "usage: %s --dir <sidecar-dir> [--iters N] [--layers-total N]\n", argv[0]);
        return 2;
    }
    FILE * bf = fopen((dir + "/blob.bin").c_str(), "rb");
    if (!bf) { printf("FITQ2_SIDECAR: FAIL blob missing\n"); return 1; }
    fseek(bf, 0, SEEK_END);
    const size_t blob_n = (size_t) ftell(bf);
    fseek(bf, 0, SEEK_SET);
    std::vector<uint8_t> blob(blob_n);
    if (fread(blob.data(), 1, blob_n, bf) != blob_n) { fclose(bf); return 1; }
    fclose(bf);
    json index;
    try {
        FILE * jf = fopen((dir + "/index.json").c_str(), "rb");
        if (!jf) { printf("FITQ2_SIDECAR: FAIL index missing\n"); return 1; }
        std::string text;
        char buf[65536];
        size_t n;
        while ((n = fread(buf, 1, sizeof(buf), jf)) > 0) text.append(buf, n);
        fclose(jf);
        index = json::parse(text);
    } catch (const std::exception & e) {
        printf("FITQ2_SIDECAR: FAIL index json %s\n", e.what());
        return 1;
    }
    const fitq_code_type * code = fitq_code_type_by_name("t3");
    cudaSetDevice(0);
    double total_cpu_us = 0, total_stream_us = 0, total_resident_us = 0, total_bytes = 0;
    int failures = 0, matrices = 0;
    for (auto it = index["records"].begin(); it != index["records"].end(); ++it) {
        const std::string name = it.key();
        const json & r = it.value();
        const int N = r.value("N", 0), K = r.value("K", 0);
        const float unit = r.value("unit", 0.0f);
        const int rot_in = r.value("rot_in", 1), rot_out = r.value("rot_out", 1);
        const std::string sign_in = r.value("sign_in", "");
        const Part ps = part_of(r["parts"]["streams"]);
        const Part pr = part_of(r["parts"]["s_row"]);
        const Part po = part_of(r["parts"]["out_signs"]);
        if (ps.off + ps.len > blob_n || pr.off + pr.len > blob_n) {
            printf("FITQ2_SIDECAR: FAIL part range %s\n", name.c_str());
            return 1;
        }
        const uint8_t * streams = blob.data() + ps.off;
        const uint16_t * srow = (const uint16_t *) (blob.data() + pr.off);
        const uint32_t * out_signs = (const uint32_t *) (blob.data() + po.off);
        const uint32_t * sign_in_bits = nullptr;
        if (!sign_in.empty() && index["signs"].contains(sign_in)) {
            const Part si = part_of(index["signs"][sign_in]);
            sign_in_bits = (const uint32_t *) (blob.data() + si.off);
        }
        std::vector<float> x(K), xt(K);
        for (int k = 0; k < K; ++k)
            x[k] = 2.0f * (float) (xr() >> 8) / 16777216.0f - 1.0f;
        fitq_rot_in(x.data(), K, rot_in, (const uint8_t *) sign_in_bits, xt.data());
        std::vector<int8_t> a(K);
        float amax = 0.0f;
        fitq_a8_quant(xt.data(), K, a.data(), &amax);
        const int32_t sum_a = fitq_sum_a8(a.data(), K);
        std::vector<float> out_cpu(N);
        const double c0 = now_us();
        for (int it2 = 0; it2 < iters; ++it2) {
            fitq_cpu_gemv_packed(code, (const uint32_t *) streams, N, K, unit, srow,
                                 a.data(), sum_a, amax, out_cpu.data());
        }
        const double cpu_us = (now_us() - c0) / iters;
        if (rot_out > 1) fitq2_post_gemv(out_cpu.data(), N, rot_out, out_signs);
        // GPU resident + streamed.
        uint8_t * d_streams = nullptr;
        uint16_t * d_srow = nullptr;
        int8_t * d_a = nullptr;
        float * d_out = nullptr;
        cudaMalloc(&d_streams, ps.len);
        cudaMalloc(&d_srow, pr.len);
        cudaMalloc(&d_a, K);
        cudaMalloc(&d_out, (size_t) N * 4);
        cudaMemcpy(d_srow, srow, pr.len, cudaMemcpyHostToDevice);
        cudaMemcpy(d_a, a.data(), K, cudaMemcpyHostToDevice);
        uint8_t * pinned = nullptr;
        cudaHostAlloc(&pinned, ps.len, cudaHostAllocDefault);
        memcpy(pinned, streams, ps.len);
        c1_fitq_tensor_view tv;
        memset(&tv, 0, sizeof(tv));
        tv.code_index = 2; // t3
        tv.N = N; tv.K = K; tv.streams = (const uint32_t *) d_streams;
        tv.s_row = d_srow; tv.unit = unit;
        cudaMemcpy(d_streams, pinned, ps.len, cudaMemcpyHostToDevice);
        for (int it2 = 0; it2 < 3; ++it2) c1_fitq_gemv(&tv, d_a, sum_a, amax, d_out, nullptr);
        cudaDeviceSynchronize();
        const double r0 = now_us();
        for (int it2 = 0; it2 < iters; ++it2) c1_fitq_gemv(&tv, d_a, sum_a, amax, d_out, nullptr);
        cudaDeviceSynchronize();
        const double resident_us = (now_us() - r0) / iters;
        std::vector<float> out_gpu(N);
        cudaMemcpy(out_gpu.data(), d_out, (size_t) N * 4, cudaMemcpyDeviceToHost);
        if (rot_out > 1) fitq2_post_gemv(out_gpu.data(), N, rot_out, out_signs);
        const double s0 = now_us();
        for (int it2 = 0; it2 < iters; ++it2) {
            cudaMemcpyAsync(d_streams, pinned, ps.len, cudaMemcpyHostToDevice, 0);
            c1_fitq_gemv(&tv, d_a, sum_a, amax, d_out, nullptr);
        }
        cudaDeviceSynchronize();
        const double stream_us = (now_us() - s0) / iters;
        double dot = 0, na = 0, nb = 0;
        for (int n = 0; n < N; ++n) {
            dot += (double) out_cpu[n] * out_gpu[n];
            na += (double) out_cpu[n] * out_cpu[n];
            nb += (double) out_gpu[n] * out_gpu[n];
        }
        const double cosine = dot / (sqrt(na) * sqrt(nb) + 1e-30);
        const bool pass = cosine > 0.9999;
        if (!pass) ++failures;
        const double bytes = (double) (ps.len + pr.len);
        printf("FITQ2_SIDECAR_MAT: %s name=%s N=%d K=%d cpu_us=%.2f stream_us=%.2f "
               "resident_us=%.2f stream_GBps=%.2f resident_GBps=%.2f cosine=%.6f\n",
               pass ? "PASS" : "FAIL", name.c_str(), N, K, cpu_us, stream_us,
               resident_us, bytes / (stream_us * 1e-6) / 1e9,
               bytes / (resident_us * 1e-6) / 1e9, cosine);
        total_cpu_us += cpu_us;
        total_stream_us += stream_us;
        total_resident_us += resident_us;
        total_bytes += bytes;
        ++matrices;
        cudaFreeHost(pinned);
        cudaFree(d_streams); cudaFree(d_srow); cudaFree(d_a); cudaFree(d_out);
    }
    const double scale = (double) layers_total;
    printf("FITQ2_SIDECAR: %s label=ds1214_l04_fitq1_t3 matrices=%d bytes=%.0f "
           "cpu_ms_tok=%0.3f dp4a_stream_ms_tok=%.3f dp4a_resident_ms_tok=%.3f "
           "stream_GBps=%.2f resident_GBps=%.2f og42_stream_gbps=10.3-11.8 failures=%d\n",
           failures == 0 ? "PASS" : "FAIL", matrices, total_bytes,
           total_cpu_us * scale / 1000.0, total_stream_us * scale / 1000.0,
           total_resident_us * scale / 1000.0,
           total_bytes / (total_stream_us * 1e-6) / 1e9,
           total_bytes / (total_resident_us * 1e-6) / 1e9, failures);
    return failures == 0 ? 0 : 1;
}