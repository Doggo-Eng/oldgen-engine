// OG-FITQ-2: CPU/CUDA FITQ 2.0 kernel cross-check + benchmark.
//
//   c1-fitq2-test [--device 0] [--code fq0p5|...|fq6|all] [--N 256] [--K 256]
//                 [--M 1] [--iters 20] [--check] [--bench] [--stream]
//                 [--dispatch-line] [--label L]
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

static uint32_t rng_state = 0x12345678u;
static uint32_t xr(void) {
    uint32_t x = rng_state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    rng_state = x;
    return x;
}

static double now_us(void) {
    return std::chrono::duration<double, std::micro>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Act {
    std::vector<int8_t> a;
    std::vector<int32_t> sum_a;
    std::vector<float> amax;
};

static void make_activation(int M, int K, Act & act) {
    act.a.resize((size_t) M * K);
    act.sum_a.assign(M, 0);
    act.amax.assign(M, 0.0f);
    for (int m = 0; m < M; ++m) {
        std::vector<float> x(K);
        float amax = 1e-8f;
        for (int k = 0; k < K; ++k) {
            x[k] = 2.0f * (float) (xr() >> 8) / 16777216.0f - 1.0f;
            if (fabsf(x[k]) > amax) amax = fabsf(x[k]);
        }
        int32_t sum = 0;
        for (int k = 0; k < K; ++k) {
            float v = nearbyintf(x[k] * (127.0f / amax));
            if (v > 127.0f) v = 127.0f;
            if (v < -127.0f) v = -127.0f;
            act.a[(size_t) m * K + k] = (int8_t) v;
            sum += (int8_t) v;
        }
        act.sum_a[m] = sum;
        act.amax[m] = amax;
    }
}

struct Expert {
    int ci, N, K;
    std::vector<uint8_t> streams;
    std::vector<float> srow;
    float unit;
    size_t weight_bytes() const { return streams.size() + srow.size() * 4; }
};

static Expert make_expert(int ci, int N, int K) {
    Expert e;
    e.ci = ci; e.N = N; e.K = K;
    const fitq2_code_type * c = &FITQ2_CODE_TYPES[ci];
    { const uint32_t ub = c->unit_bits; memcpy(&e.unit, &ub, 4); }
    e.streams.resize((size_t) (N / 16) * (K / 16) * c->W * 4);
    for (size_t i = 0; i < e.streams.size(); i += 4) {
        const uint32_t v = xr();
        memcpy(&e.streams[i], &v, 4);
    }
    e.srow.resize(N);
    for (int r = 0; r < N; ++r) e.srow[r] = 0.01f + 0.001f * (float) (xr() % 17);
    return e;
}

static void cpu_reference(const Expert & e, const Act & act, int M, std::vector<float> & out) {
    const fitq2_code_type * c = &FITQ2_CODE_TYPES[e.ci];
    out.assign((size_t) M * e.N, 0.0f);
    for (int m = 0; m < M; ++m) {
        fitq2_cpu_gemv(c, e.streams.data(), e.N, e.K, e.unit, e.srow.data(),
                       act.a.data() + (size_t) m * e.K, act.sum_a[m], act.amax[m],
                       out.data() + (size_t) m * e.N);
    }
}

static int check_code(int ci, int N, int K, int M, int device) {
    const fitq2_code_type * c = &FITQ2_CODE_TYPES[ci];
    Expert e = make_expert(ci, N, K);
    Act act;
    make_activation(M, K, act);
    std::vector<float> ref;
    cpu_reference(e, act, M, ref);

    uint8_t * d_streams = nullptr;
    float * d_srow = nullptr, * d_out = nullptr, * d_amax = nullptr;
    int8_t * d_a = nullptr;
    int32_t * d_sum = nullptr;
    cudaMalloc(&d_streams, e.streams.size());
    cudaMalloc(&d_srow, e.srow.size() * 4);
    cudaMalloc(&d_a, act.a.size());
    cudaMalloc(&d_sum, act.sum_a.size() * 4);
    cudaMalloc(&d_amax, act.amax.size() * 4);
    cudaMalloc(&d_out, (size_t) M * N * 4);
    cudaMemcpy(d_streams, e.streams.data(), e.streams.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_srow, e.srow.data(), e.srow.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_a, act.a.data(), act.a.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sum, act.sum_a.data(), act.sum_a.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_amax, act.amax.data(), act.amax.size() * 4, cudaMemcpyHostToDevice);
    c1_fitq2_tensor_view tv;
    memset(&tv, 0, sizeof(tv));
    tv.code_index = ci; tv.N = N; tv.K = K; tv.streams = d_streams;
    tv.s_row = d_srow; tv.unit = e.unit; tv.rot_out = 1;
    int rc = c1_fitq2_gemv(&tv, d_a, d_sum, d_amax, M, d_out, nullptr);
    cudaDeviceSynchronize();
    std::vector<float> got((size_t) M * N);
    cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost);
    double max_abs = 0.0, max_rel = 0.0;
    int bad = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = fabs((double) got[i] - (double) ref[i]);
        if (d > max_abs) max_abs = d;
        const double denom = fabs((double) ref[i]) > 1e-6 ? fabs((double) ref[i]) : 1e-6;
        if (d / denom > max_rel) max_rel = d / denom;
        if (d > 2e-3 * (1.0 + fabs((double) ref[i]))) ++bad;
    }
    const bool pass = rc == 0 && bad == 0;
    printf("FITQ2_GPU_CHECK: %s code=%s N=%d K=%d M=%d path=%s max_abs=%.4g max_rel=%.4g bad=%d\n",
           pass ? "PASS" : "FAIL", c->name, N, K, M, c1_fitq2_path_name(), max_abs, max_rel, bad);
    cudaFree(d_streams); cudaFree(d_srow); cudaFree(d_a); cudaFree(d_sum);
    cudaFree(d_amax); cudaFree(d_out);
    (void) device;
    return pass ? 0 : 1;
}

static int bench_code(int ci, int N, int K, int M, int iters, int stream, int device) {
    const fitq2_code_type * c = &FITQ2_CODE_TYPES[ci];
    Expert e = make_expert(ci, N, K);
    Act act;
    make_activation(M, K, act);
    uint8_t * d_streams = nullptr;
    float * d_srow = nullptr, * d_out = nullptr, * d_amax = nullptr;
    int8_t * d_a = nullptr;
    int32_t * d_sum = nullptr;
    cudaMalloc(&d_streams, e.streams.size());
    cudaMalloc(&d_srow, e.srow.size() * 4);
    cudaMalloc(&d_a, act.a.size());
    cudaMalloc(&d_sum, act.sum_a.size() * 4);
    cudaMalloc(&d_amax, act.amax.size() * 4);
    cudaMalloc(&d_out, (size_t) M * N * 4);
    cudaMemcpy(d_srow, e.srow.data(), e.srow.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_a, act.a.data(), act.a.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sum, act.sum_a.data(), act.sum_a.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_amax, act.amax.data(), act.amax.size() * 4, cudaMemcpyHostToDevice);
    uint8_t * pinned = nullptr;
    if (stream) {
        cudaHostAlloc(&pinned, e.streams.size(), cudaHostAllocDefault);
        memcpy(pinned, e.streams.data(), e.streams.size());
    } else {
        cudaMemcpy(d_streams, e.streams.data(), e.streams.size(), cudaMemcpyHostToDevice);
    }
    c1_fitq2_tensor_view tv;
    memset(&tv, 0, sizeof(tv));
    tv.code_index = ci; tv.N = N; tv.K = K; tv.streams = d_streams;
    tv.s_row = d_srow; tv.unit = e.unit; tv.rot_out = 1;
    // Warmup.
    for (int i = 0; i < 3; ++i) {
        if (stream) cudaMemcpyAsync(d_streams, pinned, e.streams.size(), cudaMemcpyHostToDevice, 0);
        c1_fitq2_gemv(&tv, d_a, d_sum, d_amax, M, d_out, nullptr);
    }
    cudaDeviceSynchronize();
    const double t0 = now_us();
    for (int i = 0; i < iters; ++i) {
        if (stream) cudaMemcpyAsync(d_streams, pinned, e.streams.size(), cudaMemcpyHostToDevice, 0);
        c1_fitq2_gemv(&tv, d_a, d_sum, d_amax, M, d_out, nullptr);
    }
    cudaDeviceSynchronize();
    const double us = (now_us() - t0) / iters;
    const double bytes = (double) e.weight_bytes();
    const double gbps = bytes / (us * 1e-6) / 1e9;
    const double ms_tok_8e = us * 8.0 / 1000.0;
    printf("FITQ2_BENCH: code=%s N=%d K=%d M=%d mode=%s path=%s bytes=%zu us=%.2f GBps=%.2f ms_tok_8e=%.3f\n",
           c->name, N, K, M, stream ? "stream" : "resident", c1_fitq2_path_name(),
           e.weight_bytes(), us, gbps, ms_tok_8e);
    if (pinned) cudaFreeHost(pinned);
    cudaFree(d_streams); cudaFree(d_srow); cudaFree(d_a); cudaFree(d_sum);
    cudaFree(d_amax); cudaFree(d_out);
    (void) device;
    return 0;
}

int main(int argc, char ** argv) {
    int device = 0, N = 256, K = 256, M = 1, iters = 20;
    int do_check = 0, do_bench = 0, stream = 0, dispatch = 0;
    std::string code = "all", label = "og-fitq2";
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--device") && i + 1 < argc) device = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--code") && i + 1 < argc) code = argv[++i];
        else if (!strcmp(argv[i], "--N") && i + 1 < argc) N = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--K") && i + 1 < argc) K = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--M") && i + 1 < argc) M = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--check")) do_check = 1;
        else if (!strcmp(argv[i], "--bench")) do_bench = 1;
        else if (!strcmp(argv[i], "--stream")) stream = 1;
        else if (!strcmp(argv[i], "--dispatch-line")) dispatch = 1;
        else if (!strcmp(argv[i], "--label") && i + 1 < argc) label = argv[++i];
        else { fprintf(stderr, "unknown arg %s\n", argv[i]); return 2; }
    }
    cudaSetDevice(device);
    int l2 = 0, win = 0, mma = 0;
    c1_fitq2_device_caps(device, &l2, &win, &mma);
    printf("FITQ2_DEVICE: device=%d l2_mb=%d max_window_mb=%d has_mma=%d\n", device, l2, win, mma);
    std::vector<int> codes;
    if (code == "all") {
        for (int i = 0; i < 15; ++i) codes.push_back(i);
    } else {
        const fitq2_code_type * c = fitq2_code_type_by_name(code.c_str());
        if (!c) { fprintf(stderr, "bad code %s\n", code.c_str()); return 2; }
        codes.push_back((int) (c - FITQ2_CODE_TYPES));
    }
    int rc = 0;
    for (int ci : codes) {
        if (do_check) rc |= check_code(ci, N, K, M, device);
        if (do_bench) rc |= bench_code(ci, N, K, M, iters, stream, device);
    }
    if (dispatch) {
        const unsigned long long fb = c1_fitq2_generic_fallbacks();
        printf("DISPATCH_ASSERT: %s label=%s custom_op_dispatches=%llu generic_fallback_dispatches=%llu\n",
               fb == 0 ? "PASS" : "FAIL", label.c_str(), c1_fitq2_custom_dispatches(), fb);
        if (fb != 0) rc = 1;
    }
    return rc;
}