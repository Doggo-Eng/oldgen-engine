// OG-FITQ-1: CPU/CUDA FITQ kernel cross-check + benchmark.
//
//   c1-fitq-test [--device 0] [--code t2|t2p5|t3|t3p5|t4|t5|t6|all]
//                [--N 4096] [--K 7168] [--iters 20] [--stream] [--bench]
//                [--dot-bench] [--dispatch-line]
//
// Correctness: scalar reference unpack+dot vs AVX2 (bit-exact) and vs CUDA
// (max abs diff). Benchmark: expert bytes, us, GB/s, ns/weight, projected
// ms/tok at 8 routed experts, for the packed codes named by the card.
#include "fitq-cpu.h"
#include "c1-fitq-gpu.h"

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

static const float UNITS[7] = {
    0.01878814958035946f, 0.020539404824376106f, 0.02089974470436573f,
    0.14546477794647217f, 0.12019883841276169f, 0.033017490059137344f, 0.036778420209884644f};

struct Expert {
    int ci, N, K;
    std::vector<uint32_t> streams;
    std::vector<uint16_t> srow;
    float unit;
    size_t bytes() const { return streams.size() * 4 + srow.size() * 2; }
};

static Expert make_expert(int ci, int N, int K) {
    Expert e;
    e.ci = ci; e.N = N; e.K = K; e.unit = UNITS[ci];
    const fitq_code_type * c = &FITQ_CODE_TYPES[ci];
    size_t words = (size_t) (N / 16) * (K / 16) * c->W;
    e.streams.resize(words);
    for (size_t i = 0; i < words; ++i) e.streams[i] = xr();
    e.srow.resize(N);
    for (int r = 0; r < N; ++r) {
        float s = 0.01f + 0.001f * (float) (xr() % 17);
        e.srow[r] = fitq_f32_to_f16(s);
    }
    return e;
}

struct Act {
    std::vector<int8_t> a;
    std::vector<uint8_t> signs;
    int32_t sum_a;
    float amax;
};

static Act make_activation(int K, int rot_in) {
    Act act;
    std::vector<float> x(K), xt(K);
    for (int i = 0; i < K; ++i) x[i] = 2.0f * (float) (xr() >> 8) / 16777216.0f - 1.0f;
    act.signs.assign((K + 7) / 8, 0);
    for (int i = 0; i < K; ++i) if (xr() & 1) act.signs[i >> 3] |= (uint8_t) (1u << (i & 7));
    fitq_cpu_rot_in(x.data(), K, rot_in, act.signs.data(), xt.data());
    act.a.resize(K);
    fitq_cpu_a8_quant(xt.data(), K, act.a.data(), &act.amax);
    act.sum_a = fitq_sum_a8(act.a.data(), K);
    return act;
}

static void ref_gemv(const Expert & e, const Act & act, std::vector<float> & out) {
    const fitq_code_type * c = &FITQ_CODE_TYPES[e.ci];
    std::vector<uint8_t> q((size_t) e.N * e.K);
    fitq_packed_to_q(c, e.streams.data(), e.N, e.K, q.data());
    out.resize(e.N);
    for (int r = 0; r < e.N; ++r) {
        int32_t acc = fitq_dot_q_a8(q.data() + (size_t) r * e.K, act.a.data(), e.K);
        out[r] = fitq_row_finish(acc, act.sum_a, c->centre256, act.amax, e.unit,
                                 fitq_f16_to_f32(e.srow[r]));
    }
}

static int check_code(int ci, int N, int K, int rot_in, int do_bench, int iters, int do_stream, int device) {
    const fitq_code_type * c = &FITQ_CODE_TYPES[ci];
    Expert e = make_expert(ci, N, K);
    Act act = make_activation(K, rot_in);

    std::vector<float> ref;
    ref_gemv(e, act, ref);

    std::vector<float> cpu(N);
    fitq_cpu_gemv_packed(c, e.streams.data(), N, K, e.unit, e.srow.data(), act.a.data(),
                         act.sum_a, act.amax, cpu.data());
    int cpu_bad = 0;
    for (int r = 0; r < N; ++r) if (memcmp(&cpu[r], &ref[r], 4) != 0) ++cpu_bad;

    // GPU
    uint32_t * d_streams = NULL;
    uint16_t * d_srow = NULL;
    int8_t * d_a = NULL;
    float * d_out = NULL;
    cudaMalloc(&d_streams, e.streams.size() * 4);
    cudaMalloc(&d_srow, e.srow.size() * 2);
    cudaMalloc(&d_a, K);
    cudaMalloc(&d_out, N * 4);
    cudaMemcpy(d_streams, e.streams.data(), e.streams.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_srow, e.srow.data(), e.srow.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_a, act.a.data(), K, cudaMemcpyHostToDevice);
    c1_fitq_tensor_view tv;
    tv.code_index = ci; tv.N = N; tv.K = K; tv.streams = d_streams; tv.s_row = d_srow; tv.unit = e.unit;
    cudaStream_t st;
    cudaStreamCreate(&st);
    int l2 = c1_fitq_l2_persist(st, d_streams, e.streams.size() * 4, device);
    int rc = c1_fitq_gemv(&tv, d_a, act.sum_a, act.amax, d_out, st);
    cudaStreamSynchronize(st);
    std::vector<float> gpu(N, 0.0f);
    cudaMemcpy(gpu.data(), d_out, N * 4, cudaMemcpyDeviceToHost);
    int gpu_bad = 0;
    double max_diff = 0.0;
    for (int r = 0; r < N; ++r) {
        double d = fabs((double) gpu[r] - (double) ref[r]);
        if (d > max_diff) max_diff = d;
        if (d > 1e-5 * (1.0 + fabs((double) ref[r]))) ++gpu_bad;
    }
    printf("FITQ_CHECK code=%-4s N=%d K=%d rot_in=%d path=%s l2_persist=%d cpu_bitexact=%s gpu_bad=%d max_diff=%.3g %s\n",
           c->name, N, K, rot_in, c1_fitq_path_name(), l2, cpu_bad ? "NO" : "YES", gpu_bad,
           max_diff, (rc == 0 && cpu_bad == 0 && gpu_bad == 0) ? "PASS" : "FAIL");

    if (do_bench) {
        // CPU fused unpack+dot
        for (int i = 0; i < 3; ++i)
            fitq_cpu_gemv_packed(c, e.streams.data(), N, K, e.unit, e.srow.data(), act.a.data(),
                                 act.sum_a, act.amax, cpu.data());
        double t0 = now_us();
        for (int i = 0; i < iters; ++i)
            fitq_cpu_gemv_packed(c, e.streams.data(), N, K, e.unit, e.srow.data(), act.a.data(),
                                 act.sum_a, act.amax, cpu.data());
        double us = (now_us() - t0) / iters;
        double bytes = (double) e.streams.size() * 4;
        double ns_w = us * 1e3 / ((double) N * K);
        printf("FITQ_BENCH code=%-4s backend=cpu_avx2 N=%d K=%d bytes=%.0f us=%.2f GBps=%.3f ns_per_w=%.4f ms_per_tok_8e=%.3f\n",
               c->name, N, K, bytes, us, bytes / us / 1e3, ns_w, us * 8 / 1e3);

        // GPU device-resident
        for (int i = 0; i < 3; ++i) c1_fitq_gemv(&tv, d_a, act.sum_a, act.amax, d_out, st);
        cudaStreamSynchronize(st);
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaEventRecord(e0, st);
        for (int i = 0; i < iters; ++i) c1_fitq_gemv(&tv, d_a, act.sum_a, act.amax, d_out, st);
        cudaEventRecord(e1, st);
        cudaEventSynchronize(e1);
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        double gus = ms * 1000.0 / iters;
        printf("FITQ_BENCH code=%-4s backend=cuda_%s N=%d K=%d bytes=%.0f us=%.2f GBps=%.3f ns_per_w=%.4f ms_per_tok_8e=%.3f\n",
               c->name, c1_fitq_path_name(), N, K, bytes, gus, bytes / gus / 1e3,
               gus * 1e3 / ((double) N * K), gus * 8 / 1e3);

        if (do_stream) {
            // PCIe streaming: H2D the raw expert blocks every iteration, then GEMV.
            uint32_t * h_pinned = NULL;
            cudaHostAlloc(&h_pinned, e.streams.size() * 4, cudaHostAllocDefault);
            memcpy(h_pinned, e.streams.data(), e.streams.size() * 4);
            for (int i = 0; i < 3; ++i) {
                cudaMemcpyAsync(d_streams, h_pinned, e.streams.size() * 4, cudaMemcpyHostToDevice, st);
                c1_fitq_gemv(&tv, d_a, act.sum_a, act.amax, d_out, st);
            }
            cudaStreamSynchronize(st);
            cudaEventRecord(e0, st);
            for (int i = 0; i < iters; ++i) {
                cudaMemcpyAsync(d_streams, h_pinned, e.streams.size() * 4, cudaMemcpyHostToDevice, st);
                c1_fitq_gemv(&tv, d_a, act.sum_a, act.amax, d_out, st);
            }
            cudaEventRecord(e1, st);
            cudaEventSynchronize(e1);
            cudaEventElapsedTime(&ms, e0, e1);
            double sus = ms * 1000.0 / iters;
            printf("FITQ_BENCH code=%-4s backend=cuda_%s_stream N=%d K=%d bytes=%.0f us=%.2f GBps=%.3f ns_per_w=%.4f ms_per_tok_8e=%.3f\n",
                   c->name, c1_fitq_path_name(), N, K, bytes, sus, bytes / sus / 1e3,
                   sus * 1e3 / ((double) N * K), sus * 8 / 1e3);
            cudaFreeHost(h_pinned);
        }
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    }
    c1_fitq_l2_reset(st, device);
    cudaStreamDestroy(st);
    cudaFree(d_streams); cudaFree(d_srow); cudaFree(d_a); cudaFree(d_out);
    return (rc == 0 && cpu_bad == 0 && gpu_bad == 0) ? 0 : 1;
}

// One 7168-wide row dot, same shape as OG-4.2's c1-cpu-dot-bench.
static void dot_bench(int ci, int K) {
    Expert e = make_expert(ci, 16, K);
    Act act = make_activation(K, 128);
    std::vector<float> out(16);
    const fitq_code_type * c = &FITQ_CODE_TYPES[ci];
    const int iters = 2000;
    fitq_cpu_gemv_packed(c, e.streams.data(), 16, K, e.unit, e.srow.data(), act.a.data(),
                         act.sum_a, act.amax, out.data());
    double t0 = now_us();
    for (int i = 0; i < iters; ++i)
        fitq_cpu_gemv_packed(c, e.streams.data(), 16, K, e.unit, e.srow.data(), act.a.data(),
                             act.sum_a, act.amax, out.data());
    double us16 = (now_us() - t0) / iters;
    double row_bytes = (double) (K / 16) * c->W * 4;
    double us = us16 / 16.0;
    printf("FITQ_CPU_DOT code=%-4s row_bytes=%.0f us=%.3f GBps=%.3f out=%g\n",
           c->name, row_bytes, us, row_bytes / us / 1e3, out[0]);
}

int main(int argc, char ** argv) {
    int device = 0, N = 4096, K = 7168, iters = 20, rot_in = 128;
    int do_bench = 0, do_stream = 0, dispatch_line = 0, do_dot = 0;
    std::string code = "all";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--device" && i + 1 < argc) device = atoi(argv[++i]);
        else if (a == "--N" && i + 1 < argc) N = atoi(argv[++i]);
        else if (a == "--K" && i + 1 < argc) K = atoi(argv[++i]);
        else if (a == "--iters" && i + 1 < argc) iters = atoi(argv[++i]);
        else if (a == "--rot-in" && i + 1 < argc) rot_in = atoi(argv[++i]);
        else if (a == "--code" && i + 1 < argc) code = argv[++i];
        else if (a == "--bench") do_bench = 1;
        else if (a == "--stream") do_stream = 1;
        else if (a == "--dot-bench") do_dot = 1;
        else if (a == "--dispatch-line") dispatch_line = 1;
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    cudaSetDevice(device);
    int l2mb = 0, winmb = 0, mma = 0;
    c1_fitq_device_caps(device, &l2mb, &winmb, &mma);
    cudaDeviceProp p;
    cudaGetDeviceProperties(&p, device);
    printf("FITQ_DEVICE name=%s sm=%d%d l2_mb=%d access_window_mb=%d mma=%d avx2=%d\n",
           p.name, p.major, p.minor, l2mb, winmb, mma, fitq_cpu_has_avx2());

    int bad = 0;
    if (code == "all") {
        for (int ci = 0; ci < 7; ++ci) bad += check_code(ci, N, K, rot_in, do_bench, iters, do_stream, device);
    } else {
        int ci = -1;
        for (int i = 0; i < 7; ++i) if (code == FITQ_CODE_TYPES[i].name) ci = i;
        if (ci < 0) { fprintf(stderr, "bad code %s\n", code.c_str()); return 2; }
        bad += check_code(ci, N, K, rot_in, do_bench, iters, do_stream, device);
    }
    if (do_dot) {
        for (int ci = 0; ci < 5; ++ci) dot_bench(ci, K);
    }
    if (dispatch_line || getenv("GGML_DISPATCH_ASSERT")) {
        printf("DISPATCH_ASSERT custom_op_dispatches=%llu generic_fallback_dispatches=%llu\n",
               c1_fitq_custom_dispatches(), c1_fitq_generic_fallbacks());
    }
    printf("FITQ_TEST: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}