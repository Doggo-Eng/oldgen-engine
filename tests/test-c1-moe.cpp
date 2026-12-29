#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
// Exported by ggml; Q8_K has no type-traits to_float entry.
void dequantize_row_q8_K(const void * x, float * y, int64_t k);
}

static float frand() {
    return 2.0f*(float) rand()/(float) RAND_MAX - 1.0f;
}

static void set_threads(ggml_backend_t backend, int nth) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    auto fn = (void (*)(ggml_backend_t, int)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
    GGML_ASSERT(fn);
    fn(backend, nth);
}

int main() {
    ggml_backend_t backend = ggml_backend_cpu_init();
    GGML_ASSERT(backend);
    const char * nth_env = getenv("C1_TEST_THREADS");
    const int nth = nth_env ? atoi(nth_env) : 4;
    set_threads(backend, nth > 0 ? nth : 4);
    int checks = 0, nonfinite = 0, dbl_checked = 0;
    double max_abs = 0.0, max_rel = 0.0;
    double dbl_max_abs = 0.0, dbl_max_rel = 0.0;
    for (ggml_type type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_MXFP4}) {
        for (int64_t K : {int64_t{256}, int64_t{512}, int64_t{1024}}) {
            for (int64_t M = 1; M <= 8; ++M) {
            srand(12340 + 100*type + 10*K + (int) M);
            constexpr int64_t N = 19;   // output rows per expert
            constexpr int64_t E = 7;
            constexpr int64_t S = 3;    // expert slots per token
            std::vector<float> weights(K*N*E), acts(K*M);
            std::generate(weights.begin(), weights.end(), frand);
            std::generate(acts.begin(), acts.end(), frand);
            std::vector<int32_t> ids(S*M);
            for (int64_t m = 0; m < M; ++m) {
                for (int64_t s = 0; s < S; ++s) {
                    ids[m*S + s] = (s == 2 && m == 0) ? -1 : (int32_t) ((3*m + 2*s) % E);
                }
            }
            ggml_init_params ip = {256*1024*1024, nullptr, true};
            const enum ggml_type vdt = ggml_get_type_traits_cpu(type)->vec_dot_type;
            ggml_context * ctx = ggml_init(ip);
            ggml_tensor * src0 = ggml_new_tensor_3d(ctx, type, K, N, E);
            ggml_tensor * src1 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, M);
            ggml_tensor * idt  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, S, M);
            ggml_cgraph * refg = ggml_new_graph(ctx);
            ggml_cgraph * c1g  = ggml_new_graph(ctx);
            ggml_tensor * ref = ggml_mul_mat_id(ctx, src0, src1, idt);
            ggml_tensor * out = ggml_mul_mat_id(ctx, src0, src1, idt);
            ggml_build_forward_expand(refg, ref);
            ggml_build_forward_expand(c1g, out);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
            GGML_ASSERT(buf);
            std::vector<uint8_t> q(ggml_nbytes(src0));
            GGML_ASSERT(ggml_quantize_chunk(type, weights.data(), q.data(), 0, N*E, K, nullptr));
            ggml_backend_tensor_set(src0, q.data(), 0, q.size());
            ggml_backend_tensor_set(src1, acts.data(), 0, ggml_nbytes(src1));
            ggml_backend_tensor_set(idt, ids.data(), 0, ggml_nbytes(idt));
            setenv("GGML_C1_MOE", "0", 1);
            GGML_ASSERT(ggml_backend_graph_compute(backend, refg) == GGML_STATUS_SUCCESS);
            setenv("GGML_C1_MOE", "1", 1);
            GGML_ASSERT(ggml_backend_graph_compute(backend, c1g) == GGML_STATUS_SUCCESS);
            std::vector<float> a(ggml_nelements(ref)), b(ggml_nelements(out));
            ggml_backend_tensor_get(ref, a.data(), 0, ggml_nbytes(ref));
            ggml_backend_tensor_get(out, b.data(), 0, ggml_nbytes(out));
            for (size_t i = 0; i < a.size(); ++i) {
                if (!std::isfinite(a[i]) || !std::isfinite(b[i])) ++nonfinite;
                const double err = std::fabs((double) a[i] - b[i]);
                const double rel = err/std::max(1.0, std::fabs((double) a[i]));
                max_abs = std::max(max_abs, err);
                max_rel = std::max(max_rel, rel);
            }
            // Independent double reference: dequantize the quantized weight row
            // and the quantized activation row, dot them in double, compare to
            // the C1 output. Never calls vec_dot.
            {
                const ggml_type_traits * wt = ggml_get_type_traits(type);
                const ggml_type_traits * at = ggml_get_type_traits(vdt);
                const size_t wrow_bytes = ggml_row_size(type, K);
                const size_t arow_bytes = ggml_row_size(vdt, K);
                std::vector<float> wdq(K), adq(K);
                std::vector<uint8_t> qa(arow_bytes);
                for (int64_t m = 0; m < M; ++m) {
                    ggml_get_type_traits_cpu(vdt)->from_float(acts.data() + m*K, qa.data(), K);
                    if (vdt == GGML_TYPE_Q8_K) {
                        dequantize_row_q8_K(qa.data(), adq.data(), K);
                    } else {
                        at->to_float(qa.data(), adq.data(), K);
                    }
                    for (int64_t s = 0; s < S; ++s) {
                        const int32_t e = ids[m*S + s];
                        if (e < 0) continue;
                        for (int64_t r = 0; r < N; ++r) {
                            wt->to_float(q.data() + (int64_t)(e*N + r)*wrow_bytes, wdq.data(), K);
                            double refd = 0.0;
                            for (int64_t k = 0; k < K; ++k) refd += (double) wdq[k]*(double) adq[k];
                            if (!std::isfinite(refd)) ++nonfinite;
                            const double got = (double) b[(size_t)((m*S + s)*N + r)];
                            const double err = std::fabs(got - refd);
                            const double rel = err/std::max(1.0, std::fabs(refd));
                            dbl_max_abs = std::max(dbl_max_abs, err);
                            dbl_max_rel = std::max(dbl_max_rel, rel);
                            ++dbl_checked;
                        }
                    }
                }
            }
            ++checks;
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            if (max_rel > 1e-4 || nonfinite) {
                fprintf(stderr, "C1_MOE_CASE: FAIL type=%s K=%lld M=%lld max_abs=%.9g max_rel=%.9g nonfinite=%d\n",
                        ggml_type_name(type), (long long) K, (long long) M, max_abs, max_rel, nonfinite);
                return 1;
            }
        }
      }
    }
    // Optional big-shape case: multi-tile output rows (N=1024 -> 16 tiles of
    // 64) so the work-sharing loop is compared against the stock path.
    if (getenv("C1_TEST_BIG")) {
        constexpr int64_t K = 2048, N = 1024, E = 16, S = 8, M = 8;
        for (int64_t BS1 : {int64_t{1}, S}) {
        srand(777);
        std::vector<float> weights(K*N*E), acts(K*BS1*M);
        std::generate(weights.begin(), weights.end(), frand);
        std::generate(acts.begin(), acts.end(), frand);
        std::vector<int32_t> ids(S*M);
        for (int64_t m = 0; m < M; ++m)
            for (int64_t s = 0; s < S; ++s)
                ids[m*S + s] = (int32_t) ((m*3 + s) % E);
        ggml_init_params ip = {1024*1024*1024, nullptr, true};
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * src0 = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, K, N, E);
        ggml_tensor * src1 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, BS1, M);
        ggml_tensor * idt  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, S, M);
        ggml_cgraph * refg = ggml_new_graph(ctx);
        ggml_cgraph * c1g  = ggml_new_graph(ctx);
        ggml_tensor * ref = ggml_mul_mat_id(ctx, src0, src1, idt);
        ggml_tensor * out = ggml_mul_mat_id(ctx, src0, src1, idt);
        ggml_build_forward_expand(refg, ref);
        ggml_build_forward_expand(c1g, out);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        GGML_ASSERT(buf);
        std::vector<uint8_t> q(ggml_nbytes(src0));
        GGML_ASSERT(ggml_quantize_chunk(GGML_TYPE_Q4_K, weights.data(), q.data(), 0, N*E, K, nullptr));
        ggml_backend_tensor_set(src0, q.data(), 0, q.size());
        ggml_backend_tensor_set(src1, acts.data(), 0, ggml_nbytes(src1));
        ggml_backend_tensor_set(idt, ids.data(), 0, ggml_nbytes(idt));
        setenv("GGML_C1_MOE", "0", 1);
        GGML_ASSERT(ggml_backend_graph_compute(backend, refg) == GGML_STATUS_SUCCESS);
        setenv("GGML_C1_MOE", "1", 1);
        GGML_ASSERT(ggml_backend_graph_compute(backend, c1g) == GGML_STATUS_SUCCESS);
        std::vector<float> a(ggml_nelements(ref)), b(ggml_nelements(out));
        ggml_backend_tensor_get(ref, a.data(), 0, ggml_nbytes(ref));
        ggml_backend_tensor_get(out, b.data(), 0, ggml_nbytes(out));
        int bad = 0;
        double bmax = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double err = std::fabs((double) a[i] - b[i]);
            const double rel = err/std::max(1.0, std::fabs((double) a[i]));
            if (rel > 1e-4) { ++bad; bmax = std::max(bmax, rel); }
        }
        printf("C1_MOE_BIG: K=%lld N=%lld E=%lld S=%lld M=%lld B1=%lld elems=%zu bad=%d max_rel=%.9g\n",
               (long long) K, (long long) N, (long long) E, (long long) S, (long long) M,
               (long long) BS1, a.size(), bad, bmax);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        if (bad) return 1;
        }
    }
    unsetenv("GGML_C1_MOE");
    ggml_backend_free(backend);
    if (checks != 96 || max_rel > 1e-4 || dbl_max_rel > 1e-5 || dbl_checked == 0 || nonfinite != 0) return 1;
    printf("C1_MOE_TEST: PASS cases=%d max_abs=%.9g max_rel=%.9g dbl_rows=%d dbl_max_abs=%.9g dbl_max_rel=%.9g nonfinite=%d M=1..8 types=Q4_K,Q5_K,Q6_K,MXFP4\n",
           checks, max_abs, max_rel, dbl_checked, dbl_max_abs, dbl_max_rel, nonfinite);
    return 0;
}
