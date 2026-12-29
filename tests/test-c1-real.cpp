// Compare C1 row dot vs stock vec_dot on real OLMoE GGUF expert weights.
#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "../ggml/src/ggml-cpu/c1-moe.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>

int main(int argc, char ** argv) {
    const char * path = argv[1];
    gguf_init_params gp = { /*no_alloc=*/false, /*ctx=*/nullptr };
    ggml_context * gctx = nullptr;
    gp.ctx = &gctx;
    gguf_context * gf = gguf_init_from_file(path, gp);
    if (!gf) { fprintf(stderr, "load fail\n"); return 1; }
    const int n = gguf_get_n_tensors(gf);
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    int checked = 0;
    for (int i = 0; i < n && checked < 6; ++i) {
        const char * name = gguf_get_tensor_name(gf, i);
        if (!strstr(name, "ffn_gate_exps") && !strstr(name, "ffn_down_exps")) continue;
        ggml_tensor * t = ggml_get_tensor(gctx, name);
        if (!t) continue;
        if (t->type != GGML_TYPE_Q4_K && t->type != GGML_TYPE_Q6_K) continue;
        const int64_t ne00 = t->ne[0], ne01 = t->ne[1], ne02 = t->ne[2];
        fprintf(stderr, "TENSOR %s type=%s ne=[%lld,%lld,%lld]\n", name, ggml_type_name(t->type),
                (long long) ne00, (long long) ne01, (long long) ne02);
        // activation: quantize to Q8_K
        std::vector<float> act(ne00);
        for (auto & v : act) v = nd(rng);
        std::vector<uint8_t> q8(ggml_row_size(GGML_TYPE_Q8_K, ne00));
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(act.data(), q8.data(), ne00);
        double max_rel = 0, max_abs = 0;
        int bad = 0;
        for (int64_t r = 0; r < ne01; r += (ne01 > 64 ? ne01 / 64 : 1)) {
            const uint8_t * row = (const uint8_t *) t->data + r * t->nb[1];
            float c1 = ggml_c1_moe_row_dot(t->type, ne00, row, q8.data());
            float ref = 0.0f;
            ggml_get_type_traits_cpu(t->type)->vec_dot((int) ne00, &ref, 0, row, 0, q8.data(), 0, 1);
            double ad = std::fabs((double) c1 - ref);
            double rel = ad / std::max(1.0, std::fabs((double) ref));
            if (ad > max_abs) max_abs = ad;
            if (rel > max_rel) max_rel = rel;
            if (ad > 1e-3) ++bad;
        }
        fprintf(stderr, "ROWDOT %s max_abs=%.9g max_rel=%.9g bad=%d\n", name, max_abs, max_rel, bad);
        ++checked;
    }
    gguf_free(gf);
    ggml_free(gctx);
    return 0;
}
