#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "../ggml/src/ggml-common.h"
#include "../ggml/src/ggml-impl.h"
#include "../ggml/src/ggml-quants.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

// Regression test for OG-3.1: Unsloth's DS-1214 GGUF stores
// per_layer_token_embd.weight as MXFP8 (33 bytes per 32 values: [E8M0 scale,
// 32 E4M3 codes]) under GGUF type 43 (F8_E4M3). Reading it as plain F8_E4M3
// scrambled every Engram row and produced KLD 15.8 vs Maya. The fixture uses
// non-unit scales so a unit-scale assumption cannot pass.

static void test_dequant_mxfp8() {
    std::vector<block_mxfp8> x(2);
    x[0].e = 0x7F; // 2^(127-127) = 1.0
    x[1].e = 0x80; // 2^(128-127) = 2.0
    for (int j = 0; j < QK_MXFP8; ++j) {
        x[0].qs[j] = ggml_fp32_to_f8_e4m3(1.0f);
        x[1].qs[j] = ggml_fp32_to_f8_e4m3(-0.5f);
    }

    std::vector<float> y(2*QK_MXFP8);
    dequantize_row_mxfp8(x.data(), y.data(), y.size());

    for (int j = 0; j < QK_MXFP8; ++j) {
        if (std::fabs(y[j] - 1.0f) > 1e-6f || std::fabs(y[QK_MXFP8 + j] + 1.0f) > 1e-6f) {
            std::fprintf(stderr, "mxfp8 dequant mismatch at %d: %f %f\n", j, y[j], y[QK_MXFP8 + j]);
            std::exit(1);
        }
    }
}

static void test_get_rows_mxfp8() {
    ggml_init_params params = {
        /*.mem_size   =*/ 16*ggml_tensor_overhead() + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ false,
    };
    ggml_context * ctx = ggml_init(params);
    if (!ctx) {
        std::fprintf(stderr, "ggml_init failed\n");
        std::exit(1);
    }

    const int64_t n_embd = 64; // 2 MXFP8 blocks per row
    const int64_t n_rows = 3;
    ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_MXFP8, n_embd, n_rows);
    if (ggml_nbytes(t) != (size_t) (n_rows*(n_embd/QK_MXFP8)*sizeof(block_mxfp8))) {
        std::fprintf(stderr, "mxfp8 nbytes %zu != expected\n", ggml_nbytes(t));
        std::exit(1);
    }

    // row r: scale 2^r, codes r+1 -> (r+1) * 2^r
    block_mxfp8 * rows = (block_mxfp8 *) t->data;
    for (int r = 0; r < n_rows; ++r) {
        for (int b = 0; b < n_embd/QK_MXFP8; ++b) {
            rows[r*(n_embd/QK_MXFP8) + b].e = 0x7F + r;
            for (int j = 0; j < QK_MXFP8; ++j) {
                rows[r*(n_embd/QK_MXFP8) + b].qs[j] = ggml_fp32_to_f8_e4m3((float) (r + 1));
            }
        }
    }

    ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_rows);
    int32_t * ids_data = (int32_t *) ids->data;
    ids_data[0] = 2;
    ids_data[1] = 0;
    ids_data[2] = 1;

    ggml_tensor * out = ggml_get_rows(ctx, t, ids);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    if (ggml_graph_compute_with_ctx(ctx, gf, 1) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "ggml_graph_compute_with_ctx failed\n");
        std::exit(1);
    }

    const float * out_data = (const float *) out->data;
    for (int i = 0; i < n_rows; ++i) {
        const int r = ids_data[i];
        const float expected = (float) (r + 1)*(float) (1 << r);
        for (int j = 0; j < n_embd; ++j) {
            const float got = out_data[i*n_embd + j];
            if (std::fabs(got - expected) > 1e-5f) {
                std::fprintf(stderr, "mxfp8 get_rows row %d col %d: got %f expected %f\n", i, j, got, expected);
                std::exit(1);
            }
        }
    }

    ggml_free(ctx);
}

int main() {
    test_dequant_mxfp8();
    test_get_rows_mxfp8();
    std::printf("test-mxfp8: PASS\n");
    return 0;
}