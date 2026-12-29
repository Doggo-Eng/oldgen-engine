// MIT license. OG-I0-prestage: proof for the OG-3.1 MXFP8 host loader.
#include "mxfp8_host_loader.hpp"

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <vector>

static int failures = 0;
static void check(bool ok, const char * what) {
    std::printf("%s %s\n", ok ? "OK  " : "FAIL", what);
    if (!ok) { ++failures; }
}

int main() {
    // E4M3 reference values (OCP E4M3 FN, bias 7).
    check(std::fabs(og31::e4m3_to_f32(0x38) - 1.0f) < 1e-6f, "E4M3 0x38 == 1.0");
    check(std::fabs(og31::e4m3_to_f32(0xB8) + 1.0f) < 1e-6f, "E4M3 0xB8 == -1.0");
    check(std::fabs(og31::e4m3_to_f32(0x00)) < 1e-9f,         "E4M3 0x00 == 0.0");
    check(std::isnan(og31::e4m3_to_f32(0x7F)),                  "E4M3 0x7F == NaN");
    check(std::fabs(og31::e4m3_to_f32(0x08) - 0.015625f) < 1e-9f, "E4M3 subnormal 0x08 == 2^-6");

    // UE8M0 exponent-only scale, bias 127.
    check(std::fabs(og31::ue8m0_to_scale(127) - 1.0f) < 1e-9f,  "UE8M0 127 == 2^0");
    check(std::fabs(og31::ue8m0_to_scale(130) - 8.0f) < 1e-9f,   "UE8M0 130 == 2^3");
    check(std::fabs(og31::ue8m0_to_scale(120) - 1.0f/128.0f) < 1e-9f, "UE8M0 120 == 2^-7");

    // 33 B / 32 val block-scaled payload: 2 rows x 64 embd = 4 blocks = 132 bytes.
    const int64_t n_rows = 2, n_embd = 64;
    const int64_t need = og31::mxfp8_nbytes(n_rows, n_embd);
    check(need == 132, "mxfp8_nbytes(2,64) == 132 (4 x 33 B blocks)");
    check(og31::mxfp8_nbytes(2, 33) == 0, "n_embd not multiple of 32 -> 0");

    std::vector<uint8_t> buf(static_cast<size_t>(need), 0);
    for (int64_t b = 0; b < 4; ++b) {
        uint8_t * blk = buf.data() + b * og31::MXFP8_BLOCK_BYTES;
        for (int j = 0; j < 32; ++j) { blk[j] = 0x38; }  // 1.0 each
        blk[32] = static_cast<uint8_t>(127 + (b % 3));     // 2^0, 2^1, 2^2, 2^0
    }
    std::vector<float> out;
    check(og31::load_per_layer_token_embd(buf.data(), need, n_rows, n_embd, out),
          "load_per_layer_token_embd accepts 132-byte payload");
    check(out.size() == static_cast<size_t>(n_rows * n_embd), "output is 128 F32 values");
    const float expect[4] = { 1.0f, 2.0f, 4.0f, 1.0f };
    bool vals_ok = true;
    for (int64_t b = 0; b < 4; ++b) {
        for (int j = 0; j < 32; ++j) {
            const size_t idx = static_cast<size_t>((b / 2) * n_embd + (b % 2) * 32 + j);
            if (std::fabs(out[idx] - expect[b]) > 1e-6f) { vals_ok = false; }
        }
    }
    check(vals_ok, "block scales applied per 32-value block, exact values");

    // Non-fatal malformed input: warns and returns false, never aborts.
    check(!og31::load_per_layer_token_embd(buf.data(), need - 1, n_rows, n_embd, out),
          "short payload -> false (non-fatal host fallback)");
    check(!og31::load_per_layer_token_embd(nullptr, need, n_rows, n_embd, out),
          "null data -> false (non-fatal host fallback)");

    std::printf("%s OG31_MXFP8_HOST_LOADER PASS failures=%d\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
