//
// MIT license
// Copyright (C) 2026 OldGen Engine contributors
// SPDX-License-Identifier: MIT
//
// Fix 3 (OG-I0-prestage, Xe2 Battlemage B65): port of the OG-3.1 33 B / 32 val
// block-scaled MXFP8 host CPU loader for `per_layer_token_embd.weight`.
//
// ggml's enum ggml_type has no MXFP8 entry (verified on this trunk), and
// ggml-sycl has no MXFP8 dequant kernel.  So DS-1214's block-scaled MXFP8
// tensor must be materialised on the host and handed to the CPU backend.  This
// loader is the host half of that fallback: it turns the on-disk GGUF bytes
// into a plain F32 host buffer.
//
// Layout (OG-3.1): one 33-byte block per 32 values =
//   32 x FP8 E4M3 (1 byte each) + 1 x UE8M0 shared block scale byte.
//   UE8M0 byte e encodes scale = 2^(e - 127), e == 255 => NaN poison.
//
#ifndef OG31_MXFP8_HOST_LOADER_HPP
#define OG31_MXFP8_HOST_LOADER_HPP

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace og31 {

static constexpr int64_t MXFP8_BLOCK_VALS  = 32;
static constexpr int64_t MXFP8_BLOCK_BYTES = 33;  // 32 E4M3 + 1 UE8M0

// FP8 E4M3 (OCP FN, NaN = 0x7F / 0xFF) -> float.
inline float e4m3_to_f32(uint8_t bits) {
    const int sign = (bits >> 7) & 1;
    const int exp  = (bits >> 3) & 0xF;
    const int man  = bits & 0x7;
    float v;
    if (exp == 0xF && man == 0x7) {
        return std::nanf("");
    }
    if (exp == 0) {
        v = std::ldexp(static_cast<float>(man) / 8.0f, -6);  // subnormal
    } else {
        v = std::ldexp(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
    }
    return sign ? -v : v;
}

// UE8M0 (unsigned 8-bit exponent, bias 127) -> float scale.
inline float ue8m0_to_scale(uint8_t e) {
    if (e == 255) {
        return std::nanf("");  // poison: NaN scale
    }
    return std::ldexp(1.0f, static_cast<int>(e) - 127);
}

// Number of bytes a [n_rows, n_embd] tensor occupies in the OG-3.1 MXFP8
// layout. Returns 0 when the shape cannot be represented (n_embd % 32 != 0).
inline int64_t mxfp8_nbytes(int64_t n_rows, int64_t n_embd) {
    if (n_rows <= 0 || n_embd <= 0 || n_embd % MXFP8_BLOCK_VALS != 0) {
        return 0;
    }
    return n_rows * (n_embd / MXFP8_BLOCK_VALS) * MXFP8_BLOCK_BYTES;
}

// Materialise a block-scaled MXFP8 `per_layer_token_embd.weight` into a clean
// F32 host buffer. `data` points at n_rows*(n_embd/32)*33 GGUF bytes.
// Returns false (with a warning, never an abort) on a malformed shape or size;
// the caller then keeps the tensor on the CPU backend / skips it deliberately.
inline bool load_per_layer_token_embd(const uint8_t * data, int64_t size_bytes,
                                      int64_t n_rows, int64_t n_embd,
                                      std::vector<float> & out) {
    const int64_t need = mxfp8_nbytes(n_rows, n_embd);
    if (data == nullptr || need == 0 || size_bytes < need) {
        std::fprintf(stderr,
                     "[OG31 MXFP8 loader] WARN: bad per_layer_token_embd shape rows=%lld embd=%lld "
                     "size=%lld need=%lld; host/CPU fallback (no abort)\n",
                     (long long) n_rows, (long long) n_embd, (long long) size_bytes, (long long) need);
        return false;
    }
    out.assign(static_cast<size_t>(n_rows * n_embd), 0.0f);
    const int64_t blocks_per_row = n_embd / MXFP8_BLOCK_VALS;
    for (int64_t r = 0; r < n_rows; ++r) {
        for (int64_t b = 0; b < blocks_per_row; ++b) {
            const uint8_t * blk = data + (r * blocks_per_row + b) * MXFP8_BLOCK_BYTES;
            const float scale = ue8m0_to_scale(blk[MXFP8_BLOCK_VALS]);
            for (int64_t j = 0; j < MXFP8_BLOCK_VALS; ++j) {
                out[static_cast<size_t>(r * n_embd + b * MXFP8_BLOCK_VALS + j)] =
                    e4m3_to_f32(blk[j]) * scale;
            }
        }
    }
    return true;
}

}  // namespace og31

#endif  // OG31_MXFP8_HOST_LOADER_HPP
