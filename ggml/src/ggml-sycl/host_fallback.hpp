//
// MIT license
// Copyright (C) 2026 OldGen Engine contributors
// SPDX-License-Identifier: MIT
//
// Fix 3 (OG-I0-prestage, Xe2 Battlemage B65): graceful non-fatal host fallback
// for quant types that ggml-sycl has no device dequant/quantize kernel for.
//
// The old behaviour was a hard GGML_ABORT("fatal error: unsupport data type")
// in convert.cpp / cpy.cpp whenever such a tensor reached the SYCL backend.
// On a B65 box that meant DS-1214 could not even be loaded.  The predicate
// below is the single source of truth for
// ggml_backend_sycl_device_supports_op(): when it fires, the op is advertised
// as unsupported to the ggml scheduler, which allocates a host (CPU) buffer
// and computes it there.  No abort, no partial device buffer.
//
#ifndef GGML_SYCL_HOST_FALLBACK_HPP
#define GGML_SYCL_HOST_FALLBACK_HPP

#include <array>
#include <atomic>

#include "ggml.h"
#include "ggml-impl.h"

// Types that are NOT in convert.cpp ggml_get_dequant_sycl<>'s switch and NOT in
// cpy.cpp's quantized-target switch.  Keep this in sync when a new device
// kernel lands.  The gate only probes the exact tensor position that would hit
// the abort, so Q8_1/Q8_K as legitimate quantized activations (src1) are fine.
static inline bool ggml_sycl_no_device_dequant(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_Q8_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
            return true;
        default:
            // Sparse high-valued ids (PTQ1_0 = 143) and any future
            // block-scaled MXFP8 / new IQ* type are absent from the dispatch
            // switch too.  F8_E4M3 (43) is the last handled id.
            return (int) type > GGML_TYPE_F8_E4M3 && type != GGML_TYPE_COUNT;
    }
}

// Only the ops that reach a device dequant/convert/quantize dispatch.  Views,
// reshapes and other structural ops must not be diverted by the type gate.
static inline bool ggml_sycl_op_needs_device_kernel(enum ggml_op op) {
    return op == GGML_OP_MUL_MAT || op == GGML_OP_MUL_MAT_ID || op == GGML_OP_CPY;
}

// The exact tensor position that would hit the abort:
//  - MUL_MAT / MUL_MAT_ID: src[0] (the weight to dequantize)
//  - CPY:                  src[1] (the quantized copy target)
static inline const ggml_tensor * ggml_sycl_fallback_probe_tensor(const ggml_tensor * op) {
    if (op->op == GGML_OP_CPY) {
        return op->src[1];
    }
    return op->src[0];
}

// Warn once per type, not once per op (a load can hit thousands of tensors).
static inline void ggml_sycl_warn_host_fallback(const char * where, enum ggml_type type) {
    static std::array<std::atomic<bool>, GGML_TYPE_COUNT> warned{};
    const int t = (int) type;
    if (t < 0 || t >= GGML_TYPE_COUNT) {
        return;
    }
    if (!warned[t].exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_WARN("%s: ggml-sycl has no device dequant kernel for %s; falling back to a host/CPU buffer (no abort)\n",
                      where, ggml_type_name(type));
    }
}

#endif  // GGML_SYCL_HOST_FALLBACK_HPP
