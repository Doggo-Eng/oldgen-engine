// Ported from alesha-pro/Tundra v0.1.0 (downstream/pr_harvest/cache_floor.hpp)
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Alexey Fateev (alesha-pro/Tundra)
// Adapted for OldGen Engine (llama-context / llama-moe-cache auto-sizing) under MIT.

#pragma once

#include "ggml-backend.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace tundra_cache_floor {

// Mandatory post-cache VRAM floor per GPU: leaves room for prefill scratch ring (256 MiB),
// KV/SSM cache, and flash-attn / mul_mat compute graph reservation so `--moe-cache-mib`
// auto-sizing NEVER triggers a post-cache graph_reserve OOM.
inline size_t mandatory_tail_bytes(size_t total_vram_bytes) noexcept {
    constexpr size_t MiB = 1024ull * 1024ull;
    if (const char * env = std::getenv("GGML_MOE_CACHE_RESERVE_MIB")) {
        const long v = std::atol(env);
        if (v >= 512) {
            return (size_t) v * MiB;
        }
    }
    // Reserve max(4608 MiB, 30% of total VRAM) per card on >=12 GiB cards, or 50% on <12 GiB laptop GPUs
    if (total_vram_bytes < 12ull * 1024ull * MiB) {
        return std::max<size_t>(2560ull * MiB, total_vram_bytes / 2);
    }
    return std::max<size_t>(4608ull * MiB, (total_vram_bytes * 30) / 100);
}

inline bool shrink_allowed(
        uint64_t next_mib,
        uint64_t floor_mib,
        size_t   free_bytes,
        size_t   vram_reserve_mib,
        size_t   post_cache_extra_bytes) noexcept {
    constexpr size_t MiB = 1024ull * 1024ull;
    const size_t need = vram_reserve_mib * MiB + post_cache_extra_bytes;
    return free_bytes < need && next_mib >= floor_mib;
}

// Compute safe aggregate GPU LFU-SLRU MoE cache bytes across active CUDA GPU backends.
// Returns 0 if:
//   - GGML_C1_AUTO_MOE_CACHE=0
//   - GGML_C1_MIXED_TABLE is set (mixed-width sidecar serves routed experts directly)
//   - no CUDA GPU device has surplus VRAM above mandatory_tail_bytes()
inline size_t compute_auto_moe_cache_bytes(
        const std::vector<ggml_backend_t> & backends,
        bool has_host_routed_moe) noexcept {
    if (!has_host_routed_moe) {
        return 0;
    }
    if (const char * auto_e = std::getenv("LLAMA_MOE_CACHE_AUTO")) {
        if (std::atoi(auto_e) == 0) {
            return 0;
        }
    }
    if (const char * e = std::getenv("GGML_C1_AUTO_MOE_CACHE")) {
        if (std::strcmp(e, "0") == 0) {
            return 0;
        }
    }
    if (const char * mt = std::getenv("GGML_C1_MIXED_TABLE")) {
        if (mt[0] != '\0') {
            return 0;
        }
    }

    constexpr size_t MiB = 1024ull * 1024ull;
    size_t total_cache_bytes = 0;

    for (ggml_backend_t backend : backends) {
        if (!backend) continue;
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        if (!dev) continue;
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) continue;

        // Only auto-enable on CUDA backends where our ESE LFU-SLRU + 2-stream VMM prefill ring exist
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        const char * reg_name = reg ? ggml_backend_reg_name(reg) : "";
        if (!reg_name || std::strncmp(reg_name, "CUDA", 4) != 0) {
            continue;
        }

        size_t free_b = 0, total_b = 0;
        ggml_backend_dev_memory(dev, &free_b, &total_b);
        const size_t reserve_b = mandatory_tail_bytes(total_b);
        if (free_b > reserve_b + 512ull * MiB) {
            // Cap auto slab at 4096 MiB per 16 GB card (or 55% of surplus above reserve on larger cards)
            const size_t surplus_b = free_b - reserve_b;
            const size_t per_gpu_cap = total_b <= 17ull * 1024ull * MiB ? 3584ull * MiB : 8192ull * MiB;
            const size_t chosen_b = std::min<size_t>(per_gpu_cap, (surplus_b / ((size_t) 128 * MiB)) * ((size_t) 128 * MiB));
            total_cache_bytes += chosen_b;
        }
    }

    return total_cache_bytes;
}

} // namespace tundra_cache_floor
