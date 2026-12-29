// SPDX-License-Identifier: MIT
// Ported from xero00000/expert-streaming-engine 0fea00689 (v2.8.1), MIT,
// ggml/src/ggml-cuda/expert-cache-gpu.cu: the hybrid_cpu_worker thread default
// (~line 7162-7172) and the time-budgeted Zipf CPU+GPU prefill split
// (~line 10263-10300). See THIRD_PARTY_PORTS.md.
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) && !defined(_WIN32)
#define ESE_WEAK_SYM __attribute__((weak))
#else
#define ESE_WEAK_SYM
#endif

// Worker thread count, all 8 CCDs on a 64-core box: min(63, n_phys-1) for n_phys >= 8.
// (Upstream ESE v2.8.1: min(15, n_phys-1), env-clamped to 32.)
int ese_hybrid_cpu_threads(void) ESE_WEAK_SYM;

// Runtime-measured NUMA-interleaved host gather bandwidth, GB/s, cached after the
// first call. Replaces ESE's hardcoded cpu_bw = 22/30 GB/s PCIe-generation constant.
double ese_measure_host_gather_gbps(void) ESE_WEAK_SYM;

// Time-budgeted split: given the ubatch per-expert route counts, the per-expert byte
// size and the GPU streaming bandwidth, how much of the routed expert bytes the CPU
// lane takes (0..1). Walks the experts in ascending count order (Zipf light tail first)
// while the accumulated CPU time fits in cpu_budget_frac of the GPU time saved.
double ese_prefill_cpu_share(const uint32_t * counts, int n_expert, uint64_t expert_total_bytes,
                             double gpu_stream_gbps, int64_t n_embd, int64_t n_ff) ESE_WEAK_SYM;

#ifdef __cplusplus
}
#endif
