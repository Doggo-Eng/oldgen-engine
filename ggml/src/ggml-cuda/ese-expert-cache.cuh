// SPDX-License-Identifier: MIT
// Ported from xero00000/expert-streaming-engine 0fea00689 (v2.8.1), MIT,
// ggml/src/ggml-cuda/expert-cache-gpu.cu. See THIRD_PARTY_PORTS.md.
#pragma once

#include <stdint.h>
#include <stddef.h>
#include <cuda_runtime.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef unsigned long long ese_cond_handle_t;

#define ESE_MAX_COMPONENTS 3
#define ESE_MAX_EXPERTS    1024
#define ESE_MAX_TOPK       256
#define ESE_MAX_PEERS      4

// Slot arrays the ESE resolve kernel reads/writes. Owned here (the hybrid fork keeps its
// own LRU for the engine's own cache; this state is for the ported ESE lane).
typedef struct ese_expert_state {
    int32_t  * d_expert_to_slot;   // [n_expert]
    int32_t  * d_slot_to_expert;   // [max(n_expert,n_slots)]
    uint32_t * d_slot_last_used;   // [max(n_expert,n_slots)]
    uint32_t * d_slot_hits;        // [max(n_expert,n_slots)]
    uint8_t  * d_expert_freq;      // [n_expert]
    uint8_t  * d_slot_prefetched;  // [max(n_expert,n_slots)]
    int32_t  * d_pred_ids;         // [ESE_MAX_TOPK]
    int32_t  * d_miss_expert;      // [ESE_MAX_TOPK]
    int32_t  * d_miss_slot;        // [ESE_MAX_TOPK]
    int32_t  * d_miss_evicted;     // [ESE_MAX_TOPK]
    int32_t  * d_n_misses;         // [1]
    uint32_t * d_step_counter;     // [1]
    unsigned long long * d_stats;  // [16]
    int32_t    n_expert;
    int32_t    n_slots;
    int32_t    policy;             // 0 = LRU, 1 = LFU-SLRU (GGML_GPU_EXPERT_POLICY_*)
    int32_t    probation_slots;
    uint32_t   min_hot_hits;
    uint64_t   expert_total_bytes;
    int32_t    device;
} ese_expert_state;

typedef struct ese_gather_component_c {
    const uint8_t * host_base;
    const uint8_t * peer_bases[ESE_MAX_PEERS];
    uint8_t       * vram_base;
    size_t          slice_bytes;
} ese_gather_component_c;

int  ese_state_init(ese_expert_state * st, int device, int n_expert, int n_slots, int policy);
void ese_state_free(ese_expert_state * st);

// 1-warp resolve in the compute stream: slot lookup + LFU-SLRU eviction, 0 host roundtrip.
// n_tokens == 1 is ESE's fast_decode_step1 path; ids is [n_tokens][ids_row_stride].
int ese_resolve_step(const ese_expert_state * st, const int32_t * d_ids, int32_t * d_remap_ids,
                     int n_tokens, int n_expert_used, int ids_row_stride, int use_lfu,
                     cudaStream_t stream);

// per-ubatch routed-token histogram, [n_expert] uint32
int ese_count_ubatch(const int32_t * d_ids, uint32_t * d_counts, int n_expert,
                     int n_expert_used, int n_tokens, int ids_row_stride, cudaStream_t stream);

// 8-CTA aux_stream UVA gather of the misses the resolve kernel recorded
int ese_gather_misses_uva(const ese_expert_state * st, int32_t n_cta,
                          ese_gather_component_c c0, ese_gather_component_c c1, ese_gather_component_c c2,
                          int comp_begin, int comp_end, cudaStream_t aux_stream);

#ifdef __cplusplus
}
#endif
