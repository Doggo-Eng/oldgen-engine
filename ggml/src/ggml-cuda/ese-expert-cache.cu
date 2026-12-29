// SPDX-License-Identifier: MIT
// OldGen hybrid-fork port of the ESE v2.8.1 named kernels. The kernel bodies in
// ese-expert-cache-body.inc are sliced verbatim from
// xero00000/expert-streaming-engine 0fea00689, ggml/src/ggml-cuda/expert-cache-gpu.cu
// (MIT). See THIRD_PARTY_PORTS.md.
#include "ese-expert-cache.cuh"

#include <cstdint>
#include <cstring>

#define GGML_GPU_EXPERT_POLICY_LRU  0
#define GGML_GPU_EXPERT_POLICY_SLRU 1

#include "ese-expert-cache-body.inc"

static constexpr uint32_t k_resolve_threads = 32u;  // ESE: WARP_SIZE (1 warp, zero __syncthreads)
static constexpr uint32_t k_gather_threads  = 256u;

static int ese_cuda_fail() {
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        return -1;
    }
    return 0;
}

extern "C" int ese_state_init(ese_expert_state * st, int device, int n_expert, int n_slots, int policy) {
    if (st == nullptr || n_expert <= 0 || n_expert > ESE_MAX_EXPERTS || n_slots <= 0) {
        return -1;
    }
    std::memset(st, 0, sizeof(*st));
    st->device   = device;
    st->n_expert = n_expert;
    st->n_slots  = n_slots;
    st->policy   = policy == GGML_GPU_EXPERT_POLICY_SLRU ? GGML_GPU_EXPERT_POLICY_SLRU : GGML_GPU_EXPERT_POLICY_LRU;
    st->probation_slots   = 0;
    st->min_hot_hits      = 1u;
    st->expert_total_bytes = 0u;
    const size_t slot_cap = (size_t) (n_expert > n_slots ? n_expert : n_slots);
    if (cudaSetDevice(device) != cudaSuccess) {
        (void) cudaGetLastError();
        return -2;
    }
    int rc = 0;
    rc |= cudaMalloc((void **) &st->d_expert_to_slot,   (size_t) n_expert * sizeof(int32_t))  != cudaSuccess;
    rc |= cudaMalloc((void **) &st->d_slot_to_expert,   slot_cap * sizeof(int32_t))           != cudaSuccess;
    rc |= cudaMalloc((void **) &st->d_slot_last_used,   slot_cap * sizeof(uint32_t))          != cudaSuccess;
    rc |= cudaMalloc((void **) &st->d_slot_hits,        slot_cap * sizeof(uint32_t))          != cudaSuccess;
    rc |= cudaMalloc((void **) &st->d_expert_freq,      (size_t) n_expert * sizeof(uint8_t))  != cudaSuccess;
    rc |= cudaMalloc((void **) &st->d_slot_prefetched,  slot_cap * sizeof(uint8_t))           != cudaSuccess;
    rc |= cudaMalloc((void **) &st->d_pred_ids,         ESE_MAX_TOPK * sizeof(int32_t))       != cudaSuccess;
    rc |= cudaMalloc((void **) &st->d_miss_expert,      ESE_MAX_TOPK * sizeof(int32_t))       != cudaSuccess;
    rc |= cudaMalloc((void **) &st->d_miss_slot,        ESE_MAX_TOPK * sizeof(int32_t))       != cudaSuccess;
    rc |= cudaMalloc((void **) &st->d_miss_evicted,     ESE_MAX_TOPK * sizeof(int32_t))       != cudaSuccess;
    rc |= cudaMalloc((void **) &st->d_n_misses,         sizeof(int32_t))                      != cudaSuccess;
    rc |= cudaMalloc((void **) &st->d_step_counter,     sizeof(uint32_t))                     != cudaSuccess;
    rc |= cudaMalloc((void **) &st->d_stats,            16 * sizeof(unsigned long long))      != cudaSuccess;
    if (rc != 0) {
        (void) cudaGetLastError();
        ese_state_free(st);
        return -3;
    }
    // empty state, as ESE's reset_layer_device_state
    (void) cudaMemset(st->d_expert_to_slot, 0xff, (size_t) n_expert * sizeof(int32_t));
    (void) cudaMemset(st->d_slot_to_expert, 0xff, slot_cap * sizeof(int32_t));
    (void) cudaMemset(st->d_slot_last_used, 0x00, slot_cap * sizeof(uint32_t));
    (void) cudaMemset(st->d_slot_hits,      0x00, slot_cap * sizeof(uint32_t));
    (void) cudaMemset(st->d_expert_freq,    0x00, (size_t) n_expert * sizeof(uint8_t));
    (void) cudaMemset(st->d_slot_prefetched, 0x00, slot_cap * sizeof(uint8_t));
    (void) cudaMemset(st->d_pred_ids,       0xff, ESE_MAX_TOPK * sizeof(int32_t));
    (void) cudaMemset(st->d_n_misses,       0x00, sizeof(int32_t));
    (void) cudaMemset(st->d_step_counter,   0x00, sizeof(uint32_t));
    (void) cudaMemset(st->d_stats,          0x00, 16 * sizeof(unsigned long long));
    return ese_cuda_fail();
}

extern "C" void ese_state_free(ese_expert_state * st) {
    if (st == nullptr) return;
    void ** ptrs[] = {
        (void **) &st->d_expert_to_slot, (void **) &st->d_slot_to_expert, (void **) &st->d_slot_last_used,
        (void **) &st->d_slot_hits, (void **) &st->d_expert_freq, (void **) &st->d_slot_prefetched,
        (void **) &st->d_pred_ids, (void **) &st->d_miss_expert, (void **) &st->d_miss_slot,
        (void **) &st->d_miss_evicted, (void **) &st->d_n_misses, (void **) &st->d_step_counter,
        (void **) &st->d_stats,
    };
    for (void ** p : ptrs) {
        if (*p != nullptr) {
            (void) cudaFree(*p);
            *p = nullptr;
        }
    }
    (void) cudaGetLastError();
}

extern "C" int ese_resolve_step(const ese_expert_state * st, const int32_t * d_ids, int32_t * d_remap_ids,
                                int n_tokens, int n_expert_used, int ids_row_stride, int use_lfu,
                                cudaStream_t stream) {
    if (st == nullptr || d_ids == nullptr || d_remap_ids == nullptr || n_tokens <= 0 || n_expert_used <= 0) {
        return -1;
    }
    if (n_expert_used > ESE_MAX_TOPK || n_tokens * n_expert_used > ESE_MAX_TOPK || st->n_expert > ESE_MAX_EXPERTS) {
        return -2;
    }
    if (cudaSetDevice(st->device) != cudaSuccess) {
        (void) cudaGetLastError();
        return -3;
    }
    gpu_expert_resolve_kernel<<<1, k_resolve_threads, 0, stream>>>(
            d_ids, d_remap_ids, /*d_remap_misses=*/nullptr,
            st->d_expert_to_slot, st->d_slot_to_expert, st->d_slot_last_used, st->d_slot_hits,
            st->d_expert_freq, st->d_slot_prefetched, st->d_pred_ids,
            st->d_miss_expert, st->d_miss_slot, st->d_miss_evicted, st->d_n_misses,
            st->d_step_counter, st->d_stats,
            st->n_expert, st->n_slots, n_expert_used, n_tokens, ids_row_stride,
            (uint32_t) st->policy, st->probation_slots,
            st->min_hot_hits > 1u ? (st->min_hot_hits - 1u) : 1u,
            st->expert_total_bytes, use_lfu, /*probe_mode=*/0,
            /*policy_d_max_misses=*/0, /*cond_handle=*/0ULL, /*tok_begin=*/0, /*tok_end=*/-1);
    return ese_cuda_fail();
}

extern "C" int ese_count_ubatch(const int32_t * d_ids, uint32_t * d_counts, int n_expert,
                                int n_expert_used, int n_tokens, int ids_row_stride, cudaStream_t stream) {
    if (d_ids == nullptr || d_counts == nullptr || n_expert <= 0 || n_expert > ESE_MAX_EXPERTS ||
            n_expert_used <= 0 || n_tokens <= 0) {
        return -1;
    }
    gpu_expert_count_ubatch_kernel<<<1, k_resolve_threads, 0, stream>>>(
            d_ids, d_counts, n_expert, n_expert_used, n_tokens, ids_row_stride);
    return ese_cuda_fail();
}

extern "C" int ese_gather_misses_uva(const ese_expert_state * st, int32_t n_cta,
                                     ese_gather_component_c c0, ese_gather_component_c c1, ese_gather_component_c c2,
                                     int comp_begin, int comp_end, cudaStream_t aux_stream) {
    if (st == nullptr || aux_stream == nullptr || comp_begin < 0 || comp_end > ESE_MAX_COMPONENTS || comp_begin >= comp_end) {
        return -1;
    }
    if (cudaSetDevice(st->device) != cudaSuccess) {
        (void) cudaGetLastError();
        return -2;
    }
    const int32_t blocks = n_cta > 0 ? n_cta : 8;  // ESE: 8-CTA overlapped UVA gather on aux_stream
    ese_gather_args comps[ESE_MAX_COMPONENTS] = {};
    const ese_gather_component_c * in[ESE_MAX_COMPONENTS] = { &c0, &c1, &c2 };
    for (int c = 0; c < ESE_MAX_COMPONENTS; ++c) {
        comps[c].host_base   = in[c]->host_base;
        for (int p = 0; p < ESE_MAX_PEERS; ++p) comps[c].peer_bases[p] = in[c]->peer_bases[p];
        comps[c].vram_base   = in[c]->vram_base;
        comps[c].slice_bytes = in[c]->slice_bytes;
    }
    gpu_expert_gather_misses_uva_kernel<<<blocks, k_gather_threads, 0, aux_stream>>>(
            st->d_n_misses, st->d_miss_expert, st->d_miss_slot, /*d_peer_expert_to_slot=*/nullptr,
            st->d_stats, st->expert_total_bytes,
            (uint32_t) comp_begin, (uint32_t) comp_end,
            comps[0], comps[1], comps[2]);
    return ese_cuda_fail();
}
