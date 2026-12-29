// SPDX-License-Identifier: MIT
// Ported from xero00000/expert-streaming-engine 0fea00689 (v2.8.1), MIT,
// ggml/src/ggml-cuda/expert-cache-gpu.cu (kernels: gpu_expert_resolve_kernel,
// gpu_expert_count_ubatch_kernel, gpu_expert_gather_misses_uva_kernel, and the
// take-a-slice helpers copy_slice_cooperative / gather_component_args).
// See THIRD_PARTY_PORTS.md. Host-side state driver here is new: the OldGen hybrid
// fork keeps its own cache LRU, so this module exposes the kernels through a small
// C ABI (ese_*) and owns just the slot arrays they read and write.
#include "ese-expert-cache.cuh"

#include <cstdint>
#include <cstring>

#define GGML_GPU_EXPERT_MAX_COMPONENTS 3
#define GGML_GPU_EXPERT_MAX_EXPERTS    1024
#define GGML_GPU_EXPERT_MAX_TOPK       256
#define ESE_MAX_PEERS                  4
#define WARP_SIZE                      32

namespace {

struct ese_gather_args {
    const uint8_t * host_base;
    const uint8_t * peer_bases[ESE_MAX_PEERS];
    uint8_t       * vram_base;
    size_t          slice_bytes;
};

static __device__ __forceinline__ void ese_set_graph_conditional(ese_cond_handle_t handle, unsigned int val) {
    (void) handle;
    (void) val;
}


__global__ __launch_bounds__(32) void gpu_expert_resolve_kernel(
        const int32_t * __restrict__ d_ids,
        int32_t * __restrict__ d_remap_ids,
        int32_t * __restrict__ d_remap_misses,
        int32_t * __restrict__ d_expert_to_slot,
        int32_t * __restrict__ d_slot_to_expert,
        uint32_t * __restrict__ d_slot_last_used,
        uint32_t * __restrict__ d_slot_hits,
        uint8_t  * __restrict__ d_expert_freq,
        uint8_t  * __restrict__ d_slot_prefetched,
        const int32_t * __restrict__ d_pred_ids,
        int32_t * __restrict__ d_miss_expert,
        int32_t * __restrict__ d_miss_slot,
        int32_t * __restrict__ d_miss_evicted,
        int32_t * __restrict__ d_n_misses,
        uint32_t * __restrict__ d_step_counter,
        unsigned long long * __restrict__ d_stats,
        int32_t  n_expert,
        int32_t  n_slots,
        int32_t  n_expert_used,
        int32_t  n_tokens,
        int32_t  ids_row_stride,
        uint32_t policy,
        int32_t  probation_slots,
        uint32_t min_hot_hits,
        uint64_t expert_total_bytes,
        int32_t  use_lfu,
        int32_t  probe_mode,
        int32_t  policy_d_max_misses,
        ese_cond_handle_t cond_handle,
        int32_t  tok_begin = 0,
        int32_t  tok_end   = -1) {
    __shared__ int32_t  s_ids[GGML_GPU_EXPERT_MAX_TOPK];
    __shared__ int32_t  s_slot[GGML_GPU_EXPERT_MAX_TOPK];
    __shared__ int32_t  s_dup_of[GGML_GPU_EXPERT_MAX_TOPK];
    __shared__ uint8_t  s_is_miss[GGML_GPU_EXPERT_MAX_TOPK];
    __shared__ int32_t  s_miss_pos[GGML_GPU_EXPERT_MAX_TOPK];
    __shared__ int16_t  s_seen_first[GGML_GPU_EXPERT_MAX_EXPERTS];
    __shared__ int32_t  s_n_misses;
    __shared__ uint32_t s_step;
    __shared__ uint32_t s_hits;
    __shared__ uint32_t s_pf_hits;
    __shared__ uint32_t s_evictions;
    __shared__ int32_t  s_hot_count;
    __shared__ uint32_t s_probe_m;
    __shared__ uint32_t s_probe_k8;
    __shared__ uint32_t s_probe_k12;
    __shared__ uint32_t s_probe_k16;
    __shared__ uint32_t s_probe_k24;
    // OG-4.1: per-lane victim-selection cache moved to shared memory so the ported
    // kernel has no runtime-indexed local array (cuobjdump STACK:80 -> 0).
    __shared__ uint64_t s_r_key[WARP_SIZE][8];
    __shared__ uint8_t  s_r_flags[WARP_SIZE][8];

    const int32_t eff_tok_end = (tok_end < 0 || tok_end > n_tokens) ? n_tokens : tok_end;
    const bool    full_batch  = (tok_begin <= 0 && eff_tok_end >= n_tokens);
    const int32_t lane    = (int32_t) threadIdx.x;
    const int32_t total_k = n_tokens * n_expert_used;
    const bool    fast_decode_step1 = (full_batch && n_tokens == 1 && total_k <= WARP_SIZE && probe_mode == 0 && policy_d_max_misses <= 0);
    const bool    use_o1_dedup = (!fast_decode_step1 && n_expert <= GGML_GPU_EXPERT_MAX_EXPERTS);

    if (lane == 0) {
        const uint32_t step = (*d_step_counter) + 1u;
        *d_step_counter = step;
        s_step = step;
    }
    if (use_o1_dedup) {
        for (int32_t e = lane; e < n_expert; e += WARP_SIZE) {
            s_seen_first[e] = -1;
        }
    }
    __syncwarp();

    const uint32_t step = s_step;
    if ((step & 63u) == 0u) {
        if (use_lfu) {
            // Persistent ClassLRU decay (75% retained every 64 steps -> ~180-step half-life):
            // adapts cleanly to topic shifts while preserving multi-turn frequency across evictions.
            for (int32_t e = lane; e < n_expert; e += WARP_SIZE) {
                const uint32_t f = (uint32_t) d_expert_freq[e];
                if (f > 1u) {
                    d_expert_freq[e] = (uint8_t) ((f * 3u) >> 2);
                }
            }
        }
        if (policy == GGML_GPU_EXPERT_POLICY_SLRU && probation_slots > 0 && probation_slots < n_slots) {
            const uint32_t stale_window = (uint32_t) (n_slots * 2);
            for (int32_t s = lane; s < n_slots; s += WARP_SIZE) {
                if (d_slot_hits[s] > 0u && (step - d_slot_last_used[s]) > stale_window) {
                    d_slot_hits[s] >>= 1;
                }
            }
        }
        __syncwarp();
    }

    // Step 1: Resolve routed IDs across [n_tokens, n_expert_used], deduplicate, and lock resident hits.
    if (fast_decode_step1) {
        // Warp-parallel single-token decode fast path: all k_used lanes lookup & lock hits concurrently!
        int32_t e = -1;
        if (lane < total_k) {
            e = d_ids[lane];
            s_ids[lane] = e;
        }
        __syncwarp();

        bool is_hit    = false;
        bool is_pf_hit = false;
        bool is_miss   = false;
        if (lane < total_k) {
            int32_t dup_idx = -1;
            if (e >= 0 && e < n_expert) {
                for (int32_t p = 0; p < lane; ++p) {
                    if (s_ids[p] == e) {
                        dup_idx = p;
                        break;
                    }
                }
            }
            s_dup_of[lane] = dup_idx;
            if (e < 0 || e >= n_expert) {
                s_slot[lane] = e;
            } else if (dup_idx >= 0) {
                s_slot[lane] = -1;
            } else {
                if (use_lfu) {
                    const uint8_t f = d_expert_freq[e];
                    if (f < 255u) {
                        d_expert_freq[e] = (uint8_t) (f + 1u);
                    }
                }
                const int32_t sl = d_expert_to_slot[e];
                if (sl >= 0) {
                    d_slot_last_used[sl] = step;
                    if (d_slot_prefetched[sl] != 0u) {
                        d_slot_prefetched[sl] = 0u;
                        is_pf_hit = true;
                    }
                    d_slot_hits[sl] += 1u;
                    s_slot[lane] = sl;
                    is_hit = true;
                } else {
                    s_slot[lane] = -1;
                    is_miss = true;
                }
            }
            s_is_miss[lane] = is_miss ? 1u : 0u;
        }
        const uint32_t hit_mask  = __ballot_sync(0xffffffffu, is_hit);
        const uint32_t pf_mask   = __ballot_sync(0xffffffffu, is_pf_hit);
        const uint32_t miss_mask = __ballot_sync(0xffffffffu, is_miss);
        if (is_miss) {
            const uint32_t rank = (uint32_t) __popc(miss_mask & ((1u << lane) - 1u));
            s_miss_pos[rank] = lane;
        }
        if (lane == 0) {
            s_n_misses  = __popc(miss_mask);
            s_hits      = (uint32_t) __popc(hit_mask);
            s_pf_hits   = (uint32_t) __popc(pf_mask);
            s_evictions = 0u;
            s_probe_m   = 0u;
            s_probe_k8  = 0u;
            s_probe_k12 = 0u;
            s_probe_k16 = 0u;
            s_probe_k24 = 0u;
        }
        __syncwarp();
    } else if (lane == 0) {
        uint32_t hits      = 0u;
        uint32_t pf_hits   = 0u;
        int32_t  misses    = 0;
        uint32_t probe_m   = 0u;
        uint32_t probe_k8  = 0u;
        uint32_t probe_k12 = 0u;
        uint32_t probe_k16 = 0u;
        uint32_t probe_k24 = 0u;

        for (int32_t t = 0; t < n_tokens; ++t) {
            const int32_t * row_ids = d_ids + (size_t) t * (size_t) ids_row_stride;
            const int32_t   j_base  = t * n_expert_used;
            if (t < tok_begin || t >= eff_tok_end) {
                const int32_t mask_id = (t < tok_begin || tok_begin > 0) ? -2 : -1;
                for (int32_t r = 0; r < n_expert_used; ++r) {
                    const int32_t j = j_base + r;
                    s_ids[j]     = -1;
                    s_dup_of[j]  = -1;
                    s_is_miss[j] = 0u;
                    s_slot[j]    = mask_id;
                }
                continue;
            }
            int32_t tok_misses = 0;
            for (int32_t r = 0; r < n_expert_used; ++r) {
                const int32_t j = j_base + r;
                const int32_t e = row_ids[r];
                s_ids[j]    = e;
                s_dup_of[j] = -1;
                s_is_miss[j] = 0u;
                if (e < 0 || e >= n_expert) {
                    s_slot[j] = e; // preserve sentinel/invalid ID as-is
                    continue;
                }
                int32_t dup_idx = -1;
                if (use_o1_dedup) {
                    const int16_t prev = s_seen_first[e];
                    if (prev >= 0) {
                        dup_idx = (int32_t) prev;
                    } else {
                        s_seen_first[e] = (int16_t) j;
                    }
                } else {
                    for (int32_t p = 0; p < j; ++p) {
                        if (s_ids[p] == e) {
                            dup_idx = p;
                            break;
                        }
                    }
                }
                if (dup_idx >= 0) {
                    s_dup_of[j] = dup_idx;
                    s_slot[j]   = -1;
                    if (n_tokens > 1) {
                        hits++; // cross-token batch reuse hit
                    }
                    continue;
                }

                if (use_lfu) {
                    const uint8_t f = d_expert_freq[e];
                    if (f < 255u) {
                        d_expert_freq[e] = (uint8_t) (f + 1u);
                    }
                }

                const int32_t sl = d_expert_to_slot[e];
                if (sl >= 0) {
                    d_slot_last_used[sl] = step; // lock against eviction this step
                    if (d_slot_prefetched[sl] != 0u) {
                        d_slot_prefetched[sl] = 0u;
                        pf_hits++;
                        d_slot_hits[sl] += 1u; // consumed lookahead prefetch counts toward Hot-tier promotion
                    } else {
                        d_slot_hits[sl] += 1u; // promote to hot tier in-place (zero copy!)
                    }
                    s_slot[j] = sl;
                    hits++;
                } else {
                    if (policy_d_max_misses > 0 && tok_misses >= policy_d_max_misses) {
                        // ESE v2.3.0 Policy-D tail-miss dropping (opt-in via ESE_EXPERT_POLICY_D_MAX_MISSES):
                        // Skip lowest-ranked tail misses beyond the per-token latency SLO cap with
                        // zero L1 eviction and zero PCIe/NVMe fetch (emits -1 sentinel -> zero contribution).
                        s_slot[j]    = -1;
                        s_is_miss[j] = 0u;
                        continue;
                    }
                    tok_misses++;
                    s_slot[j] = -1;
                    s_is_miss[j] = 1u;
                    s_miss_pos[misses] = j;
                    misses++;
                    if (probe_mode && n_tokens == 1) {
                        probe_m++;
                        const int32_t lim = n_expert < 24 ? n_expert : 24;
                        for (int32_t p = 0; p < lim; ++p) {
                            if (d_pred_ids[p] == e) {
                                if (p < 8)  probe_k8++;
                                if (p < 12) probe_k12++;
                                if (p < 16) probe_k16++;
                                probe_k24++;
                                break;
                            }
                        }
                    }
                }
            }
        }
        s_n_misses  = misses;
        s_hits      = hits;
        s_pf_hits   = pf_hits;
        s_evictions = 0u;
        s_probe_m   = probe_m;
        s_probe_k8  = probe_k8;
        s_probe_k12 = probe_k12;
        s_probe_k16 = probe_k16;
        s_probe_k24 = probe_k24;
    }
    __syncwarp();

    const int32_t  n_misses = s_n_misses;
    const bool     use_slru = (policy == GGML_GPU_EXPERT_POLICY_SLRU && probation_slots > 0 && probation_slots < n_slots);
    const int32_t  max_hot  = use_slru ? (n_slots - probation_slots) : n_slots;

    // Step 2: Single-pass register-cached warp-parallel victim selection for n_slots <= 256!
    // Eliminates the separate local_hot scan AND (n_misses - 1) redundant global scans.
    constexpr int32_t k_reg_slot_cap = 8; // 8 * 32 = 256 slots cached directly in registers
    if (n_misses > 0 && n_slots <= k_reg_slot_cap * WARP_SIZE) {
        int32_t  r_cnt     = 0;
        int32_t  local_hot = 0;

        for (int32_t s = lane; s < n_slots; s += WARP_SIZE) {
            const uint32_t lu    = d_slot_last_used[s];
            const int32_t  cur_e = d_slot_to_expert[s];
            const bool     locked = (lu == step);
            const bool     empty  = (cur_e < 0);
            const bool     is_hot = (use_slru && !empty && d_slot_hits[s] >= min_hot_hits);
            if (is_hot) {
                local_hot++;
            }
            uint64_t base_key;
            if (empty) {
                base_key = (uint64_t) (uint32_t) s;
            } else if (!use_slru) {
                base_key = (uint64_t) lu;
            } else {
                const uint64_t f_bucket = use_lfu ? (uint64_t) d_expert_freq[cur_e] : 0ULL;
                base_key = (f_bucket << 32) | (uint64_t) lu;
            }
            s_r_key[lane][r_cnt] = base_key;
            s_r_flags[lane][r_cnt] = (uint8_t) ((locked ? 1u : 0u) | (empty ? 2u : 0u) | (is_hot ? 4u : 0u));
            r_cnt++;
        }

        if (use_slru) {
            #pragma unroll
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                local_hot += __shfl_down_sync(0xffffffffu, local_hot, offset);
            }
            if (lane == 0) {
                s_hot_count = local_hot;
            }
            __syncwarp();
        }

        for (int32_t m = 0; m < n_misses; ++m) {
            const bool evict_hot_first = use_slru && (s_hot_count > max_hot);

            uint64_t best_key  = UINT64_MAX;
            int32_t  best_slot = -1;

            for (int32_t k = 0; k < r_cnt; ++k) {
                const uint8_t fl = s_r_flags[lane][k];
                if (fl & 1u) {
                    continue; // locked by current batch's hit or earlier miss
                }
                const int32_t s = lane + k * WARP_SIZE;
                uint64_t key;
                if (fl & 2u) {
                    key = (0ULL << 48) | s_r_key[lane][k];
                } else if (!use_slru) {
                    key = (1ULL << 48) | s_r_key[lane][k];
                } else {
                    const bool is_hot = (fl & 4u) != 0u;
                    const uint64_t tier = evict_hot_first ? (is_hot ? 1ULL : 2ULL) : (is_hot ? 2ULL : 1ULL);
                    key = (tier << 48) | s_r_key[lane][k];
                }
                if (key < best_key || (key == best_key && (best_slot < 0 || s < best_slot))) {
                    best_key  = key;
                    best_slot = s;
                }
            }

            #pragma unroll
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                const uint64_t o_key  = __shfl_down_sync(0xffffffffu, best_key, offset);
                const int32_t  o_slot = __shfl_down_sync(0xffffffffu, best_slot, offset);
                if (o_key < best_key || (o_key == best_key && o_slot >= 0 && (best_slot < 0 || o_slot < best_slot))) {
                    best_key  = o_key;
                    best_slot = o_slot;
                }
            }

            int32_t f_slot = (best_slot >= 0) ? best_slot : 0;
            f_slot = __shfl_sync(0xffffffffu, f_slot, 0);

            if ((f_slot & (WARP_SIZE - 1)) == lane) {
                const int32_t k = f_slot >> 5;
                if (k < r_cnt) {
                    s_r_flags[lane][k] |= 1u; // lock victim in shared for remaining misses!
                }
            }

            if (lane == 0) {
                const int32_t j     = s_miss_pos[m];
                const int32_t e     = s_ids[j];
                const int32_t old_e = d_slot_to_expert[f_slot];
                if (old_e >= 0) {
                    if (use_slru && d_slot_hits[f_slot] >= min_hot_hits) {
                        s_hot_count--;
                    }
                    d_expert_to_slot[old_e] = -1;
                    s_evictions++;
                }
                d_slot_to_expert[f_slot]  = e;
                d_expert_to_slot[e]       = f_slot;
                d_slot_last_used[f_slot]  = step;
                d_slot_hits[f_slot]       = 0u;
                d_slot_prefetched[f_slot] = 0u;
                s_slot[j]                 = f_slot;
                d_miss_expert[m]          = e;
                d_miss_slot[m]            = f_slot;
                if (d_miss_evicted != nullptr) {
                    d_miss_evicted[m]     = old_e;
                }
            }
            __syncwarp();
        }
    } else if (n_misses > 0) {
        // Fallback for very large caches (> 256 slots/layer).
        if (use_slru) {
            int32_t local_hot = 0;
            for (int32_t s = lane; s < n_slots; s += WARP_SIZE) {
                if (d_slot_to_expert[s] >= 0 && d_slot_hits[s] >= min_hot_hits) {
                    local_hot++;
                }
            }
            #pragma unroll
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                local_hot += __shfl_down_sync(0xffffffffu, local_hot, offset);
            }
            if (lane == 0) {
                s_hot_count = local_hot;
            }
            __syncwarp();
        }

        for (int32_t m = 0; m < n_misses; ++m) {
            const bool evict_hot_first = use_slru && (s_hot_count > max_hot);

            uint64_t best_key  = UINT64_MAX;
            int32_t  best_slot = -1;

            for (int32_t s = lane; s < n_slots; s += WARP_SIZE) {
                const uint32_t lu = d_slot_last_used[s];
                if (lu == step) {
                    continue;
                }
                const int32_t cur_e = d_slot_to_expert[s];

                uint64_t key;
                if (cur_e < 0) {
                    key = (0ULL << 48) | (uint64_t) (uint32_t) s;
                } else if (!use_slru) {
                    key = (1ULL << 48) | (uint64_t) lu;
                } else {
                    const bool is_hot = (d_slot_hits[s] >= min_hot_hits);
                    const uint64_t tier = evict_hot_first ? (is_hot ? 1ULL : 2ULL) : (is_hot ? 2ULL : 1ULL);
                    const uint64_t f_bucket = use_lfu
                        ? (uint64_t) d_expert_freq[cur_e]
                        : 0ULL;
                    key = (tier << 48) | (f_bucket << 32) | (uint64_t) lu;
                }

                if (key < best_key || (key == best_key && (best_slot < 0 || s < best_slot))) {
                    best_key  = key;
                    best_slot = s;
                }
            }

            #pragma unroll
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
                const uint64_t o_key  = __shfl_down_sync(0xffffffffu, best_key, offset);
                const int32_t  o_slot = __shfl_down_sync(0xffffffffu, best_slot, offset);
                if (o_key < best_key || (o_key == best_key && o_slot >= 0 && (best_slot < 0 || o_slot < best_slot))) {
                    best_key  = o_key;
                    best_slot = o_slot;
                }
            }

            if (lane == 0) {
                const int32_t f_slot = best_slot >= 0 ? best_slot : 0;
                const int32_t j      = s_miss_pos[m];
                const int32_t e      = s_ids[j];
                const int32_t old_e  = d_slot_to_expert[f_slot];
                if (old_e >= 0) {
                    if (use_slru && d_slot_hits[f_slot] >= min_hot_hits) {
                        s_hot_count--;
                    }
                    d_expert_to_slot[old_e] = -1;
                    s_evictions++;
                }
                d_slot_to_expert[f_slot]  = e;
                d_expert_to_slot[e]       = f_slot;
                d_slot_last_used[f_slot]  = step;
                d_slot_hits[f_slot]       = 0u;
                d_slot_prefetched[f_slot] = 0u;
                s_slot[j]                 = f_slot;
                d_miss_expert[m]          = e;
                d_miss_slot[m]            = f_slot;
                if (d_miss_evicted != nullptr) {
                    d_miss_evicted[m]     = old_e;
                }
            }
            __syncwarp();
        }
    }

    // Step 3: emit remapped physical slot IDs in parallel across the warp and update stats.
    for (int32_t j = lane; j < total_k; j += WARP_SIZE) {
        const int32_t dup  = s_dup_of[j];
        const int32_t root = (dup >= 0) ? dup : j;
        const int32_t sl   = s_slot[root];
        if (d_remap_misses != nullptr) {
            const bool missed = (s_is_miss[root] != 0u);
            d_remap_ids[j]    = missed ? -1 : sl;
            d_remap_misses[j] = missed ? sl : -2;
        } else {
            d_remap_ids[j]    = sl;
        }
    }
    if (lane == 0) {
        *d_n_misses = n_misses;
        ese_set_graph_conditional(cond_handle, n_misses > 0 ? 1u : 0u);
        d_stats[0] += 1ULL;
        d_stats[1] += (unsigned long long) s_hits;
        d_stats[2] += (unsigned long long) n_misses;
        d_stats[3] += (unsigned long long) s_evictions;
        d_stats[4] += (unsigned long long) n_misses * (unsigned long long) expert_total_bytes;
        d_stats[7] += (unsigned long long) s_pf_hits;
        if (probe_mode && n_tokens == 1 && s_probe_m > 0u) {
            d_stats[9]  += (unsigned long long) s_probe_m;
            d_stats[10] += (unsigned long long) s_probe_k8;
            d_stats[11] += (unsigned long long) s_probe_k12;
            d_stats[12] += (unsigned long long) s_probe_k16;
            d_stats[13] += (unsigned long long) s_probe_k24;
        }
    }
}

__global__ __launch_bounds__(32) void gpu_expert_count_ubatch_kernel(
        const int32_t * __restrict__ d_ids,
        uint32_t * __restrict__ d_counts,
        int32_t n_expert,
        int32_t n_expert_used,
        int32_t n_tokens,
        int32_t ids_row_stride) {
    __shared__ uint32_t s_cnt[GGML_GPU_EXPERT_MAX_EXPERTS];
    for (int32_t e = (int32_t) threadIdx.x; e < n_expert; e += (int32_t) blockDim.x) {
        s_cnt[e] = 0u;
    }
    __syncthreads();
    const int32_t total = n_tokens * n_expert_used;
    for (int32_t idx = (int32_t) threadIdx.x; idx < total; idx += (int32_t) blockDim.x) {
        const int32_t t = idx / n_expert_used;
        const int32_t r = idx - t * n_expert_used;
        const int32_t e = d_ids[(size_t) t * (size_t) ids_row_stride + (size_t) r];
        if (e >= 0 && e < n_expert) {
            atomicAdd(&s_cnt[e], 1u);
        }
    }
    __syncthreads();
    for (int32_t e = (int32_t) threadIdx.x; e < n_expert; e += (int32_t) blockDim.x) {
        d_counts[e] = s_cnt[e];
    }
}


static __device__ __forceinline__ uint4 ese_ld_global_noalloc_u4(const uint4 * ptr) {
#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm("ld.global.L1::no_allocate.v4.b32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
#else
    return __ldcs(ptr);
#endif
}

static __device__ __forceinline__ void ese_st_global_noalloc_u4(uint4 * ptr, uint4 v) {
#if !defined(GGML_USE_HIPBLAS) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.L1::no_allocate.v4.b32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#else
    *ptr = v;
#endif
}

static __device__ __forceinline__ void copy_slice_cooperative(
        uint8_t * __restrict__ dst,
        const uint8_t * __restrict__ src,
        size_t n_bytes,
        size_t gtid,
        size_t gstride) {
    const uintptr_t align_mask = reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst);
    if ((align_mask & 15u) == 0u) {
        const size_t n_u4 = n_bytes >> 4;
        const uint4 * __restrict__ s4 = reinterpret_cast<const uint4 *>(src);
        uint4       * __restrict__ d4 = reinterpret_cast<uint4 *>(dst);
        size_t idx = gtid;
        for (; idx + 3u * gstride < n_u4; idx += 4u * gstride) {
            const uint4 v0 = ese_ld_global_noalloc_u4(s4 + idx);
            const uint4 v1 = ese_ld_global_noalloc_u4(s4 + idx + gstride);
            const uint4 v2 = ese_ld_global_noalloc_u4(s4 + idx + 2u * gstride);
            const uint4 v3 = ese_ld_global_noalloc_u4(s4 + idx + 3u * gstride);
            ese_st_global_noalloc_u4(d4 + idx,                v0);
            ese_st_global_noalloc_u4(d4 + idx + gstride,      v1);
            ese_st_global_noalloc_u4(d4 + idx + 2u * gstride, v2);
            ese_st_global_noalloc_u4(d4 + idx + 3u * gstride, v3);
        }
        for (; idx < n_u4; idx += gstride) {
            ese_st_global_noalloc_u4(d4 + idx, ese_ld_global_noalloc_u4(s4 + idx));
        }
        const size_t rem_off = n_u4 << 4;
        for (size_t off = rem_off + gtid; off < n_bytes; off += gstride) {
            dst[off] = src[off];
        }
    } else if ((align_mask & 3u) == 0u) {
        const size_t n_u1 = n_bytes >> 2;
        const uint32_t * __restrict__ s1 = reinterpret_cast<const uint32_t *>(src);
        uint32_t       * __restrict__ d1 = reinterpret_cast<uint32_t *>(dst);
        for (size_t idx = gtid; idx < n_u1; idx += gstride) {
            d1[idx] = s1[idx];
        }
        const size_t rem_off = n_u1 << 2;
        for (size_t off = rem_off + gtid; off < n_bytes; off += gstride) {
            dst[off] = src[off];
        }
    } else {
        for (size_t off = gtid; off < n_bytes; off += gstride) {
            dst[off] = src[off];
        }
    }
}

// OG-4.1: a runtime index into a by-value kernel-parameter struct array makes nvcc
// copy the whole struct to local memory (cuobjdump STACK:168). Select with constants.
static __device__ __forceinline__ const uint8_t * ese_peer_base(const ese_gather_args & a, int pidx) {
    switch (pidx) {
        case 0: return a.peer_bases[0];
        case 1: return a.peer_bases[1];
        case 2: return a.peer_bases[2];
        case 3: return a.peer_bases[3];
        default: return nullptr;
    }
}

__global__ __launch_bounds__(256) void gpu_expert_gather_misses_uva_kernel(
        const int32_t * __restrict__ d_n_misses,
        const int32_t * __restrict__ d_miss_expert,
        const int32_t * __restrict__ d_miss_slot,
        const int32_t * __restrict__ d_peer_expert_to_slot,
        unsigned long long * __restrict__ d_stats,
        uint64_t expert_total_bytes,
        uint32_t comp_begin,
        uint32_t comp_end,
        ese_gather_args comp0,
        ese_gather_args comp1,
        ese_gather_args comp2) {
    const int32_t n_misses = *d_n_misses;
    if (n_misses <= 0 || comp_begin >= comp_end) {
        return;
    }

    const size_t gtid    = (size_t) blockIdx.x * (size_t) blockDim.x + (size_t) threadIdx.x;
    const size_t gstride = (size_t) gridDim.x  * (size_t) blockDim.x;

    for (int32_t m = 0; m < n_misses; ++m) {
        const size_t  src_e    = (size_t) d_miss_expert[m];
        const size_t  dst_s    = (size_t) d_miss_slot[m];
        const int32_t packed   = (d_peer_expert_to_slot != nullptr) ? d_peer_expert_to_slot[src_e] : -1;
        const int32_t pidx     = (packed >= 0) ? (packed >> 24) : -1;
        const int32_t peer_s   = (packed >= 0) ? (packed & 0x00FFFFFF) : -1;
        const bool    use_peer = (pidx >= 0 && pidx < ESE_MAX_PEERS &&
                                  peer_s >= 0 && ese_peer_base(comp0, pidx) != nullptr);
        if (use_peer && comp_begin == 0u && gtid == 0 && d_stats != nullptr) {
            d_stats[14] += 1ULL;
            d_stats[15] += (unsigned long long) expert_total_bytes;
        }
        for (uint32_t c = comp_begin; c < comp_end; ++c) {
            // OG-4.1: component fields selected per scalar (no struct temporary on the stack,
            // which cuobjdump counted as STACK:168); semantics identical to an array of 3.
            const uint8_t * host_base = nullptr;
            const uint8_t * peer_base = nullptr;
            uint8_t       * vram_base = nullptr;
            size_t          sb        = 0;
            if (c == 0u) {
                host_base = comp0.host_base; vram_base = comp0.vram_base; sb = comp0.slice_bytes;
                if (use_peer) peer_base = ese_peer_base(comp0, pidx);
            } else if (c == 1u) {
                host_base = comp1.host_base; vram_base = comp1.vram_base; sb = comp1.slice_bytes;
                if (use_peer) peer_base = ese_peer_base(comp1, pidx);
            } else {
                host_base = comp2.host_base; vram_base = comp2.vram_base; sb = comp2.slice_bytes;
                if (use_peer) peer_base = ese_peer_base(comp2, pidx);
            }
            const uint8_t * src = use_peer
                ? (peer_base + (size_t) peer_s * sb)
                : (host_base + src_e * sb);
            uint8_t       * dst = vram_base + dst_s * sb;
            copy_slice_cooperative(dst, src, sb, gtid, gstride);
        }
    }
}


} // namespace
