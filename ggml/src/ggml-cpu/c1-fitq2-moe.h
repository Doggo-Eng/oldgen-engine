// OG-FITQ-2 Unified Engine Bridge: full-model & sparse FITQ 2.0 sidecar packs
// wired into C1 MoE (llama-server / llama-bench) via GGML_C1_FITQ2_DIR.
#ifndef C1_FITQ2_MOE_H
#define C1_FITQ2_MOE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Called once by ggml_c1_moe_begin on thread 0 before the worker barrier to
// advance the lock-free per-call FWHT/A8 input-rotation cache epoch.
void ggml_c1_fitq2_begin(void);

// True when GGML_C1_FITQ2_DIR loaded at least one FITQ 2.0 expert matrix.
bool ggml_c1_fitq2_enabled(void);

// True when at least one expert of `tensor_name` (blk.<L>.ffn_{gate,up,down}_exps.weight)
// is bound in the FITQ 2.0 container(s) with matching (K=ne00, N=ne01).
bool ggml_c1_fitq2_has_any_expert(const char * tensor_name, int64_t K, int64_t N, int64_t n_experts);

// True when ALL `n_experts` of `tensor_name` are bound in FITQ 2.0 (allows
// llama-model-loader to skip base-GGUF prefetch and C1 to MADV_DONTNEED base pages).
bool ggml_c1_fitq2_supersedes_tensor(const char * tensor_name, int64_t n_experts);

// Name-only check for llama-model-loader prefetch skip (true when the layer+proj
// has >= 256 bound experts or matches the manifest's full expert count).
bool ggml_c1_fitq2_supersedes_by_name(const char * tensor_name);

// Returns rot_out (e.g. 128) if `expert` of `tensor_name` is bound in FITQ 2.0,
// else 0 (caller falls through to OG33MIX1 or base GGUF).
int ggml_c1_fitq2_expert_rot_out(const char * tensor_name, int64_t K, int64_t N, int expert);

// Executes a rot_out-aligned output row slice [row_begin, row_end) for `cnt`
// tokens routed to `expert`, reading FP32 input activations from `src1_data`.
bool ggml_c1_fitq2_forward_tile(const char * tensor_name,
                                int expert,
                                int64_t K,
                                int64_t N,
                                int64_t row_begin,
                                int64_t row_end,
                                const void * src1_data,
                                size_t src1_nb1,
                                size_t src1_nb2,
                                int64_t ne11,
                                const void * rows_map,
                                int64_t cnt,
                                uint8_t * dst_data,
                                size_t dst_nb1,
                                size_t dst_nb2);

uint64_t ggml_c1_fitq2_tile_calls(void);

#ifdef __cplusplus
}
#endif

#endif // C1_FITQ2_MOE_H
