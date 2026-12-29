// OG-FITQ-2 Unified Engine Bridge: full-model & sparse FITQ 2.0 sidecar packs
// wired into C1 MoE (llama-server / llama-bench) via GGML_C1_FITQ2_DIR.
#include "c1-fitq2-moe.h"

#include "ggml-fitq/fitq2-codec.h"
#include "ggml-fitq/fitq2-cpu.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace {

static constexpr int kMaxLayers  = 256;
static constexpr int kMaxExperts = 1024;

struct Fitq2ExpertBinding {
    const fitq2_code_type * code = nullptr;
    const uint8_t * streams      = nullptr;
    const uint8_t * u8           = nullptr;
    const float * srow           = nullptr;
    const uint32_t * out_signs   = nullptr;
    const uint32_t * in_signs    = nullptr;
    int N_out                    = 0;
    int K                        = 0;
    int N_total                  = 0;
    int row_offset               = 0;
    int rot_in                   = 128;
    int rot_out                  = 128;
    float unit                   = 1.0f;
    bool is_plain8               = false;
    bool valid                   = false;
};

struct Fitq2LayerProj {
    Fitq2ExpertBinding experts[kMaxExperts];
    int bound_count = 0;
    int max_expert  = -1;
    int N_out       = 0;
    int K           = 0;
};

struct C1RowMapping {
    int32_t i1;
    int32_t i2;
};

static std::once_flag g_init_once;
static bool g_enabled = false;

static constexpr uint32_t kRotCacheSlots = 256;
static constexpr int      kRotCacheMaxK  = 8192;

struct alignas(64) Fitq2RotSlot {
    std::atomic<uint64_t> claim_tag{0};
    std::atomic<uint64_t> ready_tag{0};
    const uint32_t *      in_signs = nullptr;
    int32_t               sum_a    = 0;
    float                 amax     = 0.0f;
    int8_t                aq[kRotCacheMaxK];
};

static std::atomic<uint32_t> g_rot_epoch{1};
static Fitq2RotSlot          g_rot_cache[kRotCacheSlots];
static std::vector<std::unique_ptr<fitq2::Container>> g_containers;
static Fitq2LayerProj g_table[kMaxLayers][3]; // 0=gate, 1=up, 2=down
static std::atomic<uint64_t> g_tile_calls{0};

static inline int sign_bit_u32(const uint32_t * bits, int i) {
    return (int) ((bits[i >> 5] >> (i & 31)) & 1u);
}

static void fwht_inplace(float * x, int n) {
    for (int h = 1; h < n; h <<= 1) {
        for (int i = 0; i < n; i += h << 1) {
            for (int j = i; j < i + h; ++j) {
                const float u = x[j];
                const float v = x[j + h];
                x[j]     = u + v;
                x[j + h] = u - v;
            }
        }
    }
}

static void rotate_and_a8_quant(const float * x, int K, int rot_in, const uint32_t * signs_in,
                                float * xt, int8_t * a_out, int32_t * sum_out, float * amax_out) {
    for (int i = 0; i < K; ++i) {
        xt[i] = sign_bit_u32(signs_in, i) ? -x[i] : x[i];
    }
    const float inv_sqrt = 1.0f / std::sqrt((float) rot_in);
    float amax = 0.0f;
    for (int base = 0; base < K; base += rot_in) {
        fwht_inplace(xt + base, rot_in);
        for (int i = 0; i < rot_in; ++i) {
            const float v = xt[base + i] * inv_sqrt;
            xt[base + i] = v;
            const float av = std::fabs(v);
            if (av > amax) amax = av;
        }
    }
    int32_t s = 0;
    if (amax == 0.0f) {
        std::memset(a_out, 0, (size_t) K);
    } else {
        const float inv = 127.0f / amax;
        for (int i = 0; i < K; ++i) {
            int q = (int) std::lrintf(xt[i] * inv);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            a_out[i] = (int8_t) q;
            s += q;
        }
    }
    *sum_out  = s;
    *amax_out = amax;
}

static void post_gemv_slice(float * y_slice, int row_offset, int row_begin, int row_end,
                            int rot_out, const uint32_t * out_signs_full) {
    const float inv_sqrt = 1.0f / std::sqrt((float) rot_out);
    const int len = row_end - row_begin;
    for (int off = 0; off < len; off += rot_out) {
        fwht_inplace(y_slice + off, rot_out);
        const int full_base = row_offset + row_begin + off;
        for (int i = 0; i < rot_out; ++i) {
            const float v = y_slice[off + i] * inv_sqrt;
            y_slice[off + i] = sign_bit_u32(out_signs_full, full_base + i) ? -v : v;
        }
    }
}

// Fast parser for "blk.<L>.ffn_{gate,up,down}_exps.weight"
static inline bool parse_gguf_moe_name(const char * name, int * out_layer, int * out_proj) {
    if (!name || name[0] != 'b' || name[1] != 'l' || name[2] != 'k' || name[3] != '.') {
        return false;
    }
    const char * p = name + 4;
    if (*p < '0' || *p > '9') return false;
    int layer = 0;
    while (*p >= '0' && *p <= '9') {
        layer = layer * 10 + (*p - '0');
        if (layer >= kMaxLayers) return false;
        ++p;
    }
    if (std::strncmp(p, ".ffn_", 5) != 0) return false;
    p += 5;
    if (std::strcmp(p, "gate_exps.weight") == 0) {
        *out_layer = layer; *out_proj = 0; return true;
    }
    if (std::strcmp(p, "up_exps.weight") == 0) {
        *out_layer = layer; *out_proj = 1; return true;
    }
    if (std::strcmp(p, "down_exps.weight") == 0) {
        *out_layer = layer; *out_proj = 2; return true;
    }
    return false;
}

// Parses HF record names like:
//   model.language_model.layers.<L>.mlp.experts.<E>.{gate,up,down,gate_up}[_proj]
//   model.layers.<L>.mlp.experts.<E>.{gate,up,down,gate_up}[_proj]
static bool parse_manifest_expert_name(const std::string & name, int * out_layer, int * out_expert, std::string * out_tag) {
    const size_t pos_layers = name.find("layers.");
    if (pos_layers == std::string::npos) return false;
    size_t i = pos_layers + 7;
    if (i >= name.size() || name[i] < '0' || name[i] > '9') return false;
    int layer = 0;
    while (i < name.size() && name[i] >= '0' && name[i] <= '9') {
        layer = layer * 10 + (name[i] - '0');
        if (layer >= kMaxLayers) return false;
        ++i;
    }
    const std::string exp_key = ".mlp.experts.";
    if (name.compare(i, exp_key.size(), exp_key) != 0) return false;
    i += exp_key.size();
    if (i >= name.size() || name[i] < '0' || name[i] > '9') return false;
    int expert = 0;
    while (i < name.size() && name[i] >= '0' && name[i] <= '9') {
        expert = expert * 10 + (name[i] - '0');
        if (expert >= kMaxExperts) return false;
        ++i;
    }
    if (i >= name.size() || name[i] != '.') return false;
    *out_layer  = layer;
    *out_expert = expert;
    *out_tag    = name.substr(i + 1);
    return true;
}

static void bind_one_slot(int layer, int proj, int expert,
                          const fitq2::Record & r,
                          const uint8_t * streams_ptr,
                          const uint8_t * u8_ptr,
                          const float * srow_ptr,
                          const uint32_t * out_signs_ptr,
                          const uint32_t * in_signs_bits,
                          int rec_N, int rec_K,
                          int N_out, int row_offset) {
    if (layer < 0 || layer >= kMaxLayers || proj < 0 || proj > 2 || expert < 0 || expert >= kMaxExperts) {
        return;
    }
    // fwht_inplace() assumes a power-of-two block, and the block must fit the
    // stack buffers used for the activation copy.
    if (r.rot_in < 1 || r.rot_in > 8192 || (r.rot_in & (r.rot_in - 1)) != 0 ||
        r.rot_out < 1 || r.rot_out > 8192 || (r.rot_out & (r.rot_out - 1)) != 0) {
        return;
    }
    if ((rec_K % r.rot_in) != 0 || (N_out % r.rot_out) != 0) {
        return;
    }
    Fitq2LayerProj & lp = g_table[layer][proj];
    Fitq2ExpertBinding & b = lp.experts[expert];
    if (!b.valid) {
        lp.bound_count++;
        if (expert > lp.max_expert) lp.max_expert = expert;
    }
    b.code       = r.code_type;
    b.streams    = streams_ptr;
    b.u8         = u8_ptr;
    b.srow       = srow_ptr;
    b.out_signs  = out_signs_ptr;
    b.in_signs   = in_signs_bits;
    b.N_out      = N_out;
    b.K          = rec_K;
    b.N_total    = rec_N;
    b.row_offset = row_offset;
    b.rot_in     = r.rot_in;
    b.rot_out    = r.rot_out;
    b.unit       = r.unit;
    b.is_plain8  = (r.kind == "plain8");
    b.valid      = true;
    lp.N_out     = N_out;
    lp.K         = rec_K;
}

static void init_fitq2_once() {
    const char * env_dir = std::getenv("GGML_C1_FITQ2_DIR");
    if (!env_dir || !env_dir[0]) {
        return;
    }
    const char * env_verify = std::getenv("GGML_C1_FITQ2_VERIFY");
    const bool do_verify = (env_verify && std::strcmp(env_verify, "1") == 0);

    std::string dirs_str(env_dir);
    size_t pos = 0;
    size_t total_bound = 0;
    while (pos < dirs_str.size()) {
        const size_t sep = dirs_str.find(':', pos);
        const std::string dir = dirs_str.substr(pos, sep == std::string::npos ? std::string::npos : sep - pos);
        pos = (sep == std::string::npos) ? dirs_str.size() : sep + 1;
        if (dir.empty()) continue;

        auto c = std::make_unique<fitq2::Container>();
        fitq2::OpenOptions opts;
        opts.roles            = {"experts", "signs"};
        opts.skip_roles       = {"experts", "signs", "tables", "core", "native", "linear_attn", "shared"};
        opts.verify_shard_sha = do_verify;
        opts.verify_tensor_sha = do_verify;

        std::string err;
        if (!fitq2::open_dir(dir, *c, err, opts)) {
            std::fprintf(stderr, "[C1-FITQ2] ERROR opening '%s': %s\n", dir.c_str(), err.c_str());
            continue;
        }

        size_t mapped_shards = 0;
#if defined(__linux__)
        for (const auto & sh : c->shards) {
            if (sh.map && sh.bytes > 0) {
                (void) madvise((void *) sh.map, (size_t) sh.bytes, MADV_WILLNEED);
                mapped_shards++;
            }
        }
#else
        for (const auto & sh : c->shards) {
            if (sh.present) mapped_shards++;
        }
#endif

        size_t dir_bound = 0;
        for (const auto & r : c->records) {
            if (!r.bound || r.role != "experts" || r.shape.size() != 2) continue;
            if (r.kind != "packed" && r.kind != "plain8") continue;
            const int rec_N = (int) r.shape[0];
            const int rec_K = (int) r.shape[1];
            if (rec_N <= 0 || rec_K <= 0) continue;
            const fitq2::Part * p_streams   = r.part("streams");
            const fitq2::Part * p_u8        = r.part("u8");
            const fitq2::Part * p_srow      = r.part("s_row");
            const fitq2::Part * p_out_signs = r.part("out_signs");
            if (r.kind == "packed" && (!r.code_type || !p_streams || !p_streams->data)) continue;
            if (r.kind == "plain8" && (!p_u8 || !p_u8->data)) continue;
            if (!p_srow || !p_srow->data || !p_out_signs || !p_out_signs->data || r.sign_in.empty()) continue;

            const fitq2::Record * sin_rec = c->find(r.sign_in);
            if (!sin_rec || !sin_rec->bound) continue;
            const fitq2::Part * p_in_bits = sin_rec->part("bits");
            if (!p_in_bits || !p_in_bits->data) continue;
            // Every bitvector and scale row the kernels read must cover the shape.
            if (sin_rec->kind != "signs" || sin_rec->n < rec_K) continue;
            if (p_in_bits->size < ((size_t) rec_K + 31u) / 32u * 4u) continue;
            if (p_out_signs->size < ((size_t) rec_N + 31u) / 32u * 4u) continue;
            if (p_srow->size < (size_t) rec_N * sizeof(float)) continue;
            const uint32_t * in_bits = (const uint32_t *) p_in_bits->data;

            int layer = -1, expert = -1;
            std::string tag;
            if (!parse_manifest_expert_name(r.name, &layer, &expert, &tag)) continue;

            const uint8_t * streams_ptr    = p_streams ? p_streams->data : nullptr;
            const uint8_t * u8_ptr         = p_u8 ? p_u8->data : nullptr;
            const float * srow_ptr         = (const float *) p_srow->data;
            const uint32_t * out_signs_ptr = (const uint32_t *) p_out_signs->data;

            if (tag == "gate" || tag == "gate_proj") {
                bind_one_slot(layer, 0, expert, r, streams_ptr, u8_ptr, srow_ptr, out_signs_ptr, in_bits, rec_N, rec_K, rec_N, 0);
                dir_bound++;
            } else if (tag == "up" || tag == "up_proj") {
                bind_one_slot(layer, 1, expert, r, streams_ptr, u8_ptr, srow_ptr, out_signs_ptr, in_bits, rec_N, rec_K, rec_N, 0);
                dir_bound++;
            } else if (tag == "down" || tag == "down_proj") {
                bind_one_slot(layer, 2, expert, r, streams_ptr, u8_ptr, srow_ptr, out_signs_ptr, in_bits, rec_N, rec_K, rec_N, 0);
                dir_bound++;
            } else if ((tag == "gate_up" || tag == "gate_up_proj") && (rec_N % 2) == 0) {
                const int half_N = rec_N / 2;
                bind_one_slot(layer, 0, expert, r, streams_ptr, u8_ptr, srow_ptr, out_signs_ptr, in_bits, rec_N, rec_K, half_N, 0);
                bind_one_slot(layer, 1, expert, r, streams_ptr, u8_ptr, srow_ptr, out_signs_ptr, in_bits, rec_N, rec_K, half_N, half_N);
                dir_bound += 2;
            }
        }
        total_bound += dir_bound;
        std::fprintf(stderr, "[C1-FITQ2] mounted '%s': bound %zu expert projections (%zu/%zu shards mapped)\n",
                     dir.c_str(), dir_bound, mapped_shards, c->shards.size());
        g_containers.push_back(std::move(c));
    }

    if (total_bound > 0) {
        g_enabled = true;
    }
}

__attribute__((destructor))
static void fitq2_report_at_exit() {
    const uint64_t calls = g_tile_calls.load(std::memory_order_relaxed);
    if (!g_enabled || calls == 0) return;
    const char * dbg = std::getenv("GGML_C1_DEBUG");
    const char * da  = std::getenv("GGML_DISPATCH_ASSERT");
    if ((dbg && std::strcmp(dbg, "1") == 0) || (da && std::strcmp(da, "1") == 0)) {
        std::fprintf(stderr, "[C1-FITQ2] executed %llu 128-row expert tile dispatches\n",
                     (unsigned long long) calls);
    }
}

} // namespace

extern "C" {

void ggml_c1_fitq2_begin(void) {
    if (!g_enabled) return;
    uint32_t next = g_rot_epoch.fetch_add(1, std::memory_order_relaxed) + 1;
    if (next == 0) {
        g_rot_epoch.store(1, std::memory_order_relaxed);
    }
}

bool ggml_c1_fitq2_enabled(void) {
    std::call_once(g_init_once, init_fitq2_once);
    return g_enabled;
}

bool ggml_c1_fitq2_has_any_expert(const char * tensor_name, int64_t K, int64_t N, int64_t n_experts) {
    std::call_once(g_init_once, init_fitq2_once);
    if (!g_enabled) return false;
    int layer = -1, proj = -1;
    if (!parse_gguf_moe_name(tensor_name, &layer, &proj)) return false;
    (void) n_experts;
    const Fitq2LayerProj & lp = g_table[layer][proj];
    return lp.bound_count > 0 && lp.K == (int) K && lp.N_out == (int) N;
}

bool ggml_c1_fitq2_supersedes_tensor(const char * tensor_name, int64_t n_experts) {
    std::call_once(g_init_once, init_fitq2_once);
    if (!g_enabled || n_experts <= 0) return false;
    int layer = -1, proj = -1;
    if (!parse_gguf_moe_name(tensor_name, &layer, &proj)) return false;
    const Fitq2LayerProj & lp = g_table[layer][proj];
    return lp.bound_count >= (int) n_experts;
}

bool ggml_c1_fitq2_supersedes_by_name(const char * tensor_name) {
    std::call_once(g_init_once, init_fitq2_once);
    if (!g_enabled) return false;
    int layer = -1, proj = -1;
    if (!parse_gguf_moe_name(tensor_name, &layer, &proj)) return false;
    const Fitq2LayerProj & lp = g_table[layer][proj];
    return lp.bound_count > 0 && lp.bound_count == (lp.max_expert + 1) && lp.bound_count >= 64;
}

int ggml_c1_fitq2_expert_rot_out(const char * tensor_name, int64_t K, int64_t N, int expert) {
    if (!g_enabled || expert < 0 || expert >= kMaxExperts) return 0;
    int layer = -1, proj = -1;
    if (!parse_gguf_moe_name(tensor_name, &layer, &proj)) return 0;
    const Fitq2ExpertBinding & b = g_table[layer][proj].experts[expert];
    if (!b.valid || b.K != (int) K || b.N_out != (int) N) return 0;
    return b.rot_out;
}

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
                                size_t dst_nb2) {
    if (!g_enabled || expert < 0 || expert >= kMaxExperts) return false;
    int layer = -1, proj = -1;
    if (!parse_gguf_moe_name(tensor_name, &layer, &proj)) return false;
    const Fitq2ExpertBinding & b = g_table[layer][proj].experts[expert];
    if (!b.valid || b.K != (int) K || b.N_out != (int) N) return false;

    float xt_stack[8192];
    int8_t a_stack[8192];
    std::vector<float> xt_heap;
    std::vector<int8_t> a_heap;
    float * xt = xt_stack;
    int8_t * aq = a_stack;
    if (K > 8192) {
        xt_heap.resize((size_t) K);
        a_heap.resize((size_t) K);
        xt = xt_heap.data();
        aq = a_heap.data();
    }

    const uint32_t epoch = g_rot_epoch.load(std::memory_order_relaxed);
    const C1RowMapping * rows = (const C1RowMapping *) rows_map;
    for (int64_t r = 0; r < cnt; ++r) {
        const int64_t i1  = rows[r].i1;
        const int64_t i2  = rows[r].i2;
        const int64_t i11 = i1 % ne11;
        const float * x = (const float *) ((const uint8_t *) src1_data + (size_t) i11 * src1_nb1 + (size_t) i2 * src1_nb2);
        const int8_t * aq_use = aq;
        int32_t sum_a = 0;
        float amax    = 0.0f;

        bool used_cache = false;
        if (K <= kRotCacheMaxK && epoch != 0 && r < 65535) {
            const uint64_t tag = ((uint64_t) epoch << 32) | ((uint64_t) (uint16_t) expert << 16) | (uint64_t) (uint16_t) r;
            Fitq2RotSlot & slot = g_rot_cache[((uint32_t) expert * 17u + (uint32_t) r) & (kRotCacheSlots - 1u)];
            if (slot.ready_tag.load(std::memory_order_acquire) == tag && slot.in_signs == b.in_signs) {
                aq_use     = slot.aq;
                sum_a      = slot.sum_a;
                amax       = slot.amax;
                used_cache = true;
            } else if (slot.claim_tag.exchange(tag, std::memory_order_acq_rel) != tag) {
                rotate_and_a8_quant(x, (int) K, b.rot_in, b.in_signs, xt, slot.aq, &sum_a, &amax);
                slot.in_signs = b.in_signs;
                slot.sum_a    = sum_a;
                slot.amax     = amax;
                slot.ready_tag.store(tag, std::memory_order_release);
                aq_use     = slot.aq;
                used_cache = true;
            }
        }
        if (!used_cache) {
            rotate_and_a8_quant(x, (int) K, b.rot_in, b.in_signs, xt, aq, &sum_a, &amax);
        }

        float * dst_slice = (float *) (dst_data + (size_t) i1 * dst_nb1 + (size_t) i2 * dst_nb2) + row_begin;
        if (b.is_plain8) {
            fitq2_cpu_gemv_plain8_slice(b.u8, b.N_total, b.K, b.row_offset,
                                        (int) row_begin, (int) row_end,
                                        b.srow, aq_use, sum_a, amax, dst_slice);
        } else {
            fitq2_cpu_gemv_slice(b.code, b.streams, b.N_total, b.K, b.row_offset,
                                 (int) row_begin, (int) row_end,
                                 b.unit, b.srow, aq_use, sum_a, amax, dst_slice);
        }
        post_gemv_slice(dst_slice, b.row_offset, (int) row_begin, (int) row_end,
                        b.rot_out, b.out_signs);
    }

    g_tile_calls.fetch_add(1, std::memory_order_relaxed);
    return true;
}

uint64_t ggml_c1_fitq2_tile_calls(void) {
    return g_tile_calls.load(std::memory_order_relaxed);
}

} // extern "C"
