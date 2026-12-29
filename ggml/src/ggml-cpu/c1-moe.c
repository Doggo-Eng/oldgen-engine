// C1v4 GGML integration: four-block AVX2 K-quant row dots and
// interleaved/hugepage expert arena advice. Work is drained by ggml-cpu's own
// (ith, nth) threads over (expert, row_tile) units; there is no private pool.
//
// Provenance: the four-independent-accumulator/one-hsum structure is ported
// from house c1_kernel.c v4. Q4_K/Q5_K/Q6_K block math is
// transcribed from ggml's AVX2 quants.c (MIT, ggml authors) and rearranged into
// per-block functions so one row reduces only once. MXFP4 experts are carried
// on the same lane: the dot is ggml's AVX2 ggml_vec_dot_mxfp4_q8_0 (E2M1 table
// dequant fused into the dot) over a Q8_0 activation. No AVX-512 is used.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#define GGML_COMMON_IMPL_C
#include "c1-moe.h"
#include "c1-fitq2-moe.h"
#include "quants.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "simd-mappings.h"

#if defined(__linux__) && defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
#define GGML_C1_MOE_AVX2 1
#include <immintrin.h>
#include <stdatomic.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#else
#define GGML_C1_MOE_AVX2 0
#endif

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#if defined(__linux__)
#include <sys/mman.h>
#endif

// ggml/src/ggml-quants.h declarations (block types come from quants.h above).
void dequantize_row_q8_0(const block_q8_0 * x, float * y, int64_t k);
void dequantize_row_q8_K(const block_q8_K * x, float * y, int64_t k);

static _Atomic uint64_t g_calls = 0;
static _Atomic uint64_t g_calls_seen = 0;
static _Atomic uint64_t g_bad = 0;
static float g_maxdiff = 0.0f;
static _Atomic uint64_t g_experts = 0;
static _Atomic uint64_t g_rows = 0;
// Track 3A pre-bench fast-path dispatch assertion counters (house 22 Dec
// 2026): custom_op_dispatches counts MUL_MAT_ID ops the C1 lane actually
// executed; generic_fallback_dispatches counts MUL_MAT_ID ops that fell back
// to ggml-cpu's generic path while GGML_C1_MOE=1 asked for the custom lane.
// Printed at process exit only when GGML_DISPATCH_ASSERT=1; cuda-dispatch-
// assert.py reads the line and refuses any multi-rep bench when either
// condition fails (custom > 0, fallback == 0).
static _Atomic uint64_t g_custom_dispatches = 0;
static _Atomic uint64_t g_generic_fallbacks = 0;

uint64_t ggml_c1_moe_calls(void)   { return atomic_load_explicit(&g_calls, memory_order_relaxed); }
uint64_t ggml_c1_moe_experts(void) { return atomic_load_explicit(&g_experts, memory_order_relaxed); }
uint64_t ggml_c1_moe_rows(void)    { return atomic_load_explicit(&g_rows, memory_order_relaxed); }
void ggml_c1_moe_note_custom(void) {
    atomic_fetch_add_explicit(&g_custom_dispatches, 1, memory_order_relaxed);
}
void ggml_c1_moe_note_fallback(void) {
    atomic_fetch_add_explicit(&g_generic_fallbacks, 1, memory_order_relaxed);
}

// Env lookups cached once per process: getenv() on every thread/call showed
// up in the GLM decode profile (228 MoE calls per token x 64 threads).
#define C1_MAX_EXPERTS 512
static _Atomic int g_c1_env_state = 0;
static int g_c1_env_enabled = 0;
static int g_c1_env_types_set = 0;
static char g_c1_env_types[512];
static int g_c1_env_selfcheck = 0;
static int g_c1_env_mr = 0;
#define C1_MIXED_MR_MAX 4
static int g_c1_env_mixed_mr = 1;
static int g_c1_env_mixed_mr_w = 4;
static int g_c1_env_mx4 = 0;
static int g_c1_env_debug = 0;
static int g_c1_env_debug_calls = 0;
static int g_c1_env_arena_skip = 0;
static int g_c1_env_timing = 0;
static _Atomic uint64_t g_c1_tu[128];
static _Atomic uint64_t g_c1_tn[128];
static _Atomic int g_c1_timing_armed = 0;

static void c1_units_dump(void) {
    int nt = 0;
    uint64_t sum = 0, mn = UINT64_MAX, mx = 0;
    for (int i = 0; i < 128; ++i) {
        const uint64_t c = atomic_load_explicit(&g_c1_tn[i], memory_order_relaxed);
        if (c == 0) continue;
        const uint64_t v = atomic_load_explicit(&g_c1_tu[i], memory_order_relaxed) / c;
        nt++;
        sum += v;
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    if (nt > 0) {
        fprintf(stderr, "C1_TIMING: units_threads=%d units_per_call_sum=%llu units_per_call_min=%llu units_per_call_max=%llu units_per_call_avg=%.2f\n",
                nt, (unsigned long long) sum, (unsigned long long) mn, (unsigned long long) mx,
                (double) sum / nt);
    }
    fflush(stderr);
}

// ---- OG-3.3: EXLR8-style per-expert mixed-width routed experts ----
// The routed-expert tensors (blk.N.ffn_{gate,up,down}_exps.weight) can be served
// from a sidecar file that assigns every expert its own ggml codec (IQ2_XXS /
// IQ3_XXS / Q4_K ...) and byte range. Only those tensors are listed: dense,
// attention, router, vocab and shared-expert tensors stay verbatim in the GGUF.
// Every codec listed takes Q8_K activations, so MUL_MAT_ID quantizes src1 to
// Q8_K once per row (ggml_c1_moe_mixed_dot_type reports that override).
struct c1_mixed_expert { uint32_t type; uint32_t pad; uint64_t offset; uint64_t nbytes; };
struct c1_mixed_tensor {
    char     name[96];
    int64_t  n_experts;
    int64_t  ne00;
    int64_t  ne01;
    struct c1_mixed_expert * exps;
};
static _Atomic int g_c1_mixed_state = 0; // 0 unknown, 1 loaded, -1 absent
static _Atomic int g_c1_mixed_lock = 0;
static struct c1_mixed_tensor * g_c1_mixed = NULL;
static int g_c1_mixed_n = 0;
static const uint8_t * g_c1_mixed_data = NULL;
static size_t g_c1_mixed_data_len = 0;

#define C1_MIXED_MAX_TENSORS 4096
#define C1_MIXED_MAX_EXPERTS 1024

// Codecs the OG33MIX1 lane may name: quantized types whose activation override
// is Q8_K (ggml_c1_moe_mixed_dot_type reports that for every listed tensor).
static int c1_mixed_type_ok(uint32_t type) {
    if (type >= (uint32_t) GGML_TYPE_COUNT) return 0;
    const enum ggml_type t = (enum ggml_type) type;
    if (!ggml_is_quantized(t)) return 0;
    const struct ggml_type_traits_cpu * traits = ggml_get_type_traits_cpu(t);
    if (!traits || !traits->vec_dot) return 0;
    return traits->vec_dot_type == GGML_TYPE_Q8_K;
}

// offset + need <= data_len without unsigned wraparound.
static int c1_mixed_range_ok(const uint8_t * data, size_t data_len, uint64_t offset,
                             uint64_t need) {
    if (!data) return 0;
    if (offset > (uint64_t) data_len) return 0;
    return need <= (uint64_t) data_len - offset;
}

// The first n_rows rows of an expert, starting at offset, must fit the slab.
static int c1_mixed_rows_ok(const uint8_t * data, size_t data_len, uint64_t offset,
                            size_t row_size, int64_t n_rows) {
    if (n_rows <= 0 || row_size == 0) return 0;
    if ((uint64_t) n_rows > UINT64_MAX / (uint64_t) row_size) return 0;
    return c1_mixed_range_ok(data, data_len, offset, (uint64_t) n_rows * (uint64_t) row_size);
}

static void c1_mixed_free(struct c1_mixed_tensor * arr, uint32_t nt) {
    if (!arr) return;
    for (uint32_t i = 0; i < nt; ++i) free(arr[i].exps);
    free(arr);
}

static void c1_mixed_load(void) {
    int expect = 0;
    if (!atomic_compare_exchange_strong_explicit(&g_c1_mixed_lock, &expect, 1,
                                                 memory_order_acq_rel, memory_order_acquire)) {
        while (atomic_load_explicit(&g_c1_mixed_state, memory_order_acquire) == 0) { }
        return;
    }
    atomic_store_explicit(&g_c1_mixed_state, -1, memory_order_release);
    const char * tpath = getenv("GGML_C1_MIXED_TABLE");
    if (!tpath || !*tpath) { atomic_store_explicit(&g_c1_mixed_lock, 2, memory_order_release); return; }
    FILE * f = fopen(tpath, "rb");
    if (!f) { fprintf(stderr, "C1_MIXED: cannot open table %s\n", tpath); atomic_store_explicit(&g_c1_mixed_lock, 2, memory_order_release); return; }
    char magic[8];
    uint32_t ver = 0, nt = 0;
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "OG33MIX1", 8) != 0 ||
        fread(&ver, 4, 1, f) != 1 || fread(&nt, 4, 1, f) != 1 || ver != 1 ||
        nt > C1_MIXED_MAX_TENSORS) {
        fprintf(stderr, "C1_MIXED: bad table header %s\n", tpath);
        fclose(f); atomic_store_explicit(&g_c1_mixed_lock, 2, memory_order_release); return;
    }
    struct c1_mixed_tensor * arr = (struct c1_mixed_tensor *) calloc(nt ? nt : 1, sizeof(*arr));
    if (!arr) {
        fprintf(stderr, "C1_MIXED: out of memory for table %s\n", tpath);
        fclose(f); atomic_store_explicit(&g_c1_mixed_lock, 2, memory_order_release); return;
    }
    for (uint32_t i = 0; i < nt; ++i) {
        uint64_t ne = 0, n00 = 0, n01 = 0;
        if (fread(arr[i].name, 1, 96, f) != 96 || fread(&ne, 8, 1, f) != 1 ||
            fread(&n00, 8, 1, f) != 1 || fread(&n01, 8, 1, f) != 1) {
            fprintf(stderr, "C1_MIXED: short tensor record %u\n", i);
            fclose(f); c1_mixed_free(arr, nt); atomic_store_explicit(&g_c1_mixed_lock, 2, memory_order_release); return;
        }
        arr[i].name[95] = 0;
        if (ne > C1_MIXED_MAX_EXPERTS) {
            fprintf(stderr, "C1_MIXED: tensor %u names %llu experts (cap %d)\n",
                    i, (unsigned long long) ne, C1_MIXED_MAX_EXPERTS);
            fclose(f); c1_mixed_free(arr, nt); atomic_store_explicit(&g_c1_mixed_lock, 2, memory_order_release); return;
        }
        arr[i].n_experts = (int64_t) ne;
        arr[i].ne00 = (int64_t) n00;
        arr[i].ne01 = (int64_t) n01;
        arr[i].exps = (struct c1_mixed_expert *) calloc(ne ? (size_t) ne : 1, sizeof(struct c1_mixed_expert));
        if (!arr[i].exps) {
            fprintf(stderr, "C1_MIXED: out of memory for tensor %u experts\n", i);
            fclose(f); c1_mixed_free(arr, nt); atomic_store_explicit(&g_c1_mixed_lock, 2, memory_order_release); return;
        }
        if (ne && fread(arr[i].exps, sizeof(struct c1_mixed_expert), (size_t) ne, f) != (size_t) ne) {
            fprintf(stderr, "C1_MIXED: short expert table %u\n", i);
            fclose(f); c1_mixed_free(arr, nt); atomic_store_explicit(&g_c1_mixed_lock, 2, memory_order_release); return;
        }
        for (uint64_t e = 0; e < ne; ++e) {
            if (!c1_mixed_type_ok(arr[i].exps[e].type)) {
                fprintf(stderr, "C1_MIXED: unsupported codec type %u for expert %llu of tensor %u\n",
                        arr[i].exps[e].type, (unsigned long long) e, i);
                fclose(f); c1_mixed_free(arr, nt); atomic_store_explicit(&g_c1_mixed_lock, 2, memory_order_release); return;
            }
        }
    }
    fclose(f);
    const char * dpath = getenv("GGML_C1_MIXED_DATA");
    if (!dpath || !*dpath) {
        fprintf(stderr, "C1_MIXED: GGML_C1_MIXED_DATA not set\n");
        c1_mixed_free(arr, nt); atomic_store_explicit(&g_c1_mixed_lock, 2, memory_order_release); return;
    }
    int fd = open(dpath, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "C1_MIXED: cannot open data %s: %s\n", dpath, strerror(errno));
        c1_mixed_free(arr, nt); atomic_store_explicit(&g_c1_mixed_lock, 2, memory_order_release); return;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        fprintf(stderr, "C1_MIXED: stat failed %s\n", dpath);
        close(fd); c1_mixed_free(arr, nt); atomic_store_explicit(&g_c1_mixed_lock, 2, memory_order_release); return;
    }
    void * map = mmap(NULL, (size_t) st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (map == MAP_FAILED) {
        fprintf(stderr, "C1_MIXED: mmap failed %s: %s\n", dpath, strerror(errno));
        c1_mixed_free(arr, nt); atomic_store_explicit(&g_c1_mixed_lock, 2, memory_order_release); return;
    }
    // OG-4.2: 64 cores stream this 166 GB sidecar with a random-expert walk;
    // back it with transparent huge pages so a row does not pay a 4 KiB page
    // walk per 256-weight block (the GGUF expert arena gets the same advice in
    // c1_arena_init). Under numactl --interleave=all the fault policy is
    // already interleaved across both NUMA nodes.
#if defined(__linux__)
    (void) madvise(map, (size_t) st.st_size, MADV_HUGEPAGE);
    (void) madvise(map, (size_t) st.st_size, MADV_WILLNEED);
#endif
    g_c1_mixed = arr;
    g_c1_mixed_n = (int) nt;
    g_c1_mixed_data = (const uint8_t *) map;
    g_c1_mixed_data_len = (size_t) st.st_size;
    atomic_store_explicit(&g_c1_mixed_state, 1, memory_order_release);
    atomic_store_explicit(&g_c1_mixed_lock, 2, memory_order_release);
    fprintf(stderr, "C1_MIXED: loaded table=%s tensors=%d data=%s bytes=%zu\n", tpath, (int) nt, dpath, g_c1_mixed_data_len);
    fflush(stderr);
}

static const struct c1_mixed_tensor * c1_mixed_lookup(const char * name) {
    if (atomic_load_explicit(&g_c1_mixed_state, memory_order_acquire) == 0) c1_mixed_load();
    if (atomic_load_explicit(&g_c1_mixed_state, memory_order_acquire) != 1 || !name) return NULL;
    for (int i = 0; i < g_c1_mixed_n; ++i) {
        if (strncmp(g_c1_mixed[i].name, name, 96) == 0) return &g_c1_mixed[i];
    }
    return NULL;
}

enum ggml_type ggml_c1_moe_mixed_dot_type(const struct ggml_tensor * t) {
    if (!t || !t->name[0]) return GGML_TYPE_COUNT;
    if (!c1_mixed_lookup(t->name)) return GGML_TYPE_COUNT;
    return GGML_TYPE_Q8_K;
}

// herr calibration: every routed activation row (gate + down; up shares gate's
// input) is appended to a per-thread file, so the offline quantizer can build
// the per-expert diagonal Hessian H(e)_j = mean over routed tokens of x_j^2.
static _Atomic int g_c1_herr_state = 0; // 0 unknown, 1 on, -1 off
static char g_c1_herr_dir[512];
static FILE * g_c1_herr_fp[128];

static void c1_herr_init(void) {
    if (atomic_load_explicit(&g_c1_herr_state, memory_order_acquire) != 0) return;
    const char * d = getenv("GGML_C1_HERR_DUMP");
    if (d && *d) {
        snprintf(g_c1_herr_dir, sizeof(g_c1_herr_dir), "%s", d);
        atomic_store_explicit(&g_c1_herr_state, 1, memory_order_release);
    } else {
        atomic_store_explicit(&g_c1_herr_state, -1, memory_order_release);
    }
}

static int c1_herr_wanted(const char * name) {
    if (!name || strncmp(name, "blk.", 4) != 0) return 0;
    return strstr(name, "ffn_gate_exps") != NULL || strstr(name, "ffn_down_exps") != NULL;
}

static void c1_herr_dump(const char * name, int64_t expert, const void * act,
                         int64_t ne00, enum ggml_type act_type, int ith) {
    if (!act || ne00 <= 0 || ne00 > 16384) return;
    const uint32_t layer = (uint32_t) atoi(name + 4);
    const uint32_t proj = strstr(name, "ffn_down_exps") ? 1u : 0u;
    const int ti = ith < 128 ? ith : 127;
    FILE * fp = g_c1_herr_fp[ti];
    if (!fp) {
        char path[700];
        snprintf(path, sizeof(path), "%s/rows_%03d.bin", g_c1_herr_dir, ti);
        fp = fopen(path, "wb");
        if (!fp) return;
        g_c1_herr_fp[ti] = fp;
    }
    float * tmp = (float *) malloc((size_t) ne00 * sizeof(float));
    if (!tmp) return;
    if (act_type == GGML_TYPE_F32) {
        memcpy(tmp, act, (size_t) ne00 * sizeof(float));
    } else if (act_type == GGML_TYPE_Q8_0) {
        dequantize_row_q8_0((const block_q8_0 *) act, tmp, ne00);
    } else if (act_type == GGML_TYPE_Q8_K) {
        dequantize_row_q8_K((const block_q8_K *) act, tmp, ne00);
    } else {
        free(tmp);
        return;
    }
    const uint32_t hdr[4] = { layer, proj, (uint32_t) expert, (uint32_t) ne00 };
    fwrite(hdr, 4, 4, fp);
    fwrite(tmp, sizeof(float), (size_t) ne00, fp);
    fflush(fp);
    free(tmp);
}

static void c1_env_init(void) {
    if (atomic_load_explicit(&g_c1_env_state, memory_order_acquire) == 1) return;
    c1_herr_init();
    const char * enable = getenv("GGML_C1_MOE");
    const char * types = getenv("GGML_C1_TYPES");
    // Default ON when AVX2+FMA are present at runtime; opt out via GGML_C1_MOE=0.
    const int hw_avx2 =
#if defined(__x86_64__) && defined(__GNUC__)
        (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) ? 1 : 0;
#else
        0;
#endif
    g_c1_env_enabled = (enable ? (strcmp(enable, "0") != 0) : hw_avx2) ? 1 : 0;
    if (types && types[0]) {
        snprintf(g_c1_env_types, sizeof(g_c1_env_types), "%s", types);
        g_c1_env_types_set = 1;
    }
    g_c1_env_selfcheck = getenv("GGML_C1_SELFCHECK") ? 1 : 0;
    const char * mr = getenv("GGML_C1_MR");
    g_c1_env_mr = (mr ? (strcmp(mr, "0") != 0) : 1) ? 1 : 0;
    const char * mmr = getenv("GGML_C1_MIXED_MR");
    g_c1_env_mixed_mr = (mmr && strcmp(mmr, "0") == 0) ? 0 : 1;
    const char * mmw = getenv("GGML_C1_MIXED_MR_W");
    g_c1_env_mixed_mr_w = mmw ? atoi(mmw) : 2;
    if (g_c1_env_mixed_mr_w < 1) g_c1_env_mixed_mr_w = 1;
    if (g_c1_env_mixed_mr_w > C1_MIXED_MR_MAX) g_c1_env_mixed_mr_w = C1_MIXED_MR_MAX;
    const char * mx4 = getenv("GGML_C1_MXFP4V4");
    g_c1_env_mx4 = (mx4 && strcmp(mx4, "1") == 0) ? 1 : 0;
    if (g_c1_env_mx4) {
        fprintf(stderr, "C1_MXFP4V4: on (4-block AVX2 mxfp4 x q8_0 row dot on ggml-cpu threads)\n");
    }
    const char * dbg = getenv("GGML_C1_DEBUG");
    g_c1_env_debug = (dbg && strcmp(dbg, "1") == 0) ? 1 : 0;
    const char * dbgc = getenv("GGML_C1_DEBUG_CALLS");
    g_c1_env_debug_calls = (dbgc && strcmp(dbgc, "1") == 0) ? 1 : 0;
    const char * askip = getenv("GGML_C1_ARENA_SKIP");
    // 3 = skip both (value "1"), 1 = skip mbind only ("mbind"), 2 = skip madvise only ("madvise").
    g_c1_env_arena_skip = 0;
    if (askip) {
        if (strcmp(askip, "1") == 0) g_c1_env_arena_skip = 3;
        else if (strcmp(askip, "mbind") == 0) g_c1_env_arena_skip = 1;
        else if (strcmp(askip, "madvise") == 0) g_c1_env_arena_skip = 2;
    }
    g_c1_env_timing = getenv("GGML_C1_TIMING") ? 1 : 0;
    if (g_c1_env_timing && atomic_exchange_explicit(&g_c1_timing_armed, 1, memory_order_acq_rel) == 0) {
        atexit(c1_units_dump);
    }
    atomic_store_explicit(&g_c1_env_state, 1, memory_order_release);
}

bool ggml_c1_moe_requested(void) {
    c1_env_init();
    return g_c1_env_enabled != 0;
}

__attribute__((destructor))
static void c1_dispatch_assert_report(void) {
    const char * on = getenv("GGML_DISPATCH_ASSERT");
    if (!on || strcmp(on, "1") != 0) {
        return;
    }
    static _Atomic int reported = 0;
    if (atomic_exchange_explicit(&reported, 1, memory_order_relaxed)) {
        return;
    }
    const unsigned long long custom =
        (unsigned long long) atomic_load_explicit(&g_custom_dispatches, memory_order_relaxed);
    const unsigned long long fallback =
        (unsigned long long) atomic_load_explicit(&g_generic_fallbacks, memory_order_relaxed);
    fprintf(stderr, "DISPATCH_ASSERT custom_op_dispatches=%llu generic_fallback_dispatches=%llu\n",
            custom, fallback);
    fflush(stderr);
}

static bool c1_moe_reject(const struct ggml_tensor * dst, const char * reason) {
    c1_env_init();
    if (g_c1_env_debug && dst) {
        const struct ggml_tensor * src0 = dst->src[0];
        const struct ggml_tensor * ids = dst->src[2];
        fprintf(stderr, "C1_REJECT: name=%s type=%s M=%lld reason=%s\n",
                src0 ? src0->name : "(null)", src0 ? ggml_type_name(src0->type) : "(null)",
                ids ? (long long) ids->ne[1] : -1LL, reason);
    }
    return false;
}

bool ggml_c1_moe_can_forward(const struct ggml_tensor * dst) {
#if !GGML_C1_MOE_AVX2
    (void) dst;
    return false;
#else
    c1_env_init();
    if (!g_c1_env_enabled || !dst) {
        return false;
    }
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const struct ggml_tensor * ids  = dst->src[2];
    if (!src0 || !src1 || !ids || dst->type != GGML_TYPE_F32) {
        return c1_moe_reject(dst, "null_src_or_dst_not_f32");
    }
    // OG-3.3: a routed-expert tensor served from the mixed-width sidecar. All
    // listed codecs take Q8_K activations (ggml_c1_moe_mixed_dot_type), any M.
    const struct c1_mixed_tensor * mxt_forward = c1_mixed_lookup(src0->name);
    if (mxt_forward != NULL) {
        if (mxt_forward->ne00 != src0->ne[0] || mxt_forward->ne01 != src0->ne[1] ||
            mxt_forward->n_experts != src0->ne[2]) {
            return c1_moe_reject(dst, "mixed_shape_mismatch");
        }
        if (src0->ne[0] != src1->ne[0] || src0->ne[0] % QK_K != 0) {
            return c1_moe_reject(dst, "mixed_inner_dim_or_K_alignment");
        }
        return true;
    }
    // OG-FITQ-2: full-model or sparse FITQ 2.0 sidecar packs (GGML_C1_FITQ2_DIR).
    // Bound experts read FP32 src1 directly; unbound experts (sparse sidecar) fall
    // through to OG33MIX1 or base GGUF vec_dot on the same C1 lane, any M.
    if (src1->type == GGML_TYPE_F32 &&
        ggml_c1_fitq2_has_any_expert(src0->name, src0->ne[0], src0->ne[1], src0->ne[2])) {
        if (src0->ne[0] != src1->ne[0] || src0->ne[2] > C1_MAX_EXPERTS) {
            return c1_moe_reject(dst, "fitq2_inner_dim_or_experts");
        }
        return true;
    }
    const struct ggml_type_traits_cpu * traits = ggml_get_type_traits_cpu(src0->type);
    if (!ggml_is_quantized(src0->type) || !traits || !traits->vec_dot) {
        return c1_moe_reject(dst, "unsupported_weight_type");
    }
    if (g_c1_env_types_set && strstr(g_c1_env_types, ggml_type_name(src0->type)) == NULL) {
        return c1_moe_reject(dst, "type_filtered");
    }
    const enum ggml_type vec_dot_type = traits->vec_dot_type;
    if (vec_dot_type != GGML_TYPE_Q8_0 && vec_dot_type != GGML_TYPE_Q8_K && vec_dot_type != GGML_TYPE_Q8_1) {
        return c1_moe_reject(dst, "vec_dot_not_expected");
    }
    // Decode and speculative verify (MTP/DFlash/DSpark/Tundra-Suffix) take M <= 32.
    // E7: the MXFP4 multi-row microkernel (GGML_C1_MR=1) takes a prompt chunk up to 32768 rows.
    const int64_t max_m = (src0->type == GGML_TYPE_MXFP4 && g_c1_env_mr) ? 32768 : 32;
    if (ids->ne[1] < 1 || ids->ne[1] > max_m || ids->ne[0] < 1 || src0->ne[2] < 1) {
        return c1_moe_reject(dst, "shape_M_or_expert_count");
    }
    if (src0->ne[2] > C1_MAX_EXPERTS) {
        return c1_moe_reject(dst, "too_many_experts");
    }
    const int64_t k_block = ggml_blck_size(src0->type);
    if (k_block <= 0 || src0->ne[0] != src1->ne[0] || src0->ne[0] % k_block != 0) {
        return c1_moe_reject(dst, "inner_dim_or_K_alignment");
    }
    if (src0->extra != NULL) {
        return c1_moe_reject(dst, "repacked_tensor");
    }
    if (src0->nb[0] != ggml_type_size(src0->type) ||
        src0->nb[1] != ggml_row_size(src0->type, src0->ne[0])) {
        return c1_moe_reject(dst, "noncanonical_weight_layout");
    }
    if (src1->type == vec_dot_type && !ggml_is_contiguous(src1)) {
        return c1_moe_reject(dst, "noncontiguous_q8_activation");
    }
    return true;
#endif
}

// True when the C1 lane must be allowed to take an expert row group with
// >= 8 rows. Stock ggml tiles Q4_K/Q5_K/Q6_K for >= 8 rows (different
// rounding) so C1 stays off there; stock MXFP4 has no tiled kernel (it is
// per-row vec_dot for every row count), so the MXFP4 multi-row lane may take
// the whole prompt chunk.
bool ggml_c1_moe_takes_tiled_rows(const struct ggml_tensor * dst) {
#if !GGML_C1_MOE_AVX2
    (void) dst;
    return false;
#else
    c1_env_init();
    if (!dst || dst->op != GGML_OP_MUL_MAT_ID) return false;
    const struct ggml_tensor * src0 = dst->src[0];
    if (src0 && ggml_c1_fitq2_has_any_expert(src0->name, src0->ne[0], src0->ne[1], src0->ne[2])) {
        return true;
    }
    if (!g_c1_env_mr) return false;
    return src0 && src0->type == GGML_TYPE_MXFP4;
#endif
}

#if GGML_C1_MOE_AVX2

static inline float c1_hsum_float_8(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

static inline __m256i c1_mul_add_epi8(const __m256i x, const __m256i y) {
    const __m256i ax = _mm256_sign_epi8(x, x);
    const __m256i sy = _mm256_sign_epi8(y, x);
    return _mm256_maddubs_epi16(ax, sy);
}

static inline __m256i c1_mxfp4_decode(const block_mxfp4 * b, __m128i values128, __m128i m4b) {
    const __m128i q4bits = _mm_loadu_si128((const __m128i *) b->qs);
    return _mm256_set_m128i(
        _mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits, 4), m4b)),
        _mm_shuffle_epi8(values128, _mm_and_si128(q4bits, m4b)));
}

// C1v4 4-block gather row dot for MXFP4 weights x a Q8_0 activation row. Four
// blocks in flight with four independent float accumulators, one hsum per row:
// the stock ggml_vec_dot_mxfp4_q8_0 unrolls two blocks on two accumulators.
// Same per-block integer dot and per-block scale as the stock formula; only the
// float accumulation order differs.
static float c1_mxfp4_row_dot4(const uint8_t * wrow, const uint8_t * yrow, int64_t nb) {
    const block_mxfp4 * x = (const block_mxfp4 *) wrow;
    const block_q8_0 * y = (const block_q8_0 *) yrow;
    const __m128i values128 = _mm_loadu_si128((const __m128i *) kvalues_fp4);
    const __m128i m4b = _mm_set1_epi8(0x0f);
    const __m256i mone = _mm256_set1_epi16(1);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    int64_t ib = 0;
    for (; ib + 3 < nb; ib += 4) {
        const block_mxfp4 * b0 = &x[ib + 0];
        const block_mxfp4 * b1 = &x[ib + 1];
        const block_mxfp4 * b2 = &x[ib + 2];
        const block_mxfp4 * b3 = &x[ib + 3];
        const block_q8_0 * y0 = &y[ib + 0];
        const block_q8_0 * y1 = &y[ib + 1];
        const block_q8_0 * y2 = &y[ib + 2];
        const block_q8_0 * y3 = &y[ib + 3];
        const __m256i q4_0 = c1_mxfp4_decode(b0, values128, m4b);
        const __m256i q4_1 = c1_mxfp4_decode(b1, values128, m4b);
        const __m256i q4_2 = c1_mxfp4_decode(b2, values128, m4b);
        const __m256i q4_3 = c1_mxfp4_decode(b3, values128, m4b);
        const __m256i q8_0v = _mm256_loadu_si256((const __m256i *) y0->qs);
        const __m256i q8_1v = _mm256_loadu_si256((const __m256i *) y1->qs);
        const __m256i q8_2v = _mm256_loadu_si256((const __m256i *) y2->qs);
        const __m256i q8_3v = _mm256_loadu_si256((const __m256i *) y3->qs);
        const __m256 s0 = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(y0->d)*GGML_CPU_E8M0_TO_FP32_HALF(b0->e));
        const __m256 s1 = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(y1->d)*GGML_CPU_E8M0_TO_FP32_HALF(b1->e));
        const __m256 s2 = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(y2->d)*GGML_CPU_E8M0_TO_FP32_HALF(b2->e));
        const __m256 s3 = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(y3->d)*GGML_CPU_E8M0_TO_FP32_HALF(b3->e));
        acc0 = _mm256_fmadd_ps(s0, _mm256_cvtepi32_ps(_mm256_madd_epi16(c1_mul_add_epi8(q4_0, q8_0v), mone)), acc0);
        acc1 = _mm256_fmadd_ps(s1, _mm256_cvtepi32_ps(_mm256_madd_epi16(c1_mul_add_epi8(q4_1, q8_1v), mone)), acc1);
        acc2 = _mm256_fmadd_ps(s2, _mm256_cvtepi32_ps(_mm256_madd_epi16(c1_mul_add_epi8(q4_2, q8_2v), mone)), acc2);
        acc3 = _mm256_fmadd_ps(s3, _mm256_cvtepi32_ps(_mm256_madd_epi16(c1_mul_add_epi8(q4_3, q8_3v), mone)), acc3);
    }
    for (; ib < nb; ++ib) {
        const __m256i q4 = c1_mxfp4_decode(&x[ib], values128, m4b);
        const __m256i q8 = _mm256_loadu_si256((const __m256i *) y[ib].qs);
        const __m256 sc = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(y[ib].d)*GGML_CPU_E8M0_TO_FP32_HALF(x[ib].e));
        acc0 = _mm256_fmadd_ps(sc, _mm256_cvtepi32_ps(_mm256_madd_epi16(c1_mul_add_epi8(q4, q8), mone)), acc0);
    }
    return c1_hsum_float_8(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
}

// ---- OG-4.2: 4-block multi-row AVX2 gather-dot for OG33MIX1 ----
// Mixed routed experts were served by one stock ggml_vec_dot_<type>_q8_K call
// per output row: one accumulator chain, so the IQ2_XXS/IQ3_XXS scalar grid
// and sign gathers stall with nothing to overlap (82.7 ms/token on DS-1214
// cold-DDR4 decode against a 22.5 ms bandwidth floor). These kernels keep the
// exact stock integer math but run four 256-weight blocks in flight on four
// independent accumulators (the C1v4 MXFP4 shape) and MR=1..4 weight rows per
// call over one shared Q8_K activation row. The four-way block partition is
// the only change to accumulation order, exactly as in c1_mxfp4_row_dot4.
// The sign table is ggml's keven_signs_q2xs (MIT, ggml authors); the grid
// tables come from ggml-common.h in this TU.
static const int8_t c1_even_signs_q2xs[1024] = {
     1,  1,  1,  1,  1,  1,  1,  1, -1,  1,  1,  1,  1,  1,  1, -1,  1, -1,  1,  1,  1,  1,  1, -1, -1, -1,  1,  1,  1,  1,  1,  1,
     1,  1, -1,  1,  1,  1,  1, -1, -1,  1, -1,  1,  1,  1,  1,  1,  1, -1, -1,  1,  1,  1,  1,  1, -1, -1, -1,  1,  1,  1,  1, -1,
     1,  1,  1, -1,  1,  1,  1, -1, -1,  1,  1, -1,  1,  1,  1,  1,  1, -1,  1, -1,  1,  1,  1,  1, -1, -1,  1, -1,  1,  1,  1, -1,
     1,  1, -1, -1,  1,  1,  1,  1, -1,  1, -1, -1,  1,  1,  1, -1,  1, -1, -1, -1,  1,  1,  1, -1, -1, -1, -1, -1,  1,  1,  1,  1,
     1,  1,  1,  1, -1,  1,  1, -1, -1,  1,  1,  1, -1,  1,  1,  1,  1, -1,  1,  1, -1,  1,  1,  1, -1, -1,  1,  1, -1,  1,  1, -1,
     1,  1, -1,  1, -1,  1,  1,  1, -1,  1, -1,  1, -1,  1,  1, -1,  1, -1, -1,  1, -1,  1,  1, -1, -1, -1, -1,  1, -1,  1,  1,  1,
     1,  1,  1, -1, -1,  1,  1,  1, -1,  1,  1, -1, -1,  1,  1, -1,  1, -1,  1, -1, -1,  1,  1, -1, -1, -1,  1, -1, -1,  1,  1,  1,
     1,  1, -1, -1, -1,  1,  1, -1, -1,  1, -1, -1, -1,  1,  1,  1,  1, -1, -1, -1, -1,  1,  1,  1, -1, -1, -1, -1, -1,  1,  1, -1,
     1,  1,  1,  1,  1, -1,  1, -1, -1,  1,  1,  1,  1, -1,  1,  1,  1, -1,  1,  1,  1, -1,  1,  1, -1, -1,  1,  1,  1, -1,  1, -1,
     1,  1, -1,  1,  1, -1,  1,  1, -1,  1, -1,  1,  1, -1,  1, -1,  1, -1, -1,  1,  1, -1,  1, -1, -1, -1, -1,  1,  1, -1,  1,  1,
     1,  1,  1, -1,  1, -1,  1,  1, -1,  1,  1, -1,  1, -1,  1, -1,  1, -1,  1, -1,  1, -1,  1, -1, -1, -1,  1, -1,  1, -1,  1,  1,
     1,  1, -1, -1,  1, -1,  1, -1, -1,  1, -1, -1,  1, -1,  1,  1,  1, -1, -1, -1,  1, -1,  1,  1, -1, -1, -1, -1,  1, -1,  1, -1,
     1,  1,  1,  1, -1, -1,  1,  1, -1,  1,  1,  1, -1, -1,  1, -1,  1, -1,  1,  1, -1, -1,  1, -1, -1, -1,  1,  1, -1, -1,  1,  1,
     1,  1, -1,  1, -1, -1,  1, -1, -1,  1, -1,  1, -1, -1,  1,  1,  1, -1, -1,  1, -1, -1,  1,  1, -1, -1, -1,  1, -1, -1,  1, -1,
     1,  1,  1, -1, -1, -1,  1, -1, -1,  1,  1, -1, -1, -1,  1,  1,  1, -1,  1, -1, -1, -1,  1,  1, -1, -1,  1, -1, -1, -1,  1, -1,
     1,  1, -1, -1, -1, -1,  1,  1, -1,  1, -1, -1, -1, -1,  1, -1,  1, -1, -1, -1, -1, -1,  1, -1, -1, -1, -1, -1, -1, -1,  1,  1,
     1,  1,  1,  1,  1,  1, -1, -1, -1,  1,  1,  1,  1,  1, -1,  1,  1, -1,  1,  1,  1,  1, -1,  1, -1, -1,  1,  1,  1,  1, -1, -1,
     1,  1, -1,  1,  1,  1, -1,  1, -1,  1, -1,  1,  1,  1, -1, -1,  1, -1, -1,  1,  1,  1, -1, -1, -1, -1, -1,  1,  1,  1, -1,  1,
     1,  1,  1, -1,  1,  1, -1,  1, -1,  1,  1, -1,  1,  1, -1, -1,  1, -1,  1, -1,  1,  1, -1, -1, -1, -1,  1, -1,  1,  1, -1,  1,
     1,  1, -1, -1,  1,  1, -1, -1, -1,  1, -1, -1,  1,  1, -1,  1,  1, -1, -1, -1,  1,  1, -1,  1, -1, -1, -1, -1,  1,  1, -1, -1,
     1,  1,  1,  1, -1,  1, -1,  1, -1,  1,  1,  1, -1,  1, -1, -1,  1, -1,  1,  1, -1,  1, -1, -1, -1, -1,  1,  1, -1,  1, -1,  1,
     1,  1, -1,  1, -1,  1, -1, -1, -1,  1, -1,  1, -1,  1, -1,  1,  1, -1, -1,  1, -1,  1, -1,  1, -1, -1, -1,  1, -1,  1, -1, -1,
     1,  1,  1, -1, -1,  1, -1, -1, -1,  1,  1, -1, -1,  1, -1,  1,  1, -1,  1, -1, -1,  1, -1,  1, -1, -1,  1, -1, -1,  1, -1, -1,
     1,  1, -1, -1, -1,  1, -1,  1, -1,  1, -1, -1, -1,  1, -1, -1,  1, -1, -1, -1, -1,  1, -1, -1, -1, -1, -1, -1, -1,  1, -1,  1,
     1,  1,  1,  1,  1, -1, -1,  1, -1,  1,  1,  1,  1, -1, -1, -1,  1, -1,  1,  1,  1, -1, -1, -1, -1, -1,  1,  1,  1, -1, -1,  1,
     1,  1, -1,  1,  1, -1, -1, -1, -1,  1, -1,  1,  1, -1, -1,  1,  1, -1, -1,  1,  1, -1, -1,  1, -1, -1, -1,  1,  1, -1, -1, -1,
     1,  1,  1, -1,  1, -1, -1, -1, -1,  1,  1, -1,  1, -1, -1,  1,  1, -1,  1, -1,  1, -1, -1,  1, -1, -1,  1, -1,  1, -1, -1, -1,
     1,  1, -1, -1,  1, -1, -1,  1, -1,  1, -1, -1,  1, -1, -1, -1,  1, -1, -1, -1,  1, -1, -1, -1, -1, -1, -1, -1,  1, -1, -1,  1,
     1,  1,  1,  1, -1, -1, -1, -1, -1,  1,  1,  1, -1, -1, -1,  1,  1, -1,  1,  1, -1, -1, -1,  1, -1, -1,  1,  1, -1, -1, -1, -1,
     1,  1, -1,  1, -1, -1, -1,  1, -1,  1, -1,  1, -1, -1, -1, -1,  1, -1, -1,  1, -1, -1, -1, -1, -1, -1, -1,  1, -1, -1, -1,  1,
     1,  1,  1, -1, -1, -1, -1,  1, -1,  1,  1, -1, -1, -1, -1, -1,  1, -1,  1, -1, -1, -1, -1, -1, -1, -1,  1, -1, -1, -1, -1,  1,
     1,  1, -1, -1, -1, -1, -1, -1, -1,  1, -1, -1, -1, -1, -1,  1,  1, -1, -1, -1, -1, -1, -1,  1, -1, -1, -1, -1, -1, -1, -1, -1,
};

#define C1_MIXED_MR_MAX 4

static inline void c1_iq2_xxs_block_acc(const block_iq2_xxs * GGML_RESTRICT x,
                                        const block_q8_K * GGML_RESTRICT y,
                                        __m256 * GGML_RESTRICT acc) {
    const uint64_t * GGML_RESTRICT signs64 = (const uint64_t *) c1_even_signs_q2xs;
    const float d = GGML_CPU_FP16_TO_FP32(x->d) * y->d;
    const uint16_t * GGML_RESTRICT q2 = x->qs;
    const int8_t * GGML_RESTRICT q8 = y->qs;
    uint32_t aux32[4];
    const uint8_t * aux8 = (const uint8_t *) aux32;
    __m256i sumi1 = _mm256_setzero_si256();
    __m256i sumi2 = _mm256_setzero_si256();
    for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
        const __m256i q8_1 = _mm256_loadu_si256((const __m256i *) q8); q8 += 32;
        const __m256i q8_2 = _mm256_loadu_si256((const __m256i *) q8); q8 += 32;
        memcpy(aux32, q2, 4*sizeof(uint32_t)); q2 += 8;
        const __m256i q2_1 = _mm256_set_epi64x(iq2xxs_grid[aux8[ 3]], iq2xxs_grid[aux8[ 2]],
                                               iq2xxs_grid[aux8[ 1]], iq2xxs_grid[aux8[ 0]]);
        const __m256i q2_2 = _mm256_set_epi64x(iq2xxs_grid[aux8[11]], iq2xxs_grid[aux8[10]],
                                               iq2xxs_grid[aux8[ 9]], iq2xxs_grid[aux8[ 8]]);
        const __m256i s2_1 = _mm256_set_epi64x(signs64[(aux32[1] >> 21) & 127], signs64[(aux32[1] >> 14) & 127],
                                               signs64[(aux32[1] >>  7) & 127], signs64[(aux32[1] >>  0) & 127]);
        const __m256i s2_2 = _mm256_set_epi64x(signs64[(aux32[3] >> 21) & 127], signs64[(aux32[3] >> 14) & 127],
                                               signs64[(aux32[3] >>  7) & 127], signs64[(aux32[3] >>  0) & 127]);
        const __m256i q8s_1 = _mm256_sign_epi8(q8_1, s2_1);
        const __m256i q8s_2 = _mm256_sign_epi8(q8_2, s2_2);
        const __m256i dot1  = _mm256_maddubs_epi16(q2_1, q8s_1);
        const __m256i dot2  = _mm256_maddubs_epi16(q2_2, q8s_2);
        const uint16_t ls1 = aux32[1] >> 28;
        const uint16_t ls2 = aux32[3] >> 28;
        const __m256i p1 = _mm256_madd_epi16(dot1, _mm256_set1_epi16(2*ls1 + 1));
        const __m256i p2 = _mm256_madd_epi16(dot2, _mm256_set1_epi16(2*ls2 + 1));
        sumi1 = _mm256_add_epi32(sumi1, p1);
        sumi2 = _mm256_add_epi32(sumi2, p2);
    }
    *acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), *acc);
}

static inline void c1_iq3_xxs_block_acc(const block_iq3_xxs * GGML_RESTRICT x,
                                        const block_q8_K * GGML_RESTRICT y,
                                        __m256 * GGML_RESTRICT acc) {
    const uint64_t * GGML_RESTRICT signs64 = (const uint64_t *) c1_even_signs_q2xs;
    const float d = GGML_CPU_FP16_TO_FP32(x->d) * y->d;
    const uint8_t * GGML_RESTRICT q3 = x->qs;
    const uint8_t * GGML_RESTRICT gas = x->qs + QK_K/4;
    const int8_t * GGML_RESTRICT q8 = y->qs;
    uint32_t aux32[2];
    __m256i sumi1 = _mm256_setzero_si256();
    __m256i sumi2 = _mm256_setzero_si256();
    for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
        const __m256i q8_1 = _mm256_loadu_si256((const __m256i *) q8); q8 += 32;
        const __m256i q8_2 = _mm256_loadu_si256((const __m256i *) q8); q8 += 32;
        const __m256i q2_1 = _mm256_set_epi32(iq3xxs_grid[q3[7]], iq3xxs_grid[q3[6]], iq3xxs_grid[q3[5]], iq3xxs_grid[q3[4]],
                                              iq3xxs_grid[q3[3]], iq3xxs_grid[q3[2]], iq3xxs_grid[q3[1]], iq3xxs_grid[q3[0]]);
        q3 += 8;
        const __m256i q2_2 = _mm256_set_epi32(iq3xxs_grid[q3[7]], iq3xxs_grid[q3[6]], iq3xxs_grid[q3[5]], iq3xxs_grid[q3[4]],
                                              iq3xxs_grid[q3[3]], iq3xxs_grid[q3[2]], iq3xxs_grid[q3[1]], iq3xxs_grid[q3[0]]);
        q3 += 8;
        memcpy(aux32, gas, 8); gas += 8;
        const __m256i s2_1 = _mm256_set_epi64x(signs64[(aux32[0] >> 21) & 127], signs64[(aux32[0] >> 14) & 127],
                                               signs64[(aux32[0] >>  7) & 127], signs64[(aux32[0] >>  0) & 127]);
        const __m256i s2_2 = _mm256_set_epi64x(signs64[(aux32[1] >> 21) & 127], signs64[(aux32[1] >> 14) & 127],
                                               signs64[(aux32[1] >>  7) & 127], signs64[(aux32[1] >>  0) & 127]);
        const __m256i q8s_1 = _mm256_sign_epi8(q8_1, s2_1);
        const __m256i q8s_2 = _mm256_sign_epi8(q8_2, s2_2);
        const __m256i dot1  = _mm256_maddubs_epi16(q2_1, q8s_1);
        const __m256i dot2  = _mm256_maddubs_epi16(q2_2, q8s_2);
        const uint16_t ls1 = aux32[0] >> 28;
        const uint16_t ls2 = aux32[1] >> 28;
        const __m256i p1 = _mm256_madd_epi16(dot1, _mm256_set1_epi16(2*ls1 + 1));
        const __m256i p2 = _mm256_madd_epi16(dot2, _mm256_set1_epi16(2*ls2 + 1));
        sumi1 = _mm256_add_epi32(sumi1, p1);
        sumi2 = _mm256_add_epi32(sumi2, p2);
    }
    *acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), *acc);
}

static inline __m256i c1_get_scale_shuffle_k4(int i) {
    static const uint8_t k_shuffle[256] = {
         0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
         2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
         4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
         6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
         8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
        10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
        12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,
        14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15
    };
    return _mm256_loadu_si256((const __m256i*)k_shuffle + i);
}

static inline void c1_q4_K_block_acc(const block_q4_K * GGML_RESTRICT x,
                                     const block_q8_K * GGML_RESTRICT y,
                                     __m256 * GGML_RESTRICT acc, __m128 * GGML_RESTRICT acc_m) {
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;
    const __m256i m4 = _mm256_set1_epi8(0xF);
    const float d = y->d * GGML_CPU_FP16_TO_FP32(x->d);
    const float dmin = -y->d * GGML_CPU_FP16_TO_FP32(x->dmin);
    uint32_t utmp[4];
    memcpy(utmp, x->scales, 12);
    utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
    const uint32_t uaux = utmp[1] & kmask1;
    utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
    utmp[2] = uaux;
    utmp[0] &= kmask1;
    const uint8_t * GGML_RESTRICT q4 = x->qs;
    const int8_t * GGML_RESTRICT q8 = y->qs;
    const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(utmp[3], utmp[2], utmp[1], utmp[0]));
    const __m256i q8sums = _mm256_loadu_si256((const __m256i *) y->bsums);
    const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
    const __m128i prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
    *acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), *acc_m);
    const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
    const __m256i scales = _mm256_set_m128i(sc128, sc128);
    __m256i sumi = _mm256_setzero_si256();
    for (int j = 0; j < QK_K/64; ++j) {
        const __m256i scale_l = _mm256_shuffle_epi8(scales, c1_get_scale_shuffle_k4(2*j + 0));
        const __m256i scale_h = _mm256_shuffle_epi8(scales, c1_get_scale_shuffle_k4(2*j + 1));
        const __m256i q4bits = _mm256_loadu_si256((const __m256i *) q4); q4 += 32;
        const __m256i q4l = _mm256_and_si256(q4bits, m4);
        const __m256i q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);
        const __m256i q8l = _mm256_loadu_si256((const __m256i *) q8); q8 += 32;
        __m256i p16l = _mm256_maddubs_epi16(q4l, q8l);
        p16l = _mm256_madd_epi16(scale_l, p16l);
        const __m256i q8h = _mm256_loadu_si256((const __m256i *) q8); q8 += 32;
        __m256i p16h = _mm256_maddubs_epi16(q4h, q8h);
        p16h = _mm256_madd_epi16(scale_h, p16h);
        sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16l, p16h));
    }
    *acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), *acc);
}

static inline float c1_hsum_float_4(__m128 x) {
    x = _mm_add_ps(x, _mm_movehl_ps(x, x));
    x = _mm_add_ss(x, _mm_movehdup_ps(x));
    return _mm_cvtss_f32(x);
}

// One weight row, four 256-weight blocks in flight on four accumulators.
static float c1_iq2_xxs_row_dot4(const uint8_t * wrow, const uint8_t * yrow, int64_t nb) {
    const block_iq2_xxs * x = (const block_iq2_xxs *) wrow;
    const block_q8_K * y = (const block_q8_K *) yrow;
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    int64_t ib = 0;
    for (; ib + 3 < nb; ib += 4) {
        c1_iq2_xxs_block_acc(&x[ib + 0], &y[ib + 0], &a0);
        c1_iq2_xxs_block_acc(&x[ib + 1], &y[ib + 1], &a1);
        c1_iq2_xxs_block_acc(&x[ib + 2], &y[ib + 2], &a2);
        c1_iq2_xxs_block_acc(&x[ib + 3], &y[ib + 3], &a3);
    }
    for (; ib < nb; ++ib) c1_iq2_xxs_block_acc(&x[ib], &y[ib], &a0);
    return 0.125f * c1_hsum_float_8(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
}

static float c1_iq3_xxs_row_dot4(const uint8_t * wrow, const uint8_t * yrow, int64_t nb) {
    const block_iq3_xxs * x = (const block_iq3_xxs *) wrow;
    const block_q8_K * y = (const block_q8_K *) yrow;
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    int64_t ib = 0;
    for (; ib + 3 < nb; ib += 4) {
        c1_iq3_xxs_block_acc(&x[ib + 0], &y[ib + 0], &a0);
        c1_iq3_xxs_block_acc(&x[ib + 1], &y[ib + 1], &a1);
        c1_iq3_xxs_block_acc(&x[ib + 2], &y[ib + 2], &a2);
        c1_iq3_xxs_block_acc(&x[ib + 3], &y[ib + 3], &a3);
    }
    for (; ib < nb; ++ib) c1_iq3_xxs_block_acc(&x[ib], &y[ib], &a0);
    return 0.25f * c1_hsum_float_8(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
}

static float c1_q4_K_row_dot4(const uint8_t * wrow, const uint8_t * yrow, int64_t nb) {
    const block_q4_K * x = (const block_q4_K *) wrow;
    const block_q8_K * y = (const block_q8_K *) yrow;
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    __m128 m0 = _mm_setzero_ps(), m1 = _mm_setzero_ps();
    __m128 m2 = _mm_setzero_ps(), m3 = _mm_setzero_ps();
    int64_t ib = 0;
    for (; ib + 3 < nb; ib += 4) {
        c1_q4_K_block_acc(&x[ib + 0], &y[ib + 0], &a0, &m0);
        c1_q4_K_block_acc(&x[ib + 1], &y[ib + 1], &a1, &m1);
        c1_q4_K_block_acc(&x[ib + 2], &y[ib + 2], &a2, &m2);
        c1_q4_K_block_acc(&x[ib + 3], &y[ib + 3], &a3, &m3);
    }
    for (; ib < nb; ++ib) c1_q4_K_block_acc(&x[ib], &y[ib], &a0, &m0);
    const __m256 s = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    const __m128 sm = _mm_add_ps(_mm_add_ps(m0, m1), _mm_add_ps(m2, m3));
    return c1_hsum_float_8(s) + c1_hsum_float_4(sm);
}

static inline void c1_iq1_s_block_acc(const block_iq1_s * GGML_RESTRICT x,
                                      const block_q8_K * GGML_RESTRICT y,
                                      __m256 * GGML_RESTRICT acc,
                                      float * GGML_RESTRICT acc_delta) {
    const int8_t   * GGML_RESTRICT q8 = y->qs;
    const uint8_t  * GGML_RESTRICT qs = x->qs;
    const uint16_t * GGML_RESTRICT qh = x->qh;
    __m256i sumi = _mm256_setzero_si256();
    int sumi1 = 0;
    for (int ib = 0; ib < QK_K/32; ib += 2) {
        const __m256i q1b_1 = _mm256_set_epi64x(iq1s_grid[qs[3] | ((qh[ib+0] >> 1) & 0x700)], iq1s_grid[qs[2] | ((qh[ib+0] << 2) & 0x700)],
                                                iq1s_grid[qs[1] | ((qh[ib+0] << 5) & 0x700)], iq1s_grid[qs[0] | ((qh[ib+0] << 8) & 0x700)]);
        const __m256i q1b_2 = _mm256_set_epi64x(iq1s_grid[qs[7] | ((qh[ib+1] >> 1) & 0x700)], iq1s_grid[qs[6] | ((qh[ib+1] << 2) & 0x700)],
                                                iq1s_grid[qs[5] | ((qh[ib+1] << 5) & 0x700)], iq1s_grid[qs[4] | ((qh[ib+1] << 8) & 0x700)]);
        qs += 8;
        const __m256i q8b_1 = _mm256_loadu_si256((const __m256i *) q8); q8 += 32;
        const __m256i q8b_2 = _mm256_loadu_si256((const __m256i *) q8); q8 += 32;
        const __m256i dot1  = c1_mul_add_epi8(q1b_1, q8b_1);
        const __m256i dot2  = c1_mul_add_epi8(q1b_2, q8b_2);
        const int16_t ls1   = 2*((qh[ib+0] >> 12) & 7) + 1;
        const int16_t ls2   = 2*((qh[ib+1] >> 12) & 7) + 1;
        const __m256i p1    = _mm256_madd_epi16(dot1, _mm256_set1_epi16(ls1));
        const __m256i p2    = _mm256_madd_epi16(dot2, _mm256_set1_epi16(ls2));
        sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p1, p2));
        sumi1 += (y->bsums[2*ib+0] + y->bsums[2*ib+1]) * (qh[ib+0] & 0x8000 ? -1 : 1) * ls1
               + (y->bsums[2*ib+2] + y->bsums[2*ib+3]) * (qh[ib+1] & 0x8000 ? -1 : 1) * ls2;
    }
    const float d = y->d * GGML_CPU_FP16_TO_FP32(x->d);
    *acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), *acc);
    *acc_delta += d * (float) sumi1;
}

static float c1_iq1_s_row_dot4(const uint8_t * wrow, const uint8_t * yrow, int64_t nb) {
    const block_iq1_s * x = (const block_iq1_s *) wrow;
    const block_q8_K * y = (const block_q8_K *) yrow;
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    int64_t ib = 0;
    for (; ib + 3 < nb; ib += 4) {
        c1_iq1_s_block_acc(&x[ib + 0], &y[ib + 0], &a0, &d0);
        c1_iq1_s_block_acc(&x[ib + 1], &y[ib + 1], &a1, &d1);
        c1_iq1_s_block_acc(&x[ib + 2], &y[ib + 2], &a2, &d2);
        c1_iq1_s_block_acc(&x[ib + 3], &y[ib + 3], &a3, &d3);
    }
    for (; ib < nb; ++ib) c1_iq1_s_block_acc(&x[ib], &y[ib], &a0, &d0);
    return c1_hsum_float_8(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)))
         + IQ1S_DELTA * ((d0 + d1) + (d2 + d3));
}

// Multi-token (1 weight row x mr<=8 activation rows) single-DDR4-read GEMM
// for speculative verification & prefill: unpacks each weight block ONCE into
// AVX2 registers and multiplies against all mr Q8_K token activations in L1d.
#define C1_MIXED_TOK_MAX 8

static void c1_iq2_xxs_gemm_1xN(int64_t nb, const uint8_t * wrow,
                                const uint8_t * const * ya, float * out, int mr) {
    const uint64_t * GGML_RESTRICT signs64 = (const uint64_t *) c1_even_signs_q2xs;
    const block_iq2_xxs * GGML_RESTRICT x = (const block_iq2_xxs *) wrow;
    __m256 acc[C1_MIXED_TOK_MAX];
    for (int t = 0; t < mr; ++t) acc[t] = _mm256_setzero_ps();
    for (int64_t ib = 0; ib < nb; ++ib) {
        const float xd = GGML_CPU_FP16_TO_FP32(x[ib].d);
        const uint16_t * GGML_RESTRICT q2 = x[ib].qs;
        uint32_t aux32[4];
        const uint8_t * aux8 = (const uint8_t *) aux32;
        __m256i sumi[C1_MIXED_TOK_MAX];
        for (int t = 0; t < mr; ++t) sumi[t] = _mm256_setzero_si256();
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            memcpy(aux32, q2, 4*sizeof(uint32_t)); q2 += 8;
            const __m256i q2_1 = _mm256_set_epi64x(iq2xxs_grid[aux8[ 3]], iq2xxs_grid[aux8[ 2]],
                                                   iq2xxs_grid[aux8[ 1]], iq2xxs_grid[aux8[ 0]]);
            const __m256i q2_2 = _mm256_set_epi64x(iq2xxs_grid[aux8[11]], iq2xxs_grid[aux8[10]],
                                                   iq2xxs_grid[aux8[ 9]], iq2xxs_grid[aux8[ 8]]);
            const __m256i s2_1 = _mm256_set_epi64x(signs64[(aux32[1] >> 21) & 127], signs64[(aux32[1] >> 14) & 127],
                                                   signs64[(aux32[1] >>  7) & 127], signs64[(aux32[1] >>  0) & 127]);
            const __m256i s2_2 = _mm256_set_epi64x(signs64[(aux32[3] >> 21) & 127], signs64[(aux32[3] >> 14) & 127],
                                                   signs64[(aux32[3] >>  7) & 127], signs64[(aux32[3] >>  0) & 127]);
            const __m256i vls1 = _mm256_set1_epi16((short) (2*(aux32[1] >> 28) + 1));
            const __m256i vls2 = _mm256_set1_epi16((short) (2*(aux32[3] >> 28) + 1));
            const int qoff = 32 * ib32;
            for (int t = 0; t < mr; ++t) {
                const block_q8_K * GGML_RESTRICT yb = (const block_q8_K *) ya[t] + ib;
                const int8_t * GGML_RESTRICT q8 = yb->qs + qoff;
                const __m256i dot1 = _mm256_maddubs_epi16(q2_1, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) q8),        s2_1));
                const __m256i dot2 = _mm256_maddubs_epi16(q2_2, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) (q8 + 32)), s2_2));
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(_mm256_madd_epi16(dot1, vls1), _mm256_madd_epi16(dot2, vls2)));
            }
        }
        for (int t = 0; t < mr; ++t) {
            const float yd = ((const block_q8_K *) ya[t] + ib)->d;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(xd * yd), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
        }
    }
    for (int t = 0; t < mr; ++t) {
        out[t] = 0.125f * c1_hsum_float_8(acc[t]);
    }
}

static void c1_iq3_xxs_gemm_1xN(int64_t nb, const uint8_t * wrow,
                                const uint8_t * const * ya, float * out, int mr) {
    const uint64_t * GGML_RESTRICT signs64 = (const uint64_t *) c1_even_signs_q2xs;
    const block_iq3_xxs * GGML_RESTRICT x = (const block_iq3_xxs *) wrow;
    __m256 acc[C1_MIXED_TOK_MAX];
    for (int t = 0; t < mr; ++t) acc[t] = _mm256_setzero_ps();
    for (int64_t ib = 0; ib < nb; ++ib) {
        const float xd = GGML_CPU_FP16_TO_FP32(x[ib].d);
        const uint8_t * GGML_RESTRICT q3 = x[ib].qs;
        const uint8_t * GGML_RESTRICT gas = x[ib].qs + QK_K/4;
        uint32_t aux32[2];
        __m256i sumi[C1_MIXED_TOK_MAX];
        for (int t = 0; t < mr; ++t) sumi[t] = _mm256_setzero_si256();
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            const __m256i q2_1 = _mm256_set_epi32(iq3xxs_grid[q3[7]], iq3xxs_grid[q3[6]], iq3xxs_grid[q3[5]], iq3xxs_grid[q3[4]],
                                                  iq3xxs_grid[q3[3]], iq3xxs_grid[q3[2]], iq3xxs_grid[q3[1]], iq3xxs_grid[q3[0]]);
            q3 += 8;
            const __m256i q2_2 = _mm256_set_epi32(iq3xxs_grid[q3[7]], iq3xxs_grid[q3[6]], iq3xxs_grid[q3[5]], iq3xxs_grid[q3[4]],
                                                  iq3xxs_grid[q3[3]], iq3xxs_grid[q3[2]], iq3xxs_grid[q3[1]], iq3xxs_grid[q3[0]]);
            q3 += 8;
            memcpy(aux32, gas, 8); gas += 8;
            const __m256i s2_1 = _mm256_set_epi64x(signs64[(aux32[0] >> 21) & 127], signs64[(aux32[0] >> 14) & 127],
                                                   signs64[(aux32[0] >>  7) & 127], signs64[(aux32[0] >>  0) & 127]);
            const __m256i s2_2 = _mm256_set_epi64x(signs64[(aux32[1] >> 21) & 127], signs64[(aux32[1] >> 14) & 127],
                                                   signs64[(aux32[1] >>  7) & 127], signs64[(aux32[1] >>  0) & 127]);
            const __m256i vls1 = _mm256_set1_epi16((short) (2*(aux32[0] >> 28) + 1));
            const __m256i vls2 = _mm256_set1_epi16((short) (2*(aux32[1] >> 28) + 1));
            const int qoff = 32 * ib32;
            for (int t = 0; t < mr; ++t) {
                const block_q8_K * GGML_RESTRICT yb = (const block_q8_K *) ya[t] + ib;
                const int8_t * GGML_RESTRICT q8 = yb->qs + qoff;
                const __m256i dot1 = _mm256_maddubs_epi16(q2_1, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) q8),        s2_1));
                const __m256i dot2 = _mm256_maddubs_epi16(q2_2, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) (q8 + 32)), s2_2));
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(_mm256_madd_epi16(dot1, vls1), _mm256_madd_epi16(dot2, vls2)));
            }
        }
        for (int t = 0; t < mr; ++t) {
            const float yd = ((const block_q8_K *) ya[t] + ib)->d;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(xd * yd), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
        }
    }
    for (int t = 0; t < mr; ++t) {
        out[t] = 0.25f * c1_hsum_float_8(acc[t]);
    }
}

static void c1_iq1_s_gemm_1xN(int64_t nb, const uint8_t * wrow,
                              const uint8_t * const * ya, float * out, int mr) {
    const block_iq1_s * GGML_RESTRICT x = (const block_iq1_s *) wrow;
    __m256 acc[C1_MIXED_TOK_MAX];
    float acc_d[C1_MIXED_TOK_MAX];
    for (int t = 0; t < mr; ++t) {
        acc[t] = _mm256_setzero_ps();
        acc_d[t] = 0.0f;
    }
    for (int64_t ib = 0; ib < nb; ++ib) {
        const float xd = GGML_CPU_FP16_TO_FP32(x[ib].d);
        const uint8_t  * GGML_RESTRICT qs = x[ib].qs;
        const uint16_t * GGML_RESTRICT qh = x[ib].qh;
        __m256i sumi[C1_MIXED_TOK_MAX];
        int sumi1[C1_MIXED_TOK_MAX];
        for (int t = 0; t < mr; ++t) {
            sumi[t] = _mm256_setzero_si256();
            sumi1[t] = 0;
        }
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            const __m256i q1b_1 = _mm256_set_epi64x(iq1s_grid[qs[3] | ((qh[ib32+0] >> 1) & 0x700)], iq1s_grid[qs[2] | ((qh[ib32+0] << 2) & 0x700)],
                                                    iq1s_grid[qs[1] | ((qh[ib32+0] << 5) & 0x700)], iq1s_grid[qs[0] | ((qh[ib32+0] << 8) & 0x700)]);
            const __m256i q1b_2 = _mm256_set_epi64x(iq1s_grid[qs[7] | ((qh[ib32+1] >> 1) & 0x700)], iq1s_grid[qs[6] | ((qh[ib32+1] << 2) & 0x700)],
                                                    iq1s_grid[qs[5] | ((qh[ib32+1] << 5) & 0x700)], iq1s_grid[qs[4] | ((qh[ib32+1] << 8) & 0x700)]);
            qs += 8;
            const __m256i ax1  = _mm256_sign_epi8(q1b_1, q1b_1);
            const __m256i ax2  = _mm256_sign_epi8(q1b_2, q1b_2);
            const int16_t ls1  = 2*((qh[ib32+0] >> 12) & 7) + 1;
            const int16_t ls2  = 2*((qh[ib32+1] >> 12) & 7) + 1;
            const __m256i vls1 = _mm256_set1_epi16(ls1);
            const __m256i vls2 = _mm256_set1_epi16(ls2);
            const int sgn1     = (qh[ib32+0] & 0x8000 ? -1 : 1) * ls1;
            const int sgn2     = (qh[ib32+1] & 0x8000 ? -1 : 1) * ls2;
            const int qoff     = 32 * ib32;
            for (int t = 0; t < mr; ++t) {
                const block_q8_K * GGML_RESTRICT yb = (const block_q8_K *) ya[t] + ib;
                const int8_t * GGML_RESTRICT q8 = yb->qs + qoff;
                const __m256i dot1 = _mm256_maddubs_epi16(ax1, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) q8),        q1b_1));
                const __m256i dot2 = _mm256_maddubs_epi16(ax2, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) (q8 + 32)), q1b_2));
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(_mm256_madd_epi16(dot1, vls1), _mm256_madd_epi16(dot2, vls2)));
                sumi1[t] += (yb->bsums[2*ib32+0] + yb->bsums[2*ib32+1]) * sgn1
                          + (yb->bsums[2*ib32+2] + yb->bsums[2*ib32+3]) * sgn2;
            }
        }
        for (int t = 0; t < mr; ++t) {
            const float d = xd * ((const block_q8_K *) ya[t] + ib)->d;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
            acc_d[t] += d * (float) sumi1[t];
        }
    }
    for (int t = 0; t < mr; ++t) {
        out[t] = c1_hsum_float_8(acc[t]) + IQ1S_DELTA * acc_d[t];
    }
}

static void c1_q4_K_gemm_1xN(int64_t nb, const uint8_t * wrow,
                             const uint8_t * const * ya, float * out, int mr) {
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;
    const __m256i m4 = _mm256_set1_epi8(0xF);
    const block_q4_K * GGML_RESTRICT x = (const block_q4_K *) wrow;
    __m256 acc[C1_MIXED_TOK_MAX];
    __m128 acc_m[C1_MIXED_TOK_MAX];
    for (int t = 0; t < mr; ++t) {
        acc[t] = _mm256_setzero_ps();
        acc_m[t] = _mm_setzero_ps();
    }
    for (int64_t ib = 0; ib < nb; ++ib) {
        const float xd    = GGML_CPU_FP16_TO_FP32(x[ib].d);
        const float xdmin = -GGML_CPU_FP16_TO_FP32(x[ib].dmin);
        uint32_t utmp[4];
        memcpy(utmp, x[ib].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(utmp[3], utmp[2], utmp[1], utmp[0]));
        const __m128i mins128 = _mm256_extracti128_si256(mins_and_scales, 1);
        const __m128i sc128   = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales  = _mm256_set_m128i(sc128, sc128);
        for (int t = 0; t < mr; ++t) {
            const block_q8_K * GGML_RESTRICT yb = (const block_q8_K *) ya[t] + ib;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i *) yb->bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(mins128, q8s);
            acc_m[t] = _mm_fmadd_ps(_mm_set1_ps(xdmin * yb->d), _mm_cvtepi32_ps(prod), acc_m[t]);
        }
        const uint8_t * GGML_RESTRICT q4 = x[ib].qs;
        __m256i sumi[C1_MIXED_TOK_MAX];
        for (int t = 0; t < mr; ++t) sumi[t] = _mm256_setzero_si256();
        for (int j = 0; j < QK_K/64; ++j) {
            const __m256i scale_l = _mm256_shuffle_epi8(scales, c1_get_scale_shuffle_k4(2*j + 0));
            const __m256i scale_h = _mm256_shuffle_epi8(scales, c1_get_scale_shuffle_k4(2*j + 1));
            const __m256i q4bits  = _mm256_loadu_si256((const __m256i *) q4); q4 += 32;
            const __m256i q4l     = _mm256_and_si256(q4bits, m4);
            const __m256i q4h     = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);
            const int qoff        = 64 * j;
            for (int t = 0; t < mr; ++t) {
                const int8_t * GGML_RESTRICT q8 = ((const block_q8_K *) ya[t] + ib)->qs + qoff;
                const __m256i p16l = _mm256_madd_epi16(scale_l, _mm256_maddubs_epi16(q4l, _mm256_loadu_si256((const __m256i *) q8)));
                const __m256i p16h = _mm256_madd_epi16(scale_h, _mm256_maddubs_epi16(q4h, _mm256_loadu_si256((const __m256i *) (q8 + 32))));
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(p16l, p16h));
            }
        }
        for (int t = 0; t < mr; ++t) {
            const float yd = ((const block_q8_K *) ya[t] + ib)->d;
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(xd * yd), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
        }
    }
    for (int t = 0; t < mr; ++t) {
        out[t] = c1_hsum_float_8(acc[t]) + c1_hsum_float_4(acc_m[t]);
    }
}

static void c1_mixed_gemm_1xN(enum ggml_type type, int64_t n, const uint8_t * wrow,
                              const uint8_t * const * ya, float * out, int mr) {
    const int64_t nb = n / QK_K;
    if (type == GGML_TYPE_IQ2_XXS) {
        c1_iq2_xxs_gemm_1xN(nb, wrow, ya, out, mr);
    } else if (type == GGML_TYPE_IQ3_XXS) {
        c1_iq3_xxs_gemm_1xN(nb, wrow, ya, out, mr);
    } else if (type == GGML_TYPE_IQ1_S) {
        c1_iq1_s_gemm_1xN(nb, wrow, ya, out, mr);
    } else if (type == GGML_TYPE_Q4_K) {
        c1_q4_K_gemm_1xN(nb, wrow, ya, out, mr);
    } else {
        for (int t = 0; t < mr; ++t) {
            out[t] = 0.0f;
            ggml_get_type_traits_cpu(type)->vec_dot((int) n, &out[t], 0, wrow, 0, ya[t], 0, 1);
        }
    }
}

// MR=1..4 weight rows of one mixed expert against one Q8_K activation row.
static void c1_mixed_dot_mr(enum ggml_type type, int64_t n, int nr,
                            const uint8_t * const * wrows, const uint8_t * yrow,
                            float * out) {
    const int64_t nb = n / QK_K;
    for (int r = 0; r < nr; ++r) {
        if (type == GGML_TYPE_IQ2_XXS) {
            out[r] = c1_iq2_xxs_row_dot4(wrows[r], yrow, nb);
        } else if (type == GGML_TYPE_IQ3_XXS) {
            out[r] = c1_iq3_xxs_row_dot4(wrows[r], yrow, nb);
        } else if (type == GGML_TYPE_IQ1_S) {
            out[r] = c1_iq1_s_row_dot4(wrows[r], yrow, nb);
        } else if (type == GGML_TYPE_Q4_K) {
            out[r] = c1_q4_K_row_dot4(wrows[r], yrow, nb);
        } else {
            out[r] = 0.0f;
            ggml_get_type_traits_cpu(type)->vec_dot((int) n, &out[r], 0, wrows[r], 0, yrow, 0, 1);
        }
    }
}

static void c1_mixed_selfcheck(enum ggml_type type, int64_t n, const uint8_t * wrow,
                               const uint8_t * yrow, float got,
                               const char * name, int64_t ir0, int64_t ir1) {
    float ref = 0.0f;
    ggml_get_type_traits_cpu(type)->vec_dot((int) n, &ref, 0, wrow, 0, yrow, 0, 1);
    const float adiff = got - ref;
    const float aabs = adiff < 0 ? -adiff : adiff;
    if (aabs > g_maxdiff) g_maxdiff = aabs;
    if (aabs > 1e-3f && atomic_fetch_add_explicit(&g_bad, 1, memory_order_relaxed) < 8) {
        fprintf(stderr, "C1_MIXED_BAD: name=%s type=%s ir0=%lld ir1=%lld got=%.7g ref=%.7g\n",
                name, ggml_type_name(type), (long long) ir0, (long long) ir1,
                (double) got, (double) ref);
    }
}
// Row dot: MXFP4 with GGML_C1_MXFP4V4=1 runs the 4-block gather dot above;
// every other type (and MXFP4 by default) delegates to the stock vec_dot so
// the C1 path is bit-identical to the stock vec_dot reference. The C1 value is
// the work distribution across ggml-cpu's own threads plus the NUMA/hugepage
// arena, not a re-implemented dot product (the re-implementation differed by
// ~1e-6 and that alone moved the OLMoE logits ~0.005 KLD through MoE routing).
float ggml_c1_moe_row_dot(enum ggml_type type, int64_t n,
                          const void * row, const void * activation) {
    if (type == GGML_TYPE_MXFP4 && g_c1_env_mx4) {
        return c1_mxfp4_row_dot4((const uint8_t *) row, (const uint8_t *) activation, n / QK_MXFP4);
    }
    float out = 0.0f;
    if (g_c1_env_mixed_mr &&
        (type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ3_XXS ||
         type == GGML_TYPE_IQ1_S   || type == GGML_TYPE_Q4_K)) {
        const uint8_t * w = (const uint8_t *) row;
        c1_mixed_dot_mr(type, n, 1, &w, (const uint8_t *) activation, &out);
        return out;
    }
    ggml_get_type_traits_cpu(type)->vec_dot((int) n, &out, 0, row, 0, activation, 0, 1);
    return out;
}

// ---- MPOL_INTERLEAVE + MADV_HUGEPAGE expert arena init ---------------------
#define C1_MAX_ARENAS 1024
static const void * g_arenas[C1_MAX_ARENAS];
static size_t g_narenas = 0;

static void c1_arena_init(const struct ggml_tensor * src0) {
    if (g_c1_env_arena_skip == 3) return;   // kill-switch: skip both advice calls
    for (size_t i = 0; i < g_narenas; ++i) {
        if (g_arenas[i] == src0->data) return;
    }
    if (g_narenas >= C1_MAX_ARENAS || !src0->data) return;
    g_arenas[g_narenas++] = src0->data;
    const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    const uintptr_t begin = ((uintptr_t) src0->data) & ~(uintptr_t) (page - 1);
    const size_t len = GGML_PAD((size_t) ((uintptr_t) src0->data - begin) + ggml_nbytes(src0), page);
    // If a mixed-width or full FITQ 2.0 sidecar supersedes this routed-expert tensor, immediately drop
    // resident base GGUF mmap pages via MADV_DONTNEED so base + sidecar stays inside host RAM.
    if (c1_mixed_lookup(src0->name) != NULL ||
        ggml_c1_fitq2_supersedes_tensor(src0->name, src0->ne[2])) {
        (void) madvise((void *) begin, len, MADV_DONTNEED);
        return;
    }
    unsigned long nodes = ~0UL;
    long mr = 0; int me = 0;
    if (!(g_c1_env_arena_skip & 1)) {  // bit 1: skip mbind
        mr = syscall(SYS_mbind, (void *) begin, len, 1 /* MPOL_INTERLEAVE */,
                     &nodes, (unsigned long) (8*sizeof(nodes)), 0UL);
        me = mr == 0 ? 0 : errno;
    }
    int hr = 0; int he = 0;
    if (!(g_c1_env_arena_skip & 2)) {  // bit 2: skip madvise
        hr = madvise((void *) begin, len, MADV_HUGEPAGE);
        he = hr == 0 ? 0 : errno;
        if (atomic_load_explicit(&g_c1_mixed_state, memory_order_acquire) == 1) {
            // Sidecar mode disabled global GGUF prefetch to avoid faulting 474 GiB;
            // explicitly prefetch ONLY the non-superseded base-GGUF tensors into RAM.
            (void) madvise((void *) begin, len, MADV_WILLNEED);
        }
    }
    fprintf(stderr, "C1_ARENA: name=%s bytes=%zu mpol_interleave=%s hugepage=%s\n",
            src0->name, ggml_nbytes(src0),
            (g_c1_env_arena_skip & 1) ? "skipped" : (mr == 0 ? "ok" : strerror(me)),
            (g_c1_env_arena_skip & 2) ? "skipped" : (hr == 0 ? "ok" : strerror(he)));
}

// ---- C1v4 row-tiled work sharing across ggml-cpu's own (ith, nth) threads --
// No private pool: the work counter is reset by ggml-cpu thread 0 before the
// pre-C1 barrier and drained by every ggml-cpu thread afterwards. Work units
// are (expert, tile of C1_TILE_ROWS output rows) so all threads get work even
// when top-k << nth (e.g. 8 experts over 64 threads).
#define C1_TILE_ROWS 64

struct c1_moe_row_mapping { int32_t i1, i2; };

static _Atomic uint64_t g_next_unit = 0;
// E9: the summary line is "one per (weight type, M) per process". It used a 32-bit
// mask with shift `type_index*8 + (m_rows - 1)`: undefined for M > 32, and x86 masks
// the shift count, so M=2294 landed on bit 13 (same as M=22 / M=118) and lost its line.
// Keep a per-type table of reported M values instead (M >= 1; 0 = empty slot).
#define C1_N_REPORTED 64
static _Atomic int64_t g_reported_m[4][C1_N_REPORTED];

static int c1_type_index(enum ggml_type t);

static bool c1_report_once(enum ggml_type t, int64_t m) {
    const int ti = c1_type_index(t);
    if (m <= 0 || ti < 0 || ti > 3) return false;
    _Atomic int64_t * seen = g_reported_m[ti];
    for (int i = 0; i < C1_N_REPORTED; ++i) {
        const int64_t cur = atomic_load_explicit(&seen[i], memory_order_relaxed);
        if (cur == m) return false;
        if (cur == 0) {
            int64_t expect = 0;
            if (atomic_compare_exchange_strong_explicit(&seen[i], &expect, m,
                                                        memory_order_relaxed, memory_order_relaxed)) return true;
            if (expect == m) return false;
        }
    }
    return false;
}

static int c1_type_index(enum ggml_type t) {
    return t == GGML_TYPE_Q4_K ? 0 : t == GGML_TYPE_Q5_K ? 1 :
           t == GGML_TYPE_Q6_K ? 2 : 3;
}

// ---- E7 multi-row MXFP4 x Q8_0 microkernel ---------------------------------
// For one expert the stock path calls ggml_vec_dot_mxfp4_q8_0 once per
// (output row, token row), so every token re-decodes the same 4-bit weight
// block and re-loads the same weight bytes. Here one decode of NR=2 weight
// rows serves MR=4 activation rows and one Q8_0 load serves both weight rows.
// The per-block integer math is the stock formula (mul_add_epi8 sign trick +
// madd_epi16 with ones, then one float scale d_q8 * e_mxfp4 per block).
// Accumulation is a __m256 float vector per (weight row, token row); the
// final horizontal add happens once per output value. No AVX-512.
#define C1_MR_MR 4

// Two weight rows x mr activation rows. oa[t] points at dst[.., ir0] so the
// two results are written to oa[t][0] and oa[t][1]. Returns nothing; the
// caller checks exactness with GGML_C1_SELFCHECK.
static void c1_mxfp4_gemm_2xN(int64_t nb,
                              const uint8_t * w0, const uint8_t * w1,
                              const uint8_t * const * ya,
                              float * const * oa, int mr) {
    const __m128i values128 = _mm_loadu_si128((const __m128i *) kvalues_fp4);
    const __m128i m4b = _mm_set1_epi8(0x0f);
    const __m256i mone = _mm256_set1_epi16(1);
    const block_mxfp4 * x0 = (const block_mxfp4 *) w0;
    const block_mxfp4 * x1 = (const block_mxfp4 *) w1;
    __m256 acc0[C1_MR_MR], acc1[C1_MR_MR];
    for (int t = 0; t < mr; ++t) {
        acc0[t] = _mm256_setzero_ps();
        acc1[t] = _mm256_setzero_ps();
    }
    for (int64_t ib = 0; ib < nb; ++ib) {
        const __m256i q0 = c1_mxfp4_decode(&x0[ib], values128, m4b);
        const __m256i q1 = c1_mxfp4_decode(&x1[ib], values128, m4b);
        const float e0 = GGML_CPU_E8M0_TO_FP32_HALF(x0[ib].e);
        const float e1 = GGML_CPU_E8M0_TO_FP32_HALF(x1[ib].e);
        for (int t = 0; t < mr; ++t) {
            const block_q8_0 * y = (const block_q8_0 *) ya[t] + ib;
            const __m256i q8 = _mm256_loadu_si256((const __m256i *) y->qs);
            const float yd = GGML_CPU_FP16_TO_FP32(y->d);
            const __m256i p0 = _mm256_madd_epi16(c1_mul_add_epi8(q0, q8), mone);
            const __m256i p1 = _mm256_madd_epi16(c1_mul_add_epi8(q1, q8), mone);
            acc0[t] = _mm256_fmadd_ps(_mm256_set1_ps(e0*yd), _mm256_cvtepi32_ps(p0), acc0[t]);
            acc1[t] = _mm256_fmadd_ps(_mm256_set1_ps(e1*yd), _mm256_cvtepi32_ps(p1), acc1[t]);
        }
    }
    for (int t = 0; t < mr; ++t) {
        oa[t][0] = c1_hsum_float_8(acc0[t]);
        oa[t][1] = c1_hsum_float_8(acc1[t]);
    }
}

// Called by ggml-cpu thread 0 before the pre-C1 barrier. Resets the work
// counter and applies the NUMA/hugepage advice to the expert arena once.
void ggml_c1_moe_begin(const struct ggml_tensor * dst) {
    if (!ggml_c1_moe_can_forward(dst)) return;
    atomic_store_explicit(&g_next_unit, 0, memory_order_relaxed);
    ggml_c1_fitq2_begin();
    c1_arena_init(dst->src[0]);
}

// Called by every ggml-cpu thread with its (ith, nth). Each thread drains
// (expert, row_tile) units until the counter is exhausted. The caller must
// ggml_barrier() after this returns, before mul_mat_id_scale touches dst.
bool ggml_c1_moe_forward(const struct ggml_tensor * dst,
                         const void * wdata,
                         const int64_t * matrix_row_counts,
                         const void * matrix_rows,
                         size_t row_size,
                         bool src1_cont,
                         int ith,
                         int nth) {
    if (!ggml_c1_moe_can_forward(dst)) return false;
    (void) ith;

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const struct ggml_tensor * ids = dst->src[2];
    const int64_t ne00 = src0->ne[0], ne01 = src0->ne[1];
    const int64_t n_as = src0->ne[2];
    const int64_t ne11 = src1->ne[1];
    const int64_t n_map = ids->ne[0] * ids->ne[1];
    const int64_t ntiles = (ne01 + C1_TILE_ROWS - 1) / C1_TILE_ROWS;
    const struct c1_moe_row_mapping * map =
        (const struct c1_moe_row_mapping *) matrix_rows;

    // Compact list of the experts that own rows this call, heaviest first.
    // A counter over all n_as experts (256 in GLM) spent 31 of every 32
    // atomic increments on cnt==0 experts.
    int32_t active[C1_MAX_EXPERTS];
    int64_t n_active = 0;
    for (int64_t a = 0; a < n_as; ++a) {
        const int64_t c = matrix_row_counts[a];
        if (c == 0) continue;
        int64_t pos = n_active++;
        while (pos > 0 && matrix_row_counts[active[pos - 1]] < c) {
            active[pos] = active[pos - 1];
            --pos;
        }
        active[pos] = (int32_t) a;
    }
    const uint64_t total = (uint64_t) n_active * (uint64_t) ntiles;
    uint64_t my_units = 0;
    if (n_active > 0) for (;;) {
        const uint64_t u = atomic_fetch_add_explicit(&g_next_unit, 1, memory_order_relaxed);
        if (u >= total) break;
        my_units++;
        const int64_t cur_a = active[u / (uint64_t) ntiles];
        const int64_t tile  = (int64_t) (u % (uint64_t) ntiles);
        const int64_t cnt = matrix_row_counts[cur_a];
        if (cnt == 0) continue;

        const int64_t ir0_start = tile * C1_TILE_ROWS;
        const int64_t ir0_end = MIN(ir0_start + C1_TILE_ROWS, ne01);
        const uint8_t * src0_cur = (const uint8_t *) src0->data + cur_a*src0->nb[2];
        const struct c1_moe_row_mapping * rows = map + cur_a*n_map;
        // OG-FITQ-2: per-expert FITQ 2.0 sidecar (full-model or sparse hot experts).
        // Each rot_out-aligned tile (e.g. 128 rows = 2 * C1_TILE_ROWS) runs the full
        // rot_out FWHT block on one worker thread; non-aligned sub-tiles skip cleanly.
        if (src1->type == GGML_TYPE_F32) {
            const int fq_rot_out = ggml_c1_fitq2_expert_rot_out(src0->name, ne00, ne01, (int) cur_a);
            if (fq_rot_out > 0) {
                const int64_t fq_step = (fq_rot_out > C1_TILE_ROWS) ? fq_rot_out : C1_TILE_ROWS;
                if ((ir0_start % fq_step) != 0) {
                    continue;
                }
                const int64_t fq_end = MIN(ir0_start + fq_step, ne01);
                if (ggml_c1_fitq2_forward_tile(src0->name, (int) cur_a, ne00, ne01,
                                               ir0_start, fq_end,
                                               src1->data, src1->nb[1], src1->nb[2], ne11,
                                               rows, cnt,
                                               (uint8_t *) dst->data, dst->nb[1], dst->nb[2])) {
                    continue;
                }
            }
        }
        // OG-3.3: per-expert mixed-width sidecar. Every expert carries its own
        // codec; the row dot is the stock ggml vec_dot for that codec over the
        // Q8_K activation row (MUL_MAT_ID quantized src1 with our override).
        const struct c1_mixed_tensor * mxt = c1_mixed_lookup(src0->name);
        if (mxt && cur_a < mxt->n_experts) {
            const struct c1_mixed_expert * me = &mxt->exps[cur_a];
            const enum ggml_type et = (enum ggml_type) me->type;
            if (mxt->ne00 != ne00 || mxt->ne01 != ne01 || mxt->n_experts != src0->ne[2] ||
                !c1_mixed_type_ok(me->type)) {
                fprintf(stderr, "C1_MIXED: tensor %s shape/type mismatch at expert %lld\n",
                        src0->name, (long long) cur_a);
                GGML_ABORT("mixed expert sidecar shape or type");
            }
            const size_t ers = ggml_row_size(et, ne00);
            if (!c1_mixed_rows_ok(g_c1_mixed_data, g_c1_mixed_data_len, me->offset, ers, ne01)) {
                fprintf(stderr, "C1_MIXED: expert %lld of %s outside the data file\n",
                        (long long) cur_a, src0->name);
                GGML_ABORT("mixed expert sidecar bounds");
            }
            const uint8_t * wbase = g_c1_mixed_data + me->offset;
            if (cnt >= 2 && g_c1_env_mixed_mr) {
                // Multi-token verify / prefill: stream each weight row from DDR4 ONCE
                // and multiply against all cnt routed token activations in L1d/registers.
                for (int64_t ir0 = ir0_start; ir0 < ir0_end; ++ir0) {
                    if (!c1_mixed_rows_ok(g_c1_mixed_data, g_c1_mixed_data_len, me->offset, ers, ir0 + 1)) {
                        GGML_ABORT("mixed expert sidecar row bounds");
                    }
                    const uint8_t * wrow = wbase + ir0*ers;
                    for (int64_t ir1 = 0; ir1 < cnt; ) {
                        const int mr = (int) MIN((int64_t) C1_MIXED_TOK_MAX, cnt - ir1);
                        const uint8_t * ya[C1_MIXED_TOK_MAX];
                        float oa[C1_MIXED_TOK_MAX];
                        for (int t = 0; t < mr; ++t) {
                            const int id  = rows[ir1 + t].i1;
                            const int i12 = rows[ir1 + t].i2;
                            const int i11 = id % ne11;
                            ya[t] = (const uint8_t *) wdata +
                                (src1_cont || src1->type != GGML_TYPE_Q8_K
                                    ? (i11 + (int64_t) i12*ne11)*row_size
                                    : i11*src1->nb[1] + (int64_t) i12*src1->nb[2]);
                        }
                        c1_mixed_gemm_1xN(et, ne00, wrow, ya, oa, mr);
                        for (int t = 0; t < mr; ++t) {
                            const int id  = rows[ir1 + t].i1;
                            const int i12 = rows[ir1 + t].i2;
                            float * dst_col = (float *) ((uint8_t *) dst->data + id*dst->nb[1] + (int64_t) i12*dst->nb[2]);
                            dst_col[ir0] = oa[t];
                            if (g_c1_env_selfcheck) {
                                c1_mixed_selfcheck(et, ne00, wrow, ya[t], oa[t],
                                                   src0->name, ir0, ir1 + t);
                            }
                        }
                        ir1 += mr;
                    }
                }
                atomic_fetch_add_explicit(&g_rows, (uint64_t) (ir0_end - ir0_start) * (uint64_t) cnt, memory_order_relaxed);
                atomic_fetch_add_explicit(&g_experts, 1, memory_order_relaxed);
                continue;
            }
            for (int64_t ir1 = 0; ir1 < cnt; ++ir1) {
                const int id = rows[ir1].i1;
                const int i12 = rows[ir1].i2;
                const int i11 = id % ne11;
                const uint8_t * src1_col = (const uint8_t *) wdata +
                    (src1_cont || src1->type != GGML_TYPE_Q8_K
                        ? (i11 + (int64_t) i12*ne11)*row_size
                        : i11*src1->nb[1] + (int64_t) i12*src1->nb[2]);
                float * dst_col = (float *) ((uint8_t *) dst->data + id*dst->nb[1] + (int64_t) i12*dst->nb[2]);
                int64_t ir0 = ir0_start;
                const int mrw = g_c1_env_mixed_mr_w;
                if (g_c1_env_mixed_mr &&
                    (et == GGML_TYPE_IQ2_XXS || et == GGML_TYPE_IQ3_XXS ||
                     et == GGML_TYPE_IQ1_S   || et == GGML_TYPE_Q4_K)) {
                    for (; ir0 + mrw - 1 < ir0_end; ir0 += mrw) {
                        const uint8_t * w4[C1_MIXED_MR_MAX] = { NULL, NULL, NULL, NULL };
                        if (!c1_mixed_rows_ok(g_c1_mixed_data, g_c1_mixed_data_len, me->offset, ers, ir0 + mrw)) {
                            GGML_ABORT("mixed expert sidecar row bounds");
                        }
                        for (int q = 0; q < mrw; ++q) w4[q] = wbase + (ir0 + q)*ers;
                        float o4[C1_MIXED_MR_MAX];
                        c1_mixed_dot_mr(et, ne00, mrw, w4, src1_col, o4);
                        for (int q = 0; q < mrw; ++q) {
                            dst_col[ir0 + q] = o4[q];
                            if (g_c1_env_selfcheck) {
                                c1_mixed_selfcheck(et, ne00, w4[q], src1_col, o4[q],
                                                   src0->name, ir0 + q, ir1);
                            }
                        }
                    }
                }
                for (; ir0 < ir0_end; ++ir0) {
                    if (!c1_mixed_rows_ok(g_c1_mixed_data, g_c1_mixed_data_len, me->offset, ers, ir0 + 1)) {
                        GGML_ABORT("mixed expert sidecar row bounds");
                    }
                    const uint8_t * wrow = wbase + ir0*ers;
                    dst_col[ir0] = ggml_c1_moe_row_dot(et, ne00, wrow, src1_col);
                    if (g_c1_env_selfcheck) {
                        c1_mixed_selfcheck(et, ne00, wrow, src1_col, dst_col[ir0],
                                           src0->name, ir0, ir1);
                    }
                }
                atomic_fetch_add_explicit(&g_rows, (uint64_t) (ir0_end - ir0_start), memory_order_relaxed);
            }
            atomic_fetch_add_explicit(&g_experts, 1, memory_order_relaxed);
            continue;
        }
        if (src0->type == GGML_TYPE_MXFP4 && g_c1_env_mr) {
            const int64_t nb_blk = ne00 / QK_MXFP4;
            int64_t ir0 = ir0_start;
            for (; ir0 + 1 < ir0_end; ir0 += 2) {
                const uint8_t * w0 = src0_cur + ir0*src0->nb[1];
                const uint8_t * w1 = w0 + src0->nb[1];
                for (int64_t ir1 = 0; ir1 < cnt; ) {
                    const int mr = (int) MIN((int64_t) C1_MR_MR, cnt - ir1);
                    const uint8_t * ya[C1_MR_MR];
                    float * oa[C1_MR_MR];
                    for (int t = 0; t < mr; ++t) {
                        const struct c1_moe_row_mapping * rm = &rows[ir1 + t];
                        const int id = rm->i1;
                        const int i12 = rm->i2;
                        const int i11 = id % ne11;
                        ya[t] = (const uint8_t *) wdata +
                            (src1_cont || src1->type != GGML_TYPE_Q8_K
                                ? (i11 + (int64_t) i12*ne11)*row_size
                                : i11*src1->nb[1] + (int64_t) i12*src1->nb[2]);
                        oa[t] = (float *) ((uint8_t *) dst->data + id*dst->nb[1] + (int64_t) i12*dst->nb[2]) + ir0;
                    }
                    c1_mxfp4_gemm_2xN(nb_blk, w0, w1, ya, oa, mr);
                    if (g_c1_env_selfcheck) {
                        for (int t = 0; t < mr; ++t) {
                            for (int q = 0; q < 2; ++q) {
                                float ref = 0.0f;
                                ggml_get_type_traits_cpu(src0->type)->vec_dot((int) ne00, &ref, 0,
                                    q == 0 ? w0 : w1, 0, ya[t], 0, 1);
                                const float ad = oa[t][q] - ref;
                                const float aabs = ad < 0 ? -ad : ad;
                                if (aabs > g_maxdiff) g_maxdiff = aabs;
                                if (aabs > 1e-3f &&
                                    atomic_fetch_add_explicit(&g_bad, 1, memory_order_relaxed) < 8) {
                                    fprintf(stderr, "C1_MRBAD: name=%s ir0=%lld ir1=%lld got=%.7g ref=%.7g\n",
                                            src0->name, (long long) (ir0 + q), (long long) (ir1 + t),
                                            (double) oa[t][q], (double) ref);
                                }
                            }
                        }
                    }
                    ir1 += mr;
                }
                atomic_fetch_add_explicit(&g_rows, (uint64_t) cnt * 2, memory_order_relaxed);
            }
            // Odd trailing output row of the tile: stock per-row dot.
            if (ir0 < ir0_end) {
                for (int64_t ir1 = 0; ir1 < cnt; ++ir1) {
                    const struct c1_moe_row_mapping * rm = &rows[ir1];
                    const int id = rm->i1;
                    const int i12 = rm->i2;
                    const int i11 = id % ne11;
                    const uint8_t * src1_col = (const uint8_t *) wdata +
                        (src1_cont || src1->type != GGML_TYPE_Q8_K
                            ? (i11 + (int64_t) i12*ne11)*row_size
                            : i11*src1->nb[1] + (int64_t) i12*src1->nb[2]);
                    float * dst_col = (float *) ((uint8_t *) dst->data + id*dst->nb[1] + (int64_t) i12*dst->nb[2]);
                    dst_col[ir0] = ggml_c1_moe_row_dot(src0->type, ne00,
                                                       src0_cur + ir0*src0->nb[1], src1_col);
                }
                atomic_fetch_add_explicit(&g_rows, (uint64_t) cnt, memory_order_relaxed);
            }
            atomic_fetch_add_explicit(&g_experts, 1, memory_order_relaxed);
            continue;
        }
        if (cnt >= 2 && g_c1_env_mixed_mr && g_c1_herr_state != 1 && !g_c1_env_selfcheck) {
            const bool is_q8k = (ggml_get_type_traits_cpu(src0->type)->vec_dot_type == GGML_TYPE_Q8_K);
            for (int64_t ir0 = ir0_start; ir0 < ir0_end; ++ir0) {
                const uint8_t * wrow = src0_cur + ir0*src0->nb[1];
                if (is_q8k) {
                    for (int64_t ir1 = 0; ir1 < cnt; ) {
                        const int mr = (int) MIN((int64_t) C1_MIXED_TOK_MAX, cnt - ir1);
                        const uint8_t * ya[C1_MIXED_TOK_MAX];
                        float oa[C1_MIXED_TOK_MAX];
                        for (int t = 0; t < mr; ++t) {
                            const int id  = rows[ir1 + t].i1;
                            const int i12 = rows[ir1 + t].i2;
                            const int i11 = id % ne11;
                            ya[t] = (const uint8_t *) wdata +
                                (src1_cont || src1->type != GGML_TYPE_Q8_K
                                    ? (i11 + (int64_t) i12*ne11)*row_size
                                    : i11*src1->nb[1] + (int64_t) i12*src1->nb[2]);
                        }
                        c1_mixed_gemm_1xN(src0->type, ne00, wrow, ya, oa, mr);
                        for (int t = 0; t < mr; ++t) {
                            const int id  = rows[ir1 + t].i1;
                            const int i12 = rows[ir1 + t].i2;
                            float * dst_col = (float *) ((uint8_t *) dst->data + id*dst->nb[1] + (int64_t) i12*dst->nb[2]);
                            dst_col[ir0] = oa[t];
                        }
                        ir1 += mr;
                    }
                } else {
                    for (int64_t ir1 = 0; ir1 < cnt; ++ir1) {
                        const int id  = rows[ir1].i1;
                        const int i12 = rows[ir1].i2;
                        const int i11 = id % ne11;
                        const uint8_t * src1_col = (const uint8_t *) wdata +
                            (src1_cont || src1->type != GGML_TYPE_Q8_K
                                ? (i11 + (int64_t) i12*ne11)*row_size
                                : i11*src1->nb[1] + (int64_t) i12*src1->nb[2]);
                        float * dst_col = (float *) ((uint8_t *) dst->data + id*dst->nb[1] + (int64_t) i12*dst->nb[2]);
                        dst_col[ir0] = ggml_c1_moe_row_dot(src0->type, ne00, wrow, src1_col);
                    }
                }
            }
            atomic_fetch_add_explicit(&g_rows, (uint64_t) (ir0_end - ir0_start) * (uint64_t) cnt, memory_order_relaxed);
            atomic_fetch_add_explicit(&g_experts, 1, memory_order_relaxed);
            continue;
        }
        for (int64_t ir1 = 0; ir1 < cnt; ++ir1) {
            const int id = rows[ir1].i1;
            const int i12 = rows[ir1].i2;
            const int i11 = id % ne11;
            const uint8_t * src1_col = (const uint8_t *) wdata +
                (src1_cont || src1->type != GGML_TYPE_Q8_K
                    ? (i11 + (int64_t) i12*ne11)*row_size
                    : i11*src1->nb[1] + (int64_t) i12*src1->nb[2]);
            if (g_c1_herr_state == 1 && ir0_start == 0 && c1_herr_wanted(src0->name)) {
                const enum ggml_type atype = src0->type == GGML_TYPE_MXFP4 ? GGML_TYPE_Q8_0 : GGML_TYPE_Q8_K;
                c1_herr_dump(src0->name, cur_a, src1_col, ne00, atype, ith);
            }
            float * dst_col = (float *) ((uint8_t *) dst->data + id*dst->nb[1] + (int64_t) i12*dst->nb[2]);
            for (int64_t ir0 = ir0_start; ir0 < ir0_end; ++ir0) {
                float val = ggml_c1_moe_row_dot(src0->type, ne00,
                                                src0_cur + ir0*src0->nb[1], src1_col);
                dst_col[ir0] = val;
                static int selfcheck = -1;
                if (selfcheck < 0) selfcheck = getenv("GGML_C1_SELFCHECK") ? 1 : 0;
                if (selfcheck) {
                    float ref = 0.0f;
                    ggml_get_type_traits_cpu(src0->type)->vec_dot((int) ne00, &ref, 0,
                        src0_cur + ir0*src0->nb[1], 0, src1_col, 0, 1);
                    const float adiff = val - ref;
                    const float aabs = adiff < 0 ? -adiff : adiff;
                    if (aabs > g_maxdiff) g_maxdiff = aabs;
                    if (adiff > 1e-3f || adiff < -1e-3f) {
                        if (atomic_fetch_add_explicit(&g_bad, 1, memory_order_relaxed) < 8) {
                            fprintf(stderr, "C1_BAD: name=%s ne00=%lld ir0=%lld cur_a=%lld ir1=%lld slot=%d tok=%d i11=%d ne11=%lld got=%.7g ref=%.7g\n",
                                    src0->name, (long long) ne00, (long long) ir0, (long long) cur_a,
                                    (long long) ir1, id, i12, (int) i11, (long long) ne11,
                                    (double) val, (double) ref);
                        }
                    }
                }
            }
            atomic_fetch_add_explicit(&g_rows, (uint64_t) (ir0_end - ir0_start), memory_order_relaxed);
        }
        atomic_fetch_add_explicit(&g_experts, 1, memory_order_relaxed);
    }

    if (g_c1_env_timing) {
        const int ti = ith < 128 ? ith : 127;
        atomic_fetch_add_explicit(&g_c1_tu[ti], my_units, memory_order_relaxed);
        atomic_fetch_add_explicit(&g_c1_tn[ti], 1, memory_order_relaxed);
    }

    atomic_fetch_add_explicit(&g_calls, 1, memory_order_relaxed);
    {
        const char * sc = g_c1_env_selfcheck ? "1" : NULL;
        if (sc) {
            // full dst verification against a direct from_float+vec_dot reference
            if (ith == 0 && nth == 1) {
                const int64_t ne0d = dst->ne[0];
                const int64_t n_map_tok = ids->ne[1];
                const int64_t n_slots = ids->ne[0];
                uint8_t * q8 = (uint8_t *) malloc(row_size);
                int bad = 0, checked = 0;
                for (int64_t tok = 0; tok < n_map_tok; ++tok) {
                    for (int64_t slot = 0; slot < n_slots; ++slot) {
                        const int32_t ex = *(const int32_t *) ((const char *) ids->data + tok*ids->nb[1] + slot*ids->nb[0]);
                        if (ex < 0) continue;
                        const int64_t i11 = slot % ne11;
                        const float * arow = (const float *) ((const char *) src1->data + i11*src1->nb[1] + tok*src1->nb[2]);
                        ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(arow, q8, ne00);
                        const uint8_t * wrow = (const uint8_t *) src0->data + (int64_t) ex*src0->nb[2];
                        const float * drow = (const float *) ((const char *) dst->data + slot*dst->nb[1] + tok*dst->nb[2]);
                        for (int64_t r = 0; r < ne0d; ++r) {
                            float ref = 0.0f;
                            ggml_get_type_traits_cpu(src0->type)->vec_dot((int) ne00, &ref, 0, wrow + r*src0->nb[1], 0, q8, 0, 1);
                            const float d = drow[r] - ref;
                            ++checked;
                            if (d > 1e-3f || d < -1e-3f) {
                                if (bad < 4) fprintf(stderr, "C1_DSTBAD: name=%s ex=%d slot=%lld tok=%lld row=%lld got=%.7g ref=%.7g\n",
                                    src0->name, ex, (long long) slot, (long long) tok, (long long) r, (double) drow[r], (double) ref);
                                ++bad;
                            }
                        }
                    }
                }
                free(q8);
                fprintf(stderr, "C1_DSTCHECK: name=%s checked=%d bad=%d maxdiff=%.6g\n", src0->name, checked, bad, (double) g_maxdiff);
            }
            return true;
        }
        if (g_c1_env_debug && ith == 0) {
            fprintf(stderr, "C1_MAXDIFF: name=%s abs=%.6g\n", src0->name, (double) g_maxdiff);
        }
    }
    // One summary line per (weight type, M) per process; used to print on
    // every call (~48 lines per token). The KLD checker keys on these lines.
    const int64_t m_rows = ids->ne[1];
    if (g_c1_env_debug_calls && atomic_fetch_add_explicit(&g_calls_seen, 1, memory_order_relaxed) < 200) {
        fprintf(stderr, "C1_CALL: name=%s M=%lld src1=[%lld,%lld,%lld] t=%s cont=%d nb11=%lld nb12=%lld ids=[%lld,%lld,%lld] src0nb2=%lld\n",
                src0->name, (long long) m_rows,
                (long long) src1->ne[0], (long long) src1->ne[1], (long long) src1->ne[2],
                ggml_type_name(src1->type), (int) src1_cont,
                (long long) src1->nb[1], (long long) src1->nb[2],
                (long long) ids->ne[0], (long long) ids->ne[1], (long long) ids->ne[2],
                (long long) src0->nb[2]);
    }
    if (c1_report_once(src0->type, m_rows)) {
        fprintf(stderr, "C1_MOE: type=%s M=%lld experts=%lld threads=%d calls=%llu\n",
                ggml_type_name(src0->type), (long long) m_rows,
                (long long) atomic_load_explicit(&g_experts, memory_order_relaxed),
                nth, (unsigned long long) atomic_load_explicit(&g_calls, memory_order_relaxed));
        const char * dbg = getenv("GGML_C1_DEBUG");
        if (dbg && strcmp(dbg, "1") == 0) {
            fprintf(stderr, "C1_SHAPE: name=%s ne=[%lld,%lld,%lld] src1=[%lld,%lld,%lld] type=%s cont=%d ids=[%lld,%lld] dst=[%lld,%lld,%lld]\n",
                    src0->name, (long long) src0->ne[0], (long long) src0->ne[1], (long long) src0->ne[2],
                    (long long) src1->ne[0], (long long) src1->ne[1], (long long) src1->ne[2],
                    ggml_type_name(src1->type), (int) src1_cont,
                    (long long) ids->ne[0], (long long) ids->ne[1],
                    (long long) dst->ne[0], (long long) dst->ne[1], (long long) dst->ne[2]);
        }
    }
    return true;
}

#else

float ggml_c1_moe_row_dot(enum ggml_type type, int64_t n,
                          const void * row, const void * activation) {
    float out = 0.0f;
    ggml_get_type_traits_cpu(type)->vec_dot((int) n, &out, 0, row, 0, activation, 0, 1);
    return out;
}

void ggml_c1_moe_begin(const struct ggml_tensor * dst) {
    (void) dst;
}

bool ggml_c1_moe_forward(const struct ggml_tensor * dst,
                         const void * wdata,
                         const int64_t * matrix_row_counts,
                         const void * matrix_rows,
                         size_t row_size,
                         bool src1_cont,
                         int ith,
                         int nth) {
    (void) dst; (void) wdata; (void) matrix_row_counts; (void) matrix_rows;
    (void) row_size; (void) src1_cont; (void) ith; (void) nth;
    return false;
}
#endif
