/* OG-DDR3: --ddr3-gpu-stream zero-CPU-compute PCIe shovel.
 *
 * On AVX1-only DDR3 Xeons the CPU threads do NOT run vec_dot / dequant: they
 * only copy the top-k active cold-expert compressed slices into a
 * NUMA-interleaved pinned-RAM staging arena (DMA shovel) and hand the pointer
 * to the registered CUDA submit function, which cudaMemcpyAsync's it over PCIe
 * 3.0 x16 for on-GPU dequant + GEMV/GEMM (OG-4.2's interface).  The LFU VRAM
 * hot-expert cache is untouched.
 *
 * This TU is SSE4.2/AVX1 baseline.  No SIMD intrinsics at all. */
#include "c1-ddr3.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#define DDR3_STREAM_SLOTS   8
#define DDR3_STREAM_THREADS 4
#define DDR3_STREAM_ARENA   (64u * 1024u * 1024u)  /* 64 MiB ping-pong ring */

#ifdef __NR_mbind
#define DDR3_MPOL_INTERLEAVE 3
#define DDR3_MPOL_MF_MOVE    2
#endif

static struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv_work;
    pthread_cond_t  cv_done;
    pthread_t       threads[DDR3_STREAM_THREADS];
    int             threads_up;

    uint8_t *       arena;
    size_t          arena_bytes;
    size_t          slot_bytes;

    c1_ddr3_gpu_exec_fn gpu_exec;
    int             force;
    int             enabled;
    int             numa_interleaved;
    int             pinned;

    const c1_ddr3_slice * slices;
    int             n_slices;
    int             next;
    int             done;
    int             dev;
    int             batch_err;

    size_t          dma_bytes;
    int64_t         cpu_vec_dot_calls;
    const char *    reason;
} S = {
    PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, PTHREAD_COND_INITIALIZER,
};

void c1_ddr3_note_vec_dot(void) {
    atomic_fetch_add_explicit((_Atomic int64_t *) &S.cpu_vec_dot_calls, 1, memory_order_relaxed);
}

int64_t c1_ddr3_vec_dot_calls(void) {
    return atomic_load_explicit((_Atomic int64_t *) &S.cpu_vec_dot_calls, memory_order_relaxed);
}

static void recompute(void) {
    const int eligible = S.force || !c1_ddr3_has_avx2() || c1_ddr3_cpu_gflops_low();
    if (!eligible) {
        S.enabled = 0;
        S.reason  = "avx2_present_and_gflops_ok";
    } else if (!S.gpu_exec) {
        /* No CUDA backend on this build: do not claim a stream that cannot
         * reach a GPU.  CPU-only binaries keep the ordinary CPU path. */
        S.enabled = 0;
        S.reason  = "no_cuda_gpu_exec_registered";
    } else {
        S.enabled = 1;
        S.reason  = S.force ? "forced_by_--ddr3-gpu-stream"
                            : (!c1_ddr3_has_avx2() ? "auto_no_avx2" : "auto_cpu_gflops_low");
    }
    fprintf(stderr, "C1_DDR3_STREAM: enabled=%d reason=%s has_avx2=%d dispatch=%s "
                    "gflops_low=%d gpu_exec=%d numa_interleaved=%d pinned=%d\n",
            S.enabled, S.reason, c1_ddr3_has_avx2(), c1_ddr3_dispatch_name(),
            c1_ddr3_cpu_gflops_low(), S.gpu_exec ? 1 : 0,
            S.numa_interleaved, S.pinned);
}

static void * shovel_worker(void * arg) {
    const int tid = (int) (intptr_t) arg;
    for (;;) {
        pthread_mutex_lock(&S.mu);
        while (S.next >= S.n_slices) {
            pthread_cond_wait(&S.cv_work, &S.mu);
        }
        const int idx = S.next++;
        pthread_mutex_unlock(&S.mu);

        if (idx >= S.n_slices) {
            /* Extra workers past the top-k: stay alive for the next batch. */
            continue;
        }
        const c1_ddr3_slice s = S.slices[idx];
        const size_t bytes = s.bytes < S.slot_bytes ? s.bytes : S.slot_bytes;
        uint8_t * slot = S.arena + (size_t) (idx % DDR3_STREAM_SLOTS) * S.slot_bytes;

        /* DMA shovel: COPY ONLY.  No vec_dot, no dequant on the DDR3 CPU. */
        memcpy(slot, s.ptr, bytes);

        int rc = 0;
        if (S.gpu_exec) {
            rc = S.gpu_exec(S.dev, NULL, slot, bytes, s.quant, s.rows, s.cols, NULL);
        }
        atomic_fetch_add_explicit((_Atomic size_t *) &S.dma_bytes, bytes, memory_order_relaxed);

        pthread_mutex_lock(&S.mu);
        if (rc != 0) {
            S.batch_err = rc;
        }
        S.done++;
        pthread_cond_signal(&S.cv_done);
        pthread_mutex_unlock(&S.mu);
    }
    (void) tid;
    return NULL;
}

static int arena_init(void) {
    if (S.arena) {
        return 0;
    }
    S.arena_bytes = DDR3_STREAM_ARENA;
    S.slot_bytes  = S.arena_bytes / DDR3_STREAM_SLOTS;
    S.arena = (uint8_t *) mmap(NULL, S.arena_bytes, PROT_READ | PROT_WRITE,
                               MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (S.arena == MAP_FAILED) {
        S.arena = NULL;
        return -1;
    }
    /* Fault the pages in before mbind(MPOL_MF_MOVE) and pin them. */
    memset(S.arena, 0, S.arena_bytes);
#ifdef __NR_mbind
    unsigned long nodemask = ~0UL;
    if (syscall(__NR_mbind, S.arena, S.arena_bytes, DDR3_MPOL_INTERLEAVE,
                &nodemask, sizeof(nodemask) * 8, DDR3_MPOL_MF_MOVE) == 0) {
        S.numa_interleaved = 1;
    }
#endif
    S.pinned = (mlock(S.arena, S.arena_bytes) == 0);
    for (int i = 0; i < DDR3_STREAM_THREADS; ++i) {
        if (pthread_create(&S.threads[i], NULL, shovel_worker, (void *) (intptr_t) i) == 0) {
            S.threads_up++;
        }
    }
    return S.threads_up > 0 ? 0 : -1;
}

void c1_ddr3_stream_set_gpu_exec(c1_ddr3_gpu_exec_fn fn) {
    S.gpu_exec = fn;
    recompute();
}

int c1_ddr3_stream_config(int force) {
    S.force = force ? 1 : 0;
    recompute();
    if (S.enabled && arena_init() != 0) {
        S.enabled = 0;
        S.reason  = "staging_arena_init_failed";
        fprintf(stderr, "C1_DDR3_STREAM: enabled=0 reason=%s\n", S.reason);
    }
    return S.enabled;
}

int c1_ddr3_stream_enabled(void) {
    return S.enabled;
}

int c1_ddr3_stream_shovel_topk(int dev, const c1_ddr3_slice * slices, int n) {
    if (!S.enabled || !slices || n <= 0) {
        return -1;
    }
    pthread_mutex_lock(&S.mu);
    S.slices   = slices;
    S.n_slices = n;
    S.next     = 0;
    S.done     = 0;
    S.dev      = dev;
    S.batch_err = 0;
    pthread_cond_broadcast(&S.cv_work);
    while (S.done < n) {
        pthread_cond_wait(&S.cv_done, &S.mu);
    }
    const int err = S.batch_err;
    pthread_mutex_unlock(&S.mu);
    return err;
}

void c1_ddr3_stream_report(size_t * dma_bytes, int64_t * cpu_vec_dot_calls,
                           int * dispatch_avx2, int * numa_interleaved) {
    if (dma_bytes)        { *dma_bytes        = atomic_load_explicit((_Atomic size_t *) &S.dma_bytes, memory_order_relaxed); }
    if (cpu_vec_dot_calls){ *cpu_vec_dot_calls = c1_ddr3_vec_dot_calls(); }
    if (dispatch_avx2)    { *dispatch_avx2    = c1_ddr3_has_avx2(); }
    if (numa_interleaved) { *numa_interleaved = S.numa_interleaved; }
}
