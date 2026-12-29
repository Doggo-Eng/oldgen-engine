// stream_file.c: 64-thread pure-read bandwidth over file-backed pages.
// usage: stream_file <file> <bytes> <threads> [madv]
#define _GNU_SOURCE
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static const uint8_t *g_base;
static size_t g_len;
static int g_threads;
static double g_pass_s;
static pthread_barrier_t g_bar;

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void *worker(void *arg) {
    long tid = (long) arg;
    size_t chunk = (g_len / g_threads) & ~63UL;
    const uint8_t *p = g_base + tid * chunk;
    const uint8_t *end = p + chunk;
    // fault-in pass
    uint64_t acc = 0;
    for (const uint8_t *q = p; q < end; q += 64) {
        asm volatile("prefetcht0 (%0)" :: "r"(q));
    }
    pthread_barrier_wait(&g_bar);
    for (int pass = 0; pass < 3; pass++) {
        pthread_barrier_wait(&g_bar);
        double t0 = now();
        for (const uint8_t *q = p; q < end; q += 64) {
            const uint64_t *w = (const uint64_t *) q;
            acc += w[0] + w[1] + w[2] + w[3] + w[4] + w[5] + w[6] + w[7];
        }
        pthread_barrier_wait(&g_bar);
        if (tid == 0 && pass == 2) g_pass_s = now() - t0;
    }
    if (acc == 0x1234567) fprintf(stderr, "x");
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s file bytes threads [madv]\n", argv[0]); return 1; }
    const char *path = argv[1];
    g_len = strtoull(argv[2], NULL, 0);
    g_threads = atoi(argv[3]);
    int madv = argc > 4 && strcmp(argv[4], "madv") == 0;
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror("open"); return 1; }
    struct stat st;
    fstat(fd, &st);
    if ((off_t) g_len > st.st_size) g_len = st.st_size;
    g_base = mmap(NULL, g_len, PROT_READ, MAP_SHARED, fd, 0);
    if (g_base == MAP_FAILED) { perror("mmap"); return 1; }
    if (madv) {
        int r = madvise((void *) g_base, g_len, MADV_HUGEPAGE);
        fprintf(stderr, "madvise(HUGEPAGE) rc=%d\n", r);
    }
    pthread_barrier_init(&g_bar, NULL, g_threads);
    pthread_t th[256];
    double t0 = now();
    for (long i = 0; i < g_threads; i++) pthread_create(&th[i], NULL, worker, (void *) i);
    for (int i = 0; i < g_threads; i++) pthread_join(th[i], NULL);
    double wall = now() - t0;
    printf("stream_file bytes=%.2f GB threads=%d madv=%d pass_s=%.4f GBps=%.2f total_wall=%.2f s\n",
           g_len / 1e9, g_threads, madv, g_pass_s, g_len / g_pass_s / 1e9, wall);
    return 0;
}
