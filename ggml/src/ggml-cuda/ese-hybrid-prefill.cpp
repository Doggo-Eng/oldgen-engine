// SPDX-License-Identifier: MIT
// Ported from xero00000/expert-streaming-engine 0fea00689 (v2.8.1), MIT,
// ggml/src/ggml-cuda/expert-cache-gpu.cu (hybrid_cpu_worker::init thread default and
// the time-budgeted Zipf prefill split in the hybrid prefill hook). The two P620
// deviations are marked P620-FIX below; see THIRD_PARTY_PORTS.md.
#include "ese-hybrid-prefill.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include <sched.h>
#include <unistd.h>
#include <sys/syscall.h>
#include <linux/mempolicy.h>

extern "C" {

// P620-FIX (a): uncapped worker default. Upstream: min(15, n_phys-1), env clamp 32.
int ese_hybrid_cpu_threads(void) {
    static int cached = -1;
    if (cached > 0) return cached;
    // physical core count from /proc/cpuinfo (physical id, core id)
    unsigned n_phys = 0;
    {
        FILE * f = fopen("/proc/cpuinfo", "r");
        if (f != nullptr) {
            char line[256];
            long phys = -1, core = -1;
            std::vector<unsigned long long> keys;
            while (fgets(line, sizeof(line), f) != nullptr) {
                if (strncmp(line, "physical id", 11) == 0) {
                    const char * c = strchr(line, ':');
                    phys = c ? strtol(c + 1, nullptr, 10) : -1;
                } else if (strncmp(line, "core id", 7) == 0) {
                    const char * c = strchr(line, ':');
                    core = c ? strtol(c + 1, nullptr, 10) : -1;
                } else if (line[0] == '\n' && phys >= 0 && core >= 0) {
                    keys.push_back(((unsigned long long) (phys & 0xffff) << 32) | (unsigned long long) (core & 0xffff));
                    phys = -1;
                    core = -1;
                }
            }
            fclose(f);
            std::sort(keys.begin(), keys.end());
            keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
            n_phys = (unsigned) keys.size();
        }
    }
    if (n_phys == 0) {
        const unsigned hw = std::thread::hardware_concurrency();
        n_phys = hw > 2u ? hw / 2u : 4u;
    }
    unsigned default_nt = n_phys >= 8u ? std::min<unsigned>(63u, n_phys - 1u) : std::max<unsigned>(4u, n_phys);
    int n_threads = (int) default_nt;
    if (const char * e = std::getenv("ESE_EXPERT_HYBRID_THREADS")) {
        const int v = std::atoi(e);
        if (v >= 1 && v <= 63) n_threads = v;   // P620-FIX: clamp raised 32 -> 63
    }
    cached = n_threads;
    return cached;
}

// P620-FIX (b): runtime-measured NUMA-interleaved host gather bandwidth.
// ESE hardcodes cpu_bw = fast_pcie_pf ? 22.0 : 30.0 GB/s; the P620's 3995WX is NPS2 and
// measures ~150 GB/s interleaved (80.6 GB/s if the table lands on one node only).
static int ese_online_nodes() {
    FILE * f = fopen("/sys/devices/system/node/online", "r");
    if (f == nullptr) return 1;
    char buf[256] = {};
    if (fgets(buf, sizeof(buf), f) == nullptr) {
        fclose(f);
        return 1;
    }
    fclose(f);
    // "0-1" / "0" / "0,2"
    int n = 0;
    char * p = buf;
    while (*p != '\0') {
        char * end = nullptr;
        long a = strtol(p, &end, 10);
        if (end == p) {
            ++p;
            continue;
        }
        long b = a;
        if (*end == '-') {
            b = strtol(end + 1, &end, 10);
        }
        if (a >= 0 && b >= a) n += (int) (b - a + 1);
        p = end;
    }
    return n > 0 ? n : 1;
}

double ese_measure_host_gather_gbps(void) {
    static double cached = -1.0;
    if (cached > 0.0) return cached;

    const int n_nodes = ese_online_nodes();
    // Interleave this thread's allocations over every online node; workers inherit the
    // policy because they are created after the call.
#if defined(SYS_set_mempolicy) || defined(__NR_set_mempolicy)
    if (n_nodes > 1) {
        unsigned long nodemask[4] = { 0, 0, 0, 0 };
        for (int i = 0; i < n_nodes && i < 256; ++i) {
            nodemask[i / 64] |= 1UL << (i % 64);
        }
        const int maxnode = n_nodes < 64 ? 64 : (n_nodes + 63) / 64 * 64;
        (void) syscall(SYS_set_mempolicy, MPOL_INTERLEAVE, nodemask, (unsigned long) maxnode);
    }
#endif

    const size_t total = 1024ull * 1024 * 1024; // 1 GiB, >> 256 MiB L3 on the 3995WX
    void * raw = nullptr;
    if (posix_memalign(&raw, 2u << 20, total) != 0 || raw == nullptr) {
        cached = 30.0; // upstream fallback constant, stated in the receipt
        return cached;
    }
    uint8_t * buf = static_cast<uint8_t *>(raw);
    const int n_threads = ese_hybrid_cpu_threads();
    // first touch, round-robin over threads so both NUMA nodes get pages
    for (size_t off = 0; off < total; off += 4096) {
        buf[off] = 1;
    }
    for (int rep = 0; rep < 3; ++rep) {
        // P620-FIX: start barrier. Without it the early threads finish while the
        // pool is still being spawned, before t0, and the measured interval covers
        // only the tail of the work (the 622 GB/s reading).
        std::atomic<bool> go{false};
        std::vector<std::thread> pool;
        pool.reserve(n_threads);
        for (int t = 0; t < n_threads; ++t) {
            pool.emplace_back([buf, total, t, n_threads, &go]() {
                const size_t chunk = (total / (size_t) n_threads) & ~(size_t) 15;
                const uint8_t * p = buf + (size_t) t * chunk;
                const uint8_t * end = p + chunk;
                // P620-FIX: touch the whole 64 B line. The upstream probe read 16 B
                // per line but divided the full buffer by the time, reporting 4x the
                // real bandwidth (622 GB/s on a ~150 GB/s box).
                uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                while (!go.load(std::memory_order_acquire)) {
                }
                for (const uint8_t * q = p; q + 64 <= end; q += 64) {
                    a0 += *(const uint64_t *) (q);
                    a1 += *(const uint64_t *) (q + 16);
                    a2 += *(const uint64_t *) (q + 32);
                    a3 += *(const uint64_t *) (q + 48);
                    a0 += *(const uint64_t *) (q + 8);
                    a1 += *(const uint64_t *) (q + 24);
                    a2 += *(const uint64_t *) (q + 40);
                    a3 += *(const uint64_t *) (q + 56);
                }
                const uint64_t acc = a0 + a1 + a2 + a3;
                if (acc == 0xdeadbeefcafef00dULL) {
                    static volatile uint64_t sink;
                    sink = acc;
                }
            });
        }
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        go.store(true, std::memory_order_release);
        for (auto & th : pool) th.join();
        clock_gettime(CLOCK_MONOTONIC, &t1);
        const double s = (double) (t1.tv_sec - t0.tv_sec) + 1e-9 * (double) (t1.tv_nsec - t0.tv_nsec);
        const double gbps = (double) total / (s * 1e9);
        if (gbps > cached) cached = gbps;
    }
    free(raw);
    if (!(cached > 0.0)) cached = 30.0;
    return cached;
}

// Time-budgeted Zipf split, ESE expert-cache-gpu.cu ~10263-10300 with cpu_bw measured.
double ese_prefill_cpu_share(const uint32_t * counts, int n_expert, uint64_t expert_total_bytes,
                             double gpu_stream_gbps, int64_t n_embd, int64_t n_ff) {
    if (counts == nullptr || n_expert <= 0 || expert_total_bytes == 0 || gpu_stream_gbps <= 0.0) {
        return 0.0;
    }
    // candidates: experts routed at least once in this ubatch, ascending count
    std::vector<uint32_t> cands;
    cands.reserve((size_t) n_expert);
    double total_routes = 0.0;
    for (int e = 0; e < n_expert; ++e) {
        if (counts[e] > 0u) {
            cands.push_back(counts[e]);
            total_routes += (double) counts[e];
        }
    }
    if (cands.size() < 4u) {
        return 0.0; // ESE: `if (chosen.size() >= 4u)` starts the CPU job at all
    }
    std::sort(cands.begin(), cands.end());

    const double cpu_bw_gbps   = ese_measure_host_gather_gbps();   // P620-FIX (b)
    const double cpu_gflops_th = 16.0e3;                           // ESE: fast_pcie ? 6.0e3 : 16.0e3
    const double cpu_budget_frac = 0.72;                           // ESE: fast_pcie ? 0.55 : 0.72
    const int    n_threads     = ese_hybrid_cpu_threads();         // P620-FIX (a)

    const double t_gpu_per_exp_us = (double) expert_total_bytes / (std::max(gpu_stream_gbps, 1.0) * 1e3);
    const double t_cpu_base_us    = (double) expert_total_bytes / (cpu_bw_gbps * 1e3);
    const double t_cpu_tok_us     = (double) (n_embd * n_ff * 3) /
                                    (std::max<double>(1.0, (double) n_threads) * cpu_gflops_th);

    double t_gpu_rem  = (double) cands.size() * t_gpu_per_exp_us;
    double t_cpu_tot  = 0.0;
    size_t n_gpu_rem  = cands.size();
    size_t n_chosen   = 0;
    for (const uint32_t cnt : cands) {
        if (n_gpu_rem <= 1u) break;
        const double add_cpu = t_cpu_base_us + (double) cnt * t_cpu_tok_us;
        if (t_cpu_tot + add_cpu > cpu_budget_frac * (t_gpu_rem - t_gpu_per_exp_us)) {
            break;
        }
        t_cpu_tot += add_cpu;
        t_gpu_rem -= t_gpu_per_exp_us;
        n_gpu_rem--;
        n_chosen++;
    }
    if (n_chosen < 4u) {
        return 0.0;
    }
    // share of the routed expert bytes the CPU lane takes: chosen experts / all routed experts
    return (double) n_chosen / (double) cands.size();
}

} // extern "C"
