#include "llama-og1-portability.h"

#include <algorithm>

namespace og1 {

namespace {
constexpr size_t MIB = 1024ull * 1024ull;
constexpr size_t GIB = 1024ull * MIB;
} // namespace

tp1_policy tp1_policy_for(int n_devices, bool tensor_split_requested) {
    tp1_policy p = {};
    p.tp = n_devices <= 1 ? 1 : n_devices;
    p.split_mode = "layer";
    if (n_devices <= 1) {
        // No 2-GPU-only setting may silently default on n_gpu == 1.
        p.all_reduce          = false;
        p.peer_access         = false;
        p.second_device_stream = false;
        p.tensor_split        = false;
        p.reason = tensor_split_requested ? "tp1_forced_layer_split" : "tp1_single_device";
    } else {
        p.all_reduce          = tensor_split_requested;
        p.peer_access         = tensor_split_requested;
        p.second_device_stream = true;
        p.tensor_split        = tensor_split_requested;
        p.split_mode = tensor_split_requested ? "tensor" : "layer";
        p.reason = tensor_split_requested ? "multi_device_tensor_split" : "multi_device_layer_split";
    }
    return p;
}

size_t ring_headroom_mib() {
    // graph_reserve compute buffer + LFU hot-expert slab need room beside the ring.
    return 512;
}

size_t capped_total_bytes(size_t total_bytes, size_t cap_mib) {
    if (cap_mib == 0) {
        return total_bytes;
    }
    return std::min(total_bytes, cap_mib * MIB);
}

size_t ring_mib_from_vram(size_t free_bytes, size_t total_bytes) {
    // "auto-size from free VRAM": free reflects other processes (a squatter or a
    // resident serve) and any cap simulation; total is only a sanity ceiling.
    size_t usable = free_bytes;
    if (total_bytes > 0) {
        usable = std::min(usable, total_bytes);
    }
    size_t ring_mib;
    // 16 GB parts report 16376 MiB (15.99 GiB), not 16 GiB: tier edges are
    // deliberately below the nominal card sizes.
    if (usable < 7ull * GIB) {
        ring_mib = 64;    // 6 GB laptop GPUs (and 6 GiB cap simulations)
    } else if (usable < 15ull * GIB) {
        ring_mib = 128;   // 8-12 GB laptop GPUs
    } else {
        ring_mib = 256;   // 16+ GB
    }
    // Never let the ring crowd out graph_reserve / the LFU cache. A 6 GiB cap
    // with 5.5 GiB free still fits 64 MiB comfortably; a nearly-full device
    // falls down the ladder instead of failing cudaMalloc at graph_reserve.
    const size_t headroom = ring_headroom_mib() * MIB;
    while (ring_mib > 16 && usable < (ring_mib * MIB) + headroom) {
        ring_mib /= 2;
    }
    if (usable < (ring_mib * MIB) + headroom) {
        return 0; // disable the ring rather than OOM graph_reserve
    }
    return ring_mib;
}

const char * ring_tier_name(size_t ring_mib) {
    if (ring_mib == 64)  return "6GB_64MiB";
    if (ring_mib == 128) return "8-12GB_128MiB";
    if (ring_mib == 256) return "16GB+_256MiB";
    if (ring_mib == 0)   return "disabled_low_vram";
    return "custom";
}

bool cap_ok(size_t peak_bytes, size_t cap_bytes) {
    return cap_bytes == 0 || peak_bytes <= cap_bytes;
}

} // namespace og1
