// OG-L1: single-GPU / DDR4 laptop portability policy.
// Pure C++ with no ggml/CUDA dependency so it can be unit-tested off-GPU.
#pragma once

#include <cstddef>
#include <cstdint>

namespace og1 {

// What the engine is allowed to do when only one GPU is present.
struct tp1_policy {
    int         tp;                 // tensor-parallel degree: 1
    bool        all_reduce;         // NCCL / internal all-reduce
    bool        peer_access;        // cudaDeviceEnablePeerAccess / cudaMemcpyPeer
    bool        second_device_stream; // a stream owned by another device
    bool        tensor_split;       // LLAMA_SPLIT_MODE_TENSOR sharding
    const char * split_mode;
    const char * reason;
};

// n_devices == 1 disables every 2-GPU-only setting; n_devices > 1 keeps the
// caller's tensor-split request untouched (OG-3.2's --tp 2 lane).
tp1_policy tp1_policy_for(int n_devices, bool tensor_split_requested);

// VRAM-adaptive PCIe ping-pong ring, sized from usable free VRAM:
//   <= 6 GiB (or < 8 GiB) -> 64 MiB, 8-12 GiB -> 128 MiB, >= 16 GiB -> 256 MiB.
// Shrinks further when free VRAM cannot hold graph_reserve + LFU headroom.
size_t ring_mib_from_vram(size_t free_bytes, size_t total_bytes);

// Apply an optional VRAM cap (MiB) to the reported total, for cap-simulation runs.
size_t capped_total_bytes(size_t total_bytes, size_t cap_mib);

const char * ring_tier_name(size_t ring_mib);

// peak_bytes is the largest device-memory occupancy seen in the run.
bool cap_ok(size_t peak_bytes, size_t cap_bytes);

// Number of MiB to keep as headroom for graph_reserve + LFU hot-expert cache.
size_t ring_headroom_mib();

} // namespace og1
