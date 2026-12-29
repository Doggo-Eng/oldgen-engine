// SPDX-License-Identifier: MIT
// Ported from xero00000/expert-streaming-engine 0fea00689 (v2.8.1), MIT,
// ggml/src/ggml-cuda/reduce.cu (ese_host_allreduce_ring, k_host_allreduce_mapped).
// See THIRD_PARTY_PORTS.md.
#pragma once

#include <stdint.h>
#include <stddef.h>
#include <cuda_runtime.h>

#ifdef __cplusplus
extern "C" {
#endif

// dtype codes: 0 = float, 1 = half (F16), 2 = bfloat16 (nv_bfloat16)
#define ESE_AR_F32 0
#define ESE_AR_F16 1
#define ESE_AR_BF16 2

// <= 64 KiB per device per slot ring (ESE_HOST_AR_MAX_BYTES)
#define ESE_HOST_AR_MAX_BYTES 65536

// One low-latency all-reduce of `nelem` elements of `dtype` on `device` (rank among `nranks`).
// The kernel writes this rank's copy into the mapped pinned ring slot, publishes the
// arrival sequence number, spins on the peers' flags, then sums all ranks in one
// PCIe round trip. Returns 0 on success. `seq` must strictly increase per call.
int ese_host_allreduce(int device, int rank, int nranks, void * buf, int nelem, int dtype,
                       uint32_t seq, cudaStream_t stream);

// Test hook: false until the ring is allocated; true after a successful ensure_init.
int ese_host_allreduce_ready(void);

#ifdef __cplusplus
}
#endif
