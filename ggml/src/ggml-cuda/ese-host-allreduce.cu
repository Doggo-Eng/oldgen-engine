// SPDX-License-Identifier: MIT
// Ported from xero00000/expert-streaming-engine 0fea00689 (v2.8.1), MIT,
// ggml/src/ggml-cuda/reduce.cu: ese_host_allreduce_ring + k_host_allreduce_mapped (verbatim
// kernel body; the host launcher here is the OldGen C ABI).
// See THIRD_PARTY_PORTS.md.
#include "ese-host-allreduce.cuh"

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstring>
#include <mutex>
#include <type_traits>

static constexpr int ESE_HOST_AR_SLOTS = 4;
static constexpr int ESE_HOST_AR_MAX_DEVS = 8;
static constexpr size_t ESE_AR_MAX_BYTES = 65536; // 64 KiB per device per slot

struct ese_host_allreduce_ring {
    uint8_t * host_data  = nullptr;
    uint32_t * host_flags = nullptr;
    uint32_t   seq       = 0;
    bool       ready     = false;
    int        nranks    = 0;
    void *     dev_data[ESE_HOST_AR_MAX_DEVS]  = {};
    void *     dev_flags[ESE_HOST_AR_MAX_DEVS] = {};
    std::mutex mtx;

    bool ensure_init(int nranks_want) {
        if (ready) return true;
        std::lock_guard<std::mutex> lock(mtx);
        if (ready) return true;
        const size_t data_bytes = (size_t) ESE_HOST_AR_SLOTS * ESE_HOST_AR_MAX_DEVS * ESE_AR_MAX_BYTES;
        const size_t flag_bytes = (size_t) ESE_HOST_AR_MAX_DEVS * sizeof(uint32_t);
        cudaError_t e1 = cudaHostAlloc((void **) &host_data, data_bytes, cudaHostAllocMapped | cudaHostAllocPortable);
        if (e1 != cudaSuccess) {
            host_data = nullptr;
            (void) cudaGetLastError();
            return false;
        }
        cudaError_t e2 = cudaHostAlloc((void **) &host_flags, flag_bytes, cudaHostAllocMapped | cudaHostAllocPortable);
        if (e2 != cudaSuccess) {
            (void) cudaGetLastError();
            cudaFreeHost(host_data);
            host_data = nullptr;
            host_flags = nullptr;
            return false;
        }
        std::memset(host_flags, 0, flag_bytes);
        nranks = nranks_want;
        ready = true;
        return true;
    }
};

static ese_host_allreduce_ring & ese_get_host_allreduce_ring() {
    static ese_host_allreduce_ring ring;
    return ring;
}

template <typename T>
static __global__ void k_host_allreduce_mapped(
        T * __restrict__ local_buf,
        uint8_t * __restrict__ ring_slot_base,
        volatile uint32_t * __restrict__ arrival_flags,
        int rank,
        int nhave,
        int nelem,
        uint32_t seq) {
    T * my_slot = reinterpret_cast<T *>(ring_slot_base + (size_t) rank * ESE_AR_MAX_BYTES);
    for (int i = threadIdx.x; i < nelem; i += blockDim.x) {
        my_slot[i] = local_buf[i];
    }
    __syncthreads();
    __threadfence_system();

    if (threadIdx.x == 0) {
        arrival_flags[rank] = seq;
        __threadfence_system();
        for (int p = 0; p < nhave; ++p) {
            if (p == rank) continue;
            while (arrival_flags[p] < seq) {
#if __CUDA_ARCH__ >= 700
                __nanosleep(64);
#endif
            }
        }
        __threadfence_system();
    }
    __syncthreads();

    for (int i = threadIdx.x; i < nelem; i += blockDim.x) {
        float acc = 0.0f;
        for (int p = 0; p < nhave; ++p) {
            const T * peer_slot = reinterpret_cast<const T *>(ring_slot_base + (size_t) p * ESE_AR_MAX_BYTES);
            acc += (float) peer_slot[i];
        }
        if constexpr (std::is_same_v<T, nv_bfloat16>) {
            local_buf[i] = __float2bfloat16(acc);
        } else if constexpr (std::is_same_v<T, half>) {
            local_buf[i] = __float2half(acc);
        } else {
            local_buf[i] = acc;
        }
    }
}

extern "C" int ese_host_allreduce_ready(void) {
    return ese_get_host_allreduce_ring().ready ? 1 : 0;
}

extern "C" int ese_host_allreduce(int device, int rank, int nranks, void * buf, int nelem, int dtype,
                                  uint32_t seq, cudaStream_t stream) {
    if (buf == nullptr || nelem <= 0 || nranks <= 0 || nranks > ESE_HOST_AR_MAX_DEVS || rank < 0 || rank >= nranks) {
        return -1;
    }
    const size_t elem = dtype == ESE_AR_F32 ? sizeof(float) : (dtype == ESE_AR_F16 ? sizeof(half) : sizeof(nv_bfloat16));
    if ((size_t) nelem * elem > ESE_AR_MAX_BYTES) {
        return -2;
    }
    ese_host_allreduce_ring & ring = ese_get_host_allreduce_ring();
    if (!ring.ensure_init(nranks)) {
        return -3;
    }
    if (device < 0 || device >= ESE_HOST_AR_MAX_DEVS) {
        return -4;
    }
    if (ring.dev_data[device] == nullptr) {
        if (cudaHostGetDevicePointer(&ring.dev_data[device], ring.host_data, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            return -5;
        }
        if (cudaHostGetDevicePointer(&ring.dev_flags[device], ring.host_flags, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            return -6;
        }
    }
    uint8_t * d_base = reinterpret_cast<uint8_t *>(ring.dev_data[device]);
    volatile uint32_t * d_flags = reinterpret_cast<volatile uint32_t *>(ring.dev_flags[device]);
    switch (dtype) {
        case ESE_AR_F32:
            k_host_allreduce_mapped<float><<<1, 256, 0, stream>>>(
                    reinterpret_cast<float *>(buf), d_base, d_flags, rank, nranks, nelem, seq);
            break;
        case ESE_AR_F16:
            k_host_allreduce_mapped<half><<<1, 256, 0, stream>>>(
                    reinterpret_cast<half *>(buf), d_base, d_flags, rank, nranks, nelem, seq);
            break;
        case ESE_AR_BF16:
            k_host_allreduce_mapped<nv_bfloat16><<<1, 256, 0, stream>>>(
                    reinterpret_cast<nv_bfloat16 *>(buf), d_base, d_flags, rank, nranks, nelem, seq);
            break;
        default:
            return -7;
    }
    if (cudaGetLastError() != cudaSuccess) {
        (void) cudaGetLastError();
        return -8;
    }
    return 0;
}
