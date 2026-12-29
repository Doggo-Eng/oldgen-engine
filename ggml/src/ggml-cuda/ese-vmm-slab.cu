// SPDX-License-Identifier: MIT
// Ported from xero00000/expert-streaming-engine 0fea00689 (v2.8.1), MIT,
// ggml/src/ggml-cuda.cu ggml_cuda_vmm_slab_{create,resize,mapped_bytes,destroy}.
// Kept self-contained (cudaSetDevice + cuDeviceGetAttribute for the granule) so the
// hybrid fork does not need ESE's ggml_cuda_info() plumbing.
// See THIRD_PARTY_PORTS.md.
#include "ese-vmm-slab.cuh"

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstring>
#include <algorithm>

struct ese_vmm_slab {
    int         device         = -1;
    size_t      granularity    = 0;
    size_t      reserved_bytes = 0;
    size_t      mapped_bytes   = 0;
    CUdeviceptr base_va        = 0;
};

static size_t ese_vmm_granularity(int device, int * ok) {
    *ok = 0;
    CUdevice dev = 0;
    if (cuDeviceGet(&dev, device) != CUDA_SUCCESS) {
        return 0;
    }
    int gran = 0;
    if (cuDeviceGetAttribute(&gran, CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED, dev) != CUDA_SUCCESS) {
        return 0;
    }
    if (gran == 0) {
        return 0;
    }
    int g2 = 0;
    if (cuDeviceGetAttribute(&g2, CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED, dev) != CUDA_SUCCESS) {
        g2 = 0;
    }
    *ok = 1;
    // allocation granularity per cuMemGetAllocationGranularity
    CUmemAllocationProp prop = {};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = device;
    size_t gran_min = 0;
    if (cuMemGetAllocationGranularity(&gran_min, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS) {
        return 0;
    }
    return gran_min;
}

extern "C" ese_vmm_slab * ese_vmm_slab_create(int device, size_t max_bytes, size_t initial_bytes, void ** out_ptr) {
    if (out_ptr) *out_ptr = nullptr;
    if (cudaSetDevice(device) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    int ok = 0;
    const size_t gran = ese_vmm_granularity(device, &ok);
    if (!ok || gran == 0) {
        return nullptr;
    }
    const size_t res_bytes = ((std::max<size_t>(max_bytes, 1u) + gran - 1u) / gran) * gran;
    CUdeviceptr va = 0;
    if (cuMemAddressReserve(&va, res_bytes, 0, 0, 0) != CUDA_SUCCESS || va == 0) {
        return nullptr;
    }
    ese_vmm_slab * slab = new ese_vmm_slab();
    slab->device         = device;
    slab->granularity    = gran;
    slab->reserved_bytes = res_bytes;
    slab->mapped_bytes   = 0;
    slab->base_va        = va;
    if (initial_bytes > 0 && !ese_vmm_slab_resize(slab, initial_bytes)) {
        ese_vmm_slab_destroy(slab);
        return nullptr;
    }
    if (out_ptr) *out_ptr = reinterpret_cast<void *>(slab->base_va);
    return slab;
}

extern "C" int ese_vmm_slab_resize(ese_vmm_slab * slab, size_t new_bytes) {
    if (!slab) return 0;
    const size_t gran = slab->granularity;
    const size_t target = ((new_bytes + gran - 1u) / gran) * gran;
    if (target > slab->reserved_bytes) {
        return 0;
    }
    if (target == slab->mapped_bytes) {
        return 1;
    }
    if (cudaSetDevice(slab->device) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    size_t cur = slab->mapped_bytes;
    if (target > slab->mapped_bytes) {
        CUmemAllocationProp prop = {};
        prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id   = slab->device;
        CUmemAccessDesc access = {};
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id   = slab->device;
        access.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        while (cur < target) {
            CUmemGenericAllocationHandle handle = 0;
            if (cuMemCreate(&handle, gran, &prop, 0) != CUDA_SUCCESS) {
                goto undo;
            }
            if (cuMemMap(slab->base_va + cur, gran, 0, handle, 0) != CUDA_SUCCESS) {
                (void) cuMemRelease(handle);
                goto undo;
            }
            (void) cuMemRelease(handle);
            if (cuMemSetAccess(slab->base_va + cur, gran, &access, 1) != CUDA_SUCCESS) {
                (void) cuMemUnmap(slab->base_va + cur, gran);
                goto undo;
            }
            cur += gran;
        }
        slab->mapped_bytes = target;
        return 1;
    } else {
        while (cur > target) {
            cur -= gran;
            if (cuMemUnmap(slab->base_va + cur, gran) != CUDA_SUCCESS) {
                return 0;
            }
        }
        slab->mapped_bytes = target;
        return 1;
    }
undo:
    while (cur > slab->mapped_bytes) {
        cur -= gran;
        (void) cuMemUnmap(slab->base_va + cur, gran);
    }
    return 0;
}

extern "C" size_t ese_vmm_slab_mapped(const ese_vmm_slab * slab) {
    return slab ? slab->mapped_bytes : 0u;
}

extern "C" size_t ese_vmm_slab_reserved(const ese_vmm_slab * slab) {
    return slab ? slab->reserved_bytes : 0u;
}

extern "C" void ese_vmm_slab_destroy(ese_vmm_slab * slab) {
    if (!slab) return;
    if (slab->base_va != 0) {
        (void) cudaSetDevice(slab->device);
        while (slab->mapped_bytes > 0) {
            slab->mapped_bytes -= slab->granularity;
            (void) cuMemUnmap(slab->base_va + slab->mapped_bytes, slab->granularity);
        }
        (void) cuMemAddressFree(slab->base_va, slab->reserved_bytes);
        slab->base_va = 0;
        (void) cudaGetLastError();
    }
    delete slab;
}
