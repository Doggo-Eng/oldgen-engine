// SPDX-License-Identifier: MIT
// Ported from xero00000/expert-streaming-engine 0fea00689 (v2.8.1), MIT,
// ggml/src/ggml-cuda.cu (ggml_cuda_vmm_slab: create/resize/mapped/destroy using
// CUDA VMM cuMemAddressReserve / cuMemCreate / cuMemMap / cuMemUnmap).
// See THIRD_PARTY_PORTS.md.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ese_vmm_slab ese_vmm_slab;

// Reserve max_bytes of device VA on `device`, map initial_bytes of physical memory.
ese_vmm_slab * ese_vmm_slab_create(int device, size_t max_bytes, size_t initial_bytes, void ** out_ptr);
// Grow or shrink the mapping in place: granularity-sized cuMemCreate/cuMemMap or cuMemUnmap,
// zero PCIe bytes, VA stays valid. Returns 1 on success, 0 on failure.
int            ese_vmm_slab_resize(ese_vmm_slab * slab, size_t new_bytes);
size_t         ese_vmm_slab_mapped(const ese_vmm_slab * slab);
size_t         ese_vmm_slab_reserved(const ese_vmm_slab * slab);
void           ese_vmm_slab_destroy(ese_vmm_slab * slab);

#ifdef __cplusplus
}
#endif
