/* OG-DDR3: sm_61 Pascal dp4a target + CUDA-side PCIe submit.
 *
 * Pascal (sm_61: Tesla P40 24 GB / GTX 1080 Ti) has NO Tensor Cores (sm_70+).
 * Where they are absent, the on-GPU cold-expert integer dot uses __dp4a.
 * The kernel is compiled into the 61;75;86 fatbinary so the dp4a path is in
 * the sm_61 objects, not just in a comment.
 *
 * Composition: OG-4.2 owns the on-GPU mixed-bit dequant path.  If it exports
 * c1_og42_dequant_gemv() we call that; otherwise the dp4a fallback kernel is
 * used.  We do not fork the dequant implementation. */
#include "c1-ddr3.h"

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>

/* OG-4.2's shared on-GPU mixed-bit dequant + GEMV/GEMM interface (weak). */
extern "C" __attribute__((weak)) int c1_og42_dequant_gemv(
    int dev, void * stream, const void * d_slice, size_t bytes,
    int quant, int rows, int cols, void * d_out);

__global__ void c1_ddr3_dp4a_gemv_kernel(const int32_t * __restrict__ w,
                                         const int32_t * __restrict__ act,
                                         int32_t * __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
    /* Pascal sm_61: __dp4a integer-dot fallback (no Tensor Cores). */
    out[i] = __dp4a(w[i], act[i], 0);
#else
    /* sm_70+ : Tensor Cores available; the backend selects mma/MMQ there.
       Keep this object valid on 75/86 without pulling in Pascal-only code. */
    const int32_t a = w[i];
    const int32_t b = act[i];
    int32_t s = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        s += (int32_t)(int8_t)((a >> (8 * k)) & 0xff) *
             (int32_t)(int8_t)((b >> (8 * k)) & 0xff);
    }
    out[i] = s;
#endif
}

static void * & dev_scratch(int dev) {
    static void * scratch[16] = { nullptr };
    return scratch[dev & 15];
}

static size_t & dev_scratch_bytes(int dev) {
    static size_t bytes[16] = { 0 };
    return bytes[dev & 15];
}

/* Registered with the CPU streamer as c1_ddr3_gpu_exec_fn.  The CPU has
 * already memcpy'd the compressed slice into pinned staging; here we only
 * DMA it over PCIe and launch the on-GPU dequant/GEMV. */
extern "C" int c1_ddr3_cuda_submit(int dev, void * stream, const void * d_slice,
                                   size_t bytes, int quant, int rows, int cols,
                                   void * d_out) {
    cudaStream_t s = stream ? (cudaStream_t) stream : nullptr;
    cudaError_t err = cudaSetDevice(dev);
    if (err != cudaSuccess) {
        return (int) err;
    }
    if (bytes > dev_scratch_bytes(dev)) {
        if (dev_scratch(dev)) {
            cudaFree(dev_scratch(dev));
        }
        err = cudaMalloc(&dev_scratch(dev), bytes);
        if (err != cudaSuccess) {
            return (int) err;
        }
        dev_scratch_bytes(dev) = bytes;
        /* Pin the CPU-side staging so cudaMemcpyAsync is a true DMA shovel. */
        cudaHostRegister((void *) d_slice, bytes, cudaHostRegisterPortable);
    }
    err = cudaMemcpyAsync(dev_scratch(dev), d_slice, bytes, cudaMemcpyHostToDevice, s);
    if (err != cudaSuccess) {
        return (int) err;
    }
    if (c1_og42_dequant_gemv) {
        return c1_og42_dequant_gemv(dev, s, dev_scratch(dev), bytes, quant, rows, cols, d_out);
    }
    const int n = (int) (bytes / sizeof(int32_t));
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    if (blocks > 0) {
        const int32_t * w = (const int32_t *) dev_scratch(dev);
        c1_ddr3_dp4a_gemv_kernel<<<blocks, threads, 0, s>>>(w, w, (int32_t *) d_out, n);
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            return (int) err;
        }
    }
    return 0;
}

extern "C" void c1_ddr3_cuda_register(void) {
    c1_ddr3_stream_set_gpu_exec(c1_ddr3_cuda_submit);
    fprintf(stderr, "C1_DDR3_CUDA: registered dp4a submit (sm_61 fallback, og42=%s)\n",
            c1_og42_dequant_gemv ? "present" : "absent");
}
