#include "common-context.cuh"

#include <atomic>
#include <memory>
#include <utility>
#include <vector>

// internal ops (custom ops without a function, see ggml_custom_4d)

bool ggml_cuda_internal_op_supported(const ggml_tensor * op);

// false if the node is not an internal op of this backend
bool ggml_cuda_op_internal(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// internal ops that run on side streams next to the nodes after them, per backend context
struct ggml_cuda_internal_async {
    cudaStream_t streams[5] = {};
    cudaEvent_t  event      = nullptr;
    cudaEvent_t  event_call = nullptr; // the arguments of the last host call are in host memory

    std::vector<const ggml_tensor *> fills; // copies that did not join yet, in turn on the first streams
    std::vector<const ggml_tensor *> books; // book ops that did not join yet, on the stream after them
    std::vector<const ggml_tensor *> calls; // host calls that did not join yet, on the last stream

    // a host call waits on a thread of the CUDA runtime until a thread of the application has called its function:
    // the thread that queues the graph, or the one that waits for the backend (see ggml_cuda_internal_async_serve)
    struct host_request {
        ggml_cuda_internal_async * as;
        void (*fn)(void *);
        void * user;
        std::atomic<int64_t> n_served{0};
    };
    std::vector<std::unique_ptr<host_request>>      requests; // of all the host calls of the context, the captured graphs keep them
    std::atomic<host_request *>                     pending{nullptr};
    std::vector<std::pair<host_request *, int64_t>> waits;    // of calls: n_served of the request after the call, -1 if the call is captured

    struct {
        bool         initialized  = false;
        size_t       half_bytes   = 0;
        void *       dev_buf      = nullptr;
        void *       host_buf     = nullptr;
        bool         host_pinned  = false;
        cudaStream_t stream_h2d   = nullptr;
        cudaEvent_t  ev_h2d[2]    = {};
        cudaEvent_t  ev_d2d[2]    = {};
        int          cur_half     = 0;
        size_t       total_bytes  = 0;
        size_t       total_chunks = 0;
        // OG-4.1: CUDA VMM slab behind dev_buf when GGML_ESE_VMM_RECLAIM=1,
        // so post-prefill scratch reclaim is an in-place unmap (0 PCIe bytes).
        void       * vmm_slab     = nullptr;
    } prefill_ring;

    ~ggml_cuda_internal_async();
};

bool ggml_cuda_prefill_ring_init(ggml_backend_t backend, size_t ring_bytes);
void ggml_cuda_prefill_ring_free(ggml_backend_t backend);
bool ggml_cuda_prefill_ring_copy(ggml_backend_t backend, const void * host_src, struct ggml_tensor * dst, size_t dst_offset, size_t size_bytes);

// true while such an op did not join, a CUDA graph capture cannot end before
bool ggml_cuda_internal_async_open(const ggml_backend_cuda_context & ctx);

// before a node is computed: its stream waits for the side ops that the node depends on, for all of them if node is NULL
void ggml_cuda_internal_async_join(ggml_backend_cuda_context & ctx, const ggml_tensor * node);

// true if the node reads the result of a side op that did not join yet
bool ggml_cuda_internal_async_reads(const ggml_backend_cuda_context & ctx, const ggml_tensor * node);

// before the backend waits for its stream: call the functions of the host calls of the stream, until it is idle
void ggml_cuda_internal_async_serve(ggml_backend_cuda_context & ctx);
