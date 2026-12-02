#pragma once
// Continuum fork (THE-FORK-ON-SAGE.md lane 1, "a stream's own cells are virtual memory"): a memory's own tensors
// (attention KV, recurrent state) placed in a region of virtual memory the device wraps, so an unbound stream or the
// unwritten tail of a window costs no physical memory. Every memory allocates through `llama_memory_bufs::emplace`;
// its one hook calls `emplace_cells` here. Reuses the device's own wrap of host memory
// (`ggml_backend_dev_buffer_from_host_ptr`, as llama-persona-view does for a mind's storage) and the region owner.
#include "region.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"

struct llama_memory_bufs;

namespace llama_paging {

enum class cells_outcome {
    placed,              // every tensor placed in a region the device wraps
    device_cannot_wrap,  // the device of the buffer type does not wrap host memory (CUDA): its cells are its own allocation
    nothing_to_place,    // the context holds no bytes
    refused_reservation, // the host refused the region
    refused_wrap,        // the device refused to wrap the region
    refused_layout,      // a tensor did not fit the region or the device refused its address
};

const char * name(cells_outcome outcome);

// The tensors of `ctx` placed in a fresh region the device of `buft` wraps, each at the size `buft` gives it (the
// kernels' padding) and its alignment; nothing is cleared, since an untouched page reads as zero. On `placed`, `mem`
// and `buf` own the region and the device's buffer over it.
cells_outcome place_cells(ggml_context * ctx, ggml_backend_buffer_type_t buft, region & mem, ggml_backend_buffer_ptr & buf);

// The memory's allocation hook: the buffer placed, owned by `bufs`, or nullptr when the device cannot wrap host memory
// or the context holds nothing (the memory allocates as upstream does). Any other refusal throws, naming it.
ggml_backend_buffer_t emplace_cells(llama_memory_bufs & bufs, ggml_context_ptr & ctx, ggml_backend_buffer_type_t buft, const char * name);

} // namespace llama_paging
