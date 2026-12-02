#pragma once
// Continuum fork (THE-FORK-ON-SAGE.md lane 1): how a memory's own cells were actually allocated, reported to the
// placer so its charge follows the allocation and never the ownership (Codex, 2026-12-02). Mirrors the Rust
// descriptor the serving budget carries (`HostBudget`); the numbers are the C API's (`llama_persona_cells_policy`).
#include <algorithm>
#include <cstdint>

namespace llama_paging {

enum class cells_policy : int32_t {
    none            = 0, // the memory allocated no cells
    lazy_host       = 1, // a host region the device wraps, committed page by page on write (macOS, Linux)
    committed_host  = 2, // a host region the device wraps, charged in full at reservation (Windows)
    physical_device = 3, // the device's own allocation, resident in full (CUDA, a device that cannot wrap host memory)
};

// A memory over several buffers costs as its most committed one.
inline cells_policy fold(cells_policy a, cells_policy b) {
    return static_cast<cells_policy>(std::max(static_cast<int32_t>(a), static_cast<int32_t>(b)));
}

} // namespace llama_paging
