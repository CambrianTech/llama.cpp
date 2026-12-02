#pragma once
// Continuum fork (THE-FORK-ON-SAGE.md lane 1; UNIFIED-PAGING.md "Regions and blocks"): an anonymous region of virtual
// memory, owned for its lifetime. The OS commits a page when it is first written and reads an untouched page as zero,
// so cells held in a region cost physical memory only where a mind wrote. It is the C++ half of continuum-blocks'
// `Region` with host backing (Rust), which cannot cross the ggml allocation boundary.
#include <cstddef>

namespace llama_paging {

class region {
public:
    // A region of at least `bytes`, rounded up to the host's page; empty() when the host refused it.
    static region reserve(size_t bytes);

    region() = default;
    region(region && other) noexcept;
    region & operator=(region && other) noexcept;
    region(const region &) = delete;
    region & operator=(const region &) = delete;
    ~region();

    void * base() const { return base_; }
    size_t bytes() const { return bytes_; }
    bool empty() const { return base_ == nullptr; }

private:
    region(void * base, size_t bytes) : base_(base), bytes_(bytes) {}
    void release();

    void * base_ = nullptr;
    size_t bytes_ = 0;
};

} // namespace llama_paging
