// Continuum fork: region.h.
#include "region.h"

#include "host.h"

#include <utility>

namespace llama_paging {

region region::reserve(size_t bytes) {
    const size_t page = host::page();
    const size_t rounded = (bytes + page - 1) / page * page;
    void * base = rounded == 0 ? nullptr : host::map_anonymous(rounded);
    return base == nullptr ? region() : region(base, rounded);
}

region::region(region && other) noexcept
    : base_(std::exchange(other.base_, nullptr)), bytes_(std::exchange(other.bytes_, 0)) {}

region & region::operator=(region && other) noexcept {
    if (this != &other) {
        release();
        base_ = std::exchange(other.base_, nullptr);
        bytes_ = std::exchange(other.bytes_, 0);
    }
    return *this;
}

region::~region() {
    release();
}

void region::release() {
    if (base_ != nullptr) {
        host::unmap(base_, bytes_);
        base_ = nullptr;
        bytes_ = 0;
    }
}

} // namespace llama_paging
