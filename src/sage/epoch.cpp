#include "epoch.h"

#include <algorithm>

namespace llama_sage {

epoch::epoch(frame_clock & clock, size_t max_readers)
    : clock_(clock), nslots_(max_readers), slots_(new slot[max_readers]) {
    hook_ = clock_.subscribe([this](frame_no) { reclaim(); });
}

epoch::~epoch() {
    clock_.unsubscribe(hook_);   // no hook runs after this returns
    for (auto & r : retired_) { r.free_fn(r.ptr); }
}

std::optional<epoch::reader> epoch::make_reader() const {
    for (size_t i = 0; i < nslots_; i++) {
        bool expect = false;
        if (slots_[i].taken.compare_exchange_strong(expect, true, std::memory_order_acq_rel)) {
            return reader(*this, slots_[i]);
        }
    }
    return std::nullopt;
}

void epoch::retire(void * p, void (*free_fn)(void *)) {
    std::lock_guard<std::mutex> lk(m_);
    retired_.push_back({p, free_fn, clock_.now().v});
}

size_t epoch::retired_count() const {
    std::lock_guard<std::mutex> lk(m_);
    return retired_.size();
}

void epoch::reclaim() {
    uint64_t min_active = kNone;
    for (size_t i = 0; i < nslots_; i++) {
        min_active = std::min(min_active, slots_[i].active.load(std::memory_order_seq_cst));
    }
    std::vector<retired_v> dead;
    {
        std::lock_guard<std::mutex> lk(m_);
        size_t keep = 0;
        for (auto & r : retired_) {
            if (r.frame < min_active) { dead.push_back(r); } else { retired_[keep++] = r; }
        }
        retired_.resize(keep);
    }
    for (auto & r : dead) { r.free_fn(r.ptr); }   // freed outside the lock
}

} // namespace llama_sage
