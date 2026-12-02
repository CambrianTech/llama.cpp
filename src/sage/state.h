// state<T>: the newest value with its frame number; readers never wait.
// Mirrors continuum-sage `dataflow::State<T>` (core/continuum-sage/src/dataflow/). Not reusable directly: the Rust type
// is async and Arc-based; this one is one atomic pointer swap, reclaimed by the frame epoch (epoch.h).
#pragma once

#include "epoch.h"
#include "frame.h"

#include <atomic>
#include <utility>

namespace llama_sage {

// One writer publishes; any number of readers read inside an epoch section. Changes coalesce: a reader sees the
// newest, never a queue of older ones. The new value is built BEFORE the swap; the swap is one atomic exchange.
template <class T>
class state {
public:
    explicit state(epoch & e) : epoch_(e) {}
    ~state() { delete cur_.load(std::memory_order_relaxed); }   // readers must be gone
    state(const state &) = delete;
    state & operator=(const state &) = delete;

    void publish(frame_no frame, T value) {
        auto * next = new versioned<T>{frame, std::move(value)};
        auto * old  = cur_.exchange(next, std::memory_order_seq_cst);
        if (old) { epoch_.retire(old, [](void * p) { delete static_cast<versioned<T> *>(p); }); }
    }

    // A read: the section is entered (frame recorded) BEFORE the pointer load; valid until the guard dies.
    class guard {
    public:
        guard(epoch::section s, const versioned<T> * p) : section_(std::move(s)), p_(p) {}
        const versioned<T> * get() const { return p_; }          // null before the first publication
        const versioned<T> * operator->() const { return p_; }
        explicit operator bool() const { return p_ != nullptr; }
    private:
        epoch::section       section_;
        const versioned<T> * p_;
    };
    guard read(const epoch::reader & r) const {
        epoch::section s = r.enter();
        return guard(std::move(s), cur_.load(std::memory_order_seq_cst));
    }

private:
    epoch &                     epoch_;
    std::atomic<versioned<T> *> cur_{nullptr};
};

} // namespace llama_sage
