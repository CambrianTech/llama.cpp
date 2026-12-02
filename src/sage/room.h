// room: what a bounded queue's producers wait on when it is full, measured.
// Mirrors the bounded-intake backpressure of continuum-sage `dataflow::Stream` (core/continuum-sage/src/dataflow/),
// where a producer awaits capacity. Not reusable directly: Rust awaits on a tokio channel; here a thread parks on a
// condition variable, woken by the consumer's pop (an event, never a timeout).
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>

namespace llama_sage {

struct stream_stats {
    uint64_t pushed  = 0;
    uint64_t waits   = 0;   // pushes that found no room
    uint64_t wait_ns = 0;   // total time producers spent waiting for room
};

class room {
public:
    // Block until `ready()` (room, or closed). Counted and timed. Dekker with freed(): the waiter count is raised
    // (seq_cst) under m_ BEFORE the predicate runs; the consumer publishes the freed cell (seq_cst) BEFORE it reads
    // the count. So either the predicate sees the room, or the consumer sees the waiter and notifies after the
    // waiter holds m_.
    template <class Ready>
    void wait(Ready ready) {
        const auto t0 = std::chrono::steady_clock::now();
        {
            std::unique_lock<std::mutex> lk(m_);
            waiters_.fetch_add(1, std::memory_order_seq_cst);
            cv_.wait(lk, ready);
            waiters_.fetch_sub(1, std::memory_order_seq_cst);
        }
        waits_.fetch_add(1, std::memory_order_relaxed);
        wait_ns_.fetch_add((uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - t0).count(), std::memory_order_relaxed);
    }
    // The consumer freed a cell (already published seq_cst): wake one waiting producer, if any.
    void freed() {
        if (waiters_.load(std::memory_order_seq_cst) > 0) {
            { std::lock_guard<std::mutex> lk(m_); }   // orders us after the waiter's predicate check
            cv_.notify_one();
        }
    }
    void wake_all() { { std::lock_guard<std::mutex> lk(m_); } cv_.notify_all(); }

    void count_push() { pushed_.fetch_add(1, std::memory_order_relaxed); }
    stream_stats stats() const {
        return { pushed_.load(std::memory_order_relaxed), waits_.load(std::memory_order_relaxed),
                 wait_ns_.load(std::memory_order_relaxed) };
    }

private:
    std::atomic<int>        waiters_{0};
    std::atomic<uint64_t>   pushed_{0}, waits_{0}, wait_ns_{0};
    std::mutex              m_;
    std::condition_variable cv_;
};

} // namespace llama_sage
