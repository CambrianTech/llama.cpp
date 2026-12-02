// parker: one worker's eventcount: park until woken, no lost wakeup, no timeout.
// Mirrors the idle wait of continuum-sage's component worker (core/continuum-sage/src/component/worker.rs: a task
// parked on its intake). Not reusable directly: Rust parks on a tokio waker; a plain thread needs prepare/recheck/commit.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>

namespace llama_sage {

// Protocol (the owner's side): token = prepare(); recheck for work; if found cancel() and run it, else commit(token).
// A waker calls wake(): it claims a parked worker (exchange parked_ false) and bumps the epoch under the mutex. Dekker:
// the worker stores parked_ (seq_cst) before it rechecks the queues; the submitter publishes the queue bit (seq_cst)
// before it reads parked_. So either the recheck sees the task or wake() sees the parked flag; and since the token was
// read before parked_ was set, a wake that lands before commit() makes commit() return at once.
class parker {
public:
    uint64_t prepare() {
        const uint64_t token = epoch_.load(std::memory_order_seq_cst);
        parked_.store(true, std::memory_order_seq_cst);
        return token;
    }
    void cancel() { parked_.exchange(false, std::memory_order_seq_cst); }   // a claim may already be in flight: a spurious wake, harmless
    void commit(uint64_t token) {
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk, [&] { return epoch_.load(std::memory_order_seq_cst) != token; });
    }

    // Wake this worker if it is parked and nobody else has claimed it. True if this call woke it.
    bool wake() {
        if (!parked_.load(std::memory_order_seq_cst)) { return false; }
        if (!parked_.exchange(false, std::memory_order_seq_cst)) { return false; }
        bump();
        return true;
    }
    void bump() {   // also the stop wake
        { std::lock_guard<std::mutex> lk(m_); epoch_.fetch_add(1, std::memory_order_seq_cst); }
        cv_.notify_one();
    }

private:
    std::atomic<bool>       parked_{false};
    std::atomic<uint64_t>   epoch_{0};
    std::mutex              m_;   // this worker's own; contended only by wakers of this worker
    std::condition_variable cv_;
};

} // namespace llama_sage
