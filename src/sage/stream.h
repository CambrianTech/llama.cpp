// stream<T>: every event in order to its one subscriber, bounded, never dropped; ONE producer, ONE consumer.
// Mirrors continuum-sage `dataflow::Stream<T>` (core/continuum-sage/src/dataflow/). Not reusable directly: Rust's is an
// async channel; this is a ring a thread (a Metal completion handler, a ggml callback) can push without awaiting.
// For several producers use intake<T> (intake.h).
#pragma once

#include "room.h"

#include <atomic>
#include <functional>
#include <optional>
#include <vector>

namespace llama_sage {

// Ring with head (consumer-written) and tail (producer-written) counters. The producer writes slot[tail % cap] and
// then releases it by storing tail+1; the consumer acquires tail, so it sees the slot's value; the consumer moves the
// value out and then stores head+1 (seq_cst), which is what lets the producer reuse the slot. Each slot has exactly one
// owner at a time. The producer thread may change if hand-offs are ordered (happens-before).
template <class T>
class stream {
public:
    explicit stream(size_t capacity) : slots_(capacity < 1 ? 1 : capacity) {}

    void on_push(std::function<void()> fn) { on_push_ = std::move(fn); }   // set before the first push

    // Waits only for room. False (value not taken) if closed.
    bool push(T value) {
        for (;;) {
            if (closed_.load(std::memory_order_seq_cst)) { return false; }
            if (!full()) { break; }
            room_.wait([&] { return !full() || closed_.load(std::memory_order_seq_cst); });
        }
        const uint64_t t = tail_.load(std::memory_order_relaxed);
        slots_[t % slots_.size()] = std::move(value);
        tail_.store(t + 1, std::memory_order_release);
        room_.count_push();
        if (on_push_) { on_push_(); }
        return true;
    }

    // Never blocks. Empty -> nullopt.
    std::optional<T> pop() {
        const uint64_t h = head_.load(std::memory_order_relaxed);
        if (h == tail_.load(std::memory_order_acquire)) { return std::nullopt; }
        T v = std::move(slots_[h % slots_.size()]);
        head_.store(h + 1, std::memory_order_seq_cst);
        room_.freed();
        return v;
    }

    size_t size() const { return (size_t)(tail_.load(std::memory_order_acquire) - head_.load(std::memory_order_acquire)); }
    bool   empty() const { return size() == 0; }
    void   close() { closed_.store(true, std::memory_order_seq_cst); room_.wake_all(); }
    stream_stats stats() const { return room_.stats(); }

private:
    bool full() const { return tail_.load(std::memory_order_seq_cst) - head_.load(std::memory_order_seq_cst) >= slots_.size(); }

    std::vector<T>        slots_;
    std::atomic<uint64_t> head_{0}, tail_{0};
    std::atomic<bool>     closed_{false};
    room                  room_;
    std::function<void()> on_push_;
};

} // namespace llama_sage
