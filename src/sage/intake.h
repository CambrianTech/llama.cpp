// intake<T>: a component's bounded input queue; MANY producers, ONE consumer, ordered, never dropping.
// Mirrors the bounded mpsc intake of continuum-sage `Component` (core/continuum-sage/src/component/delivered.rs,
// worker.rs), where producers await room in order. Not reusable directly: that is a tokio channel; a fork thread must
// push from a native callback.
#pragma once

#include "room.h"

#include <atomic>
#include <functional>
#include <memory>
#include <optional>

namespace llama_sage {

// Vyukov's bounded queue. Each cell has a sequence number: a producer claims position pos by CAS on enq_, writes the
// cell, then releases it by storing seq = pos+1; the consumer reads a cell whose seq == pos+1, moves the value out,
// and frees the cell by storing seq = pos+cap. A cell has exactly one owner between those stores. Order: one
// producer's values arrive in its order (it claims increasing positions); across producers, claim order. Capacity is
// rounded up to a power of two, minimum 2.
template <class T>
class intake {
    struct cell { std::atomic<uint64_t> seq; T val; };

public:
    explicit intake(size_t capacity) {
        cap_ = 2; while (cap_ < capacity) { cap_ <<= 1; }
        cells_.reset(new cell[cap_]);
        for (uint64_t i = 0; i < cap_; i++) { cells_[i].seq.store(i, std::memory_order_relaxed); }
    }

    // Runs on the producing thread once the value is visible to the consumer.
    void on_push(std::function<void()> fn) { on_push_ = std::move(fn); }   // set before the first push

    // Waits only for room. False (value not taken) if closed.
    bool push(T value) {
        for (;;) {
            if (closed_.load(std::memory_order_seq_cst)) { return false; }
            if (try_push(value)) { break; }
            room_.wait([&] { return has_room() || closed_.load(std::memory_order_seq_cst); });
        }
        room_.count_push();
        if (on_push_) { on_push_(); }
        return true;
    }

    // Never blocks; single consumer. A claimed-but-unreleased cell reads as empty (its producer calls on_push after).
    std::optional<T> pop() {
        const uint64_t pos = deq_.load(std::memory_order_relaxed);
        cell & c = cells_[pos & (cap_ - 1)];
        if (c.seq.load(std::memory_order_acquire) != pos + 1) { return std::nullopt; }
        T v = std::move(c.val);
        c.seq.store(pos + cap_, std::memory_order_release);   // cell free for the producer of pos+cap
        deq_.store(pos + 1, std::memory_order_seq_cst);       // after seq: "room" implies the cell is released
        room_.freed();
        return v;
    }

    bool ready() const {   // pop() would return a value
        const uint64_t pos = deq_.load(std::memory_order_relaxed);
        return cells_[pos & (cap_ - 1)].seq.load(std::memory_order_acquire) == pos + 1;
    }
    size_t size() const {  // includes claimed-but-unreleased cells
        return (size_t)(enq_.load(std::memory_order_acquire) - deq_.load(std::memory_order_acquire));
    }
    void close() { closed_.store(true, std::memory_order_seq_cst); room_.wake_all(); }
    stream_stats stats() const { return room_.stats(); }

private:
    bool try_push(T & value) {
        uint64_t pos = enq_.load(std::memory_order_relaxed);
        for (;;) {
            cell & c = cells_[pos & (cap_ - 1)];
            const int64_t dif = (int64_t)(c.seq.load(std::memory_order_acquire) - pos);
            if (dif == 0) {
                if (enq_.compare_exchange_weak(pos, pos + 1, std::memory_order_seq_cst)) {
                    c.val = std::move(value);                       // we own cell pos until the seq store
                    c.seq.store(pos + 1, std::memory_order_release);
                    return true;
                }
            } else if (dif < 0) {
                return false;                                       // full: the cell still holds pos - cap
            } else {
                pos = enq_.load(std::memory_order_relaxed);         // another producer got ahead
            }
        }
    }
    bool has_room() const { return enq_.load(std::memory_order_seq_cst) - deq_.load(std::memory_order_seq_cst) < cap_; }

    uint64_t                cap_ = 0;
    std::unique_ptr<cell[]> cells_;
    alignas(64) std::atomic<uint64_t> enq_{0};
    alignas(64) std::atomic<uint64_t> deq_{0};
    std::atomic<bool>       closed_{false};
    room                    room_;
    std::function<void()>   on_push_;
};

} // namespace llama_sage
