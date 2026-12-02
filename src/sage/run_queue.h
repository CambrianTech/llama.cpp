// run_queue: one worker's tasks in priority buckets with a bitmap of the non-empty ones.
// Mirrors the per-worker run queue of continuum-sage's worker set (core/continuum-sage/src/component/worker.rs: one
// intake per component, ordered by its need). Not reusable directly: Rust parks a task per component on tokio; the fork
// needs an O(1) pick across plain threads, as Linux's O(1) scheduler: highest set bit of the bitmap, no scan.
#pragma once

#include "priority.h"

#include <atomic>
#include <deque>
#include <functional>
#include <mutex>

namespace llama_sage {

struct task {
    priority              p;
    std::function<void()> fn;
    uint64_t              since = 0;   // the frame it entered its current bucket (promotion age)
};

// Its own small lock guards the buckets; the bitmap is atomic so a thief can read which bucket is the highest
// without locking, then lock only the victim it chose. Within a bucket, FIFO; buckets only ever receive a task at the
// tail with a non-decreasing `since`, so promotion pops from the front while the front is old enough.
class run_queue {
public:
    void push(task t, frame_no now);
    int  top() const;                 // highest non-empty bucket, or -1: one atomic load, no lock
    // Takes the front of the highest non-empty bucket if it is <= max_bucket (checked under the lock, so a thief that
    // may only take low buckets never takes a high one that arrived after it peeked); false otherwise.
    bool pop_top(task & out, unsigned max_bucket);
    // The quantum's aging: a task waiting more than `after` frames in a bucket moves up one bucket WITHIN ITS CLASS (an OS
    // boost never moves a task into another scheduling class; cross-class starvation is the owed guarantee, workers.h).
    void promote(frame_no now, uint64_t after);
    // Takes the front of the highest non-empty bucket of one class; false if the class has none.
    bool pop_class(qos c, task & out);
    // The oldest enqueue frame among the class's queued tasks (~0 if none): a scan, run once per frame by the owner.
    uint64_t oldest(qos c);
    void clear();

private:
    void publish_bitmap();   // requires m_ held

    std::mutex                       m_;
    std::deque<task>                 b_[kBuckets];
    uint64_t                         bits_ = 0;   // guarded by m_; mirrored to bitmap_ for lock-free peeks
    alignas(64) std::atomic<uint64_t> bitmap_{0};   // its own cache line: thieves read it while the owner works
};

} // namespace llama_sage
