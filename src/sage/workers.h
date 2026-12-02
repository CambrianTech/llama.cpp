// workers: ONE worker set per node, running tasks by priority.
// Mirrors continuum-sage's engine workers (core/continuum-sage/src/component/worker.rs `start`, owner.rs `Owner`). Not
// reusable directly: Rust runs components as tokio tasks; the fork's components run inside ggml and Metal callbacks on
// plain threads and must never await.
//
// Per-worker run queues of priority buckets (run_queue.h); a worker takes the highest bucket across all queues (its own
// first on ties), so an idle worker steals from the victim with the highest-priority work, locking only that victim.
// Parking is per worker (parker.h). No preemption of a running task. No sleeps or polls.
#pragma once

#include "clock.h"
#include "parker.h"
#include "priority.h"
#include "run_queue.h"

#include <atomic>
#include <functional>
#include <memory>
#include <thread>
#include <vector>

namespace llama_sage {

class workers {
public:
    static constexpr size_t local = ~size_t(0);   // submit hint: the caller's own queue if it is a worker, else rotate

    // The owner passes the reserve (cores left to the device's encode threads, the OS, ggml's pool); read once.
    static size_t sized_from_cores(size_t reserve);

    // threads >= 1. promote_after_frames: a task waiting more than this many frames in a bucket moves up one
    // (the owner's measured choice; UINT64_MAX disables).
    workers(size_t threads, uint64_t promote_after_frames);
    ~workers();
    workers(const workers &) = delete;
    workers & operator=(const workers &) = delete;

    // False after stop(). A submit racing stop() may be dropped with the queued tasks.
    bool submit(priority p, std::function<void()> fn, size_t hint = local);

    frame_clock & clock() { return clock_; }
    frame_no      frame() const { return clock_.now(); }
    frame_no      advance_frame();   // the quantum: bump the frame, run hooks, promote waiting tasks
    size_t        size() const { return slots_.size(); }

    // Finishes running tasks, drops queued ones, joins every thread. Idempotent.
    void stop();

private:
    struct slot { run_queue q; parker pk; std::thread th; };
    void loop(size_t self);
    bool take(size_t self, task & out);
    void wake_one(size_t near);

    const uint64_t                     promote_after_;
    frame_clock                        clock_;
    std::vector<std::unique_ptr<slot>> slots_;
    std::atomic<bool>                  stopping_{false};
    std::atomic<size_t>                rotor_{0};
};

} // namespace llama_sage
