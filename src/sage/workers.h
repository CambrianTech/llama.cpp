// workers: ONE worker set per node, sized per core class, running tasks by priority.
// Mirrors continuum-sage's engine workers (core/continuum-sage/src/component/worker.rs `start`, owner.rs `Owner`). Not
// reusable directly: Rust runs components as tokio tasks and cannot see core classes; the fork's components run inside
// ggml and Metal callbacks on plain threads and must be placed on the right cores, like an OS scheduler does.
//
// Workers are sized per class from host facts the owner read once (host/host.h). A task's qos picks its class:
// Interactive and Work land on performance workers' queues, Utility and Background on efficiency workers' (performance
// when the host has one class). Per-worker run queues of priority buckets (run_queue.h); a worker takes the highest bucket among the
// queues it may take from: performance workers anything, efficiency workers their own queue and foreign Utility/Background
// buckets only, so an efficiency core never runs urgent work another core is waiting for. Parking is per worker
// (parker.h). No preemption of a running task. No sleeps or polls.
#pragma once

#include "clock.h"
#include "host/host.h"
#include "parker.h"
#include "priority.h"
#include "run_queue.h"

#include <atomic>
#include <functional>
#include <memory>
#include <thread>
#include <vector>

namespace llama_sage {

enum class core_class { performance, efficiency };

class workers {
public:
    static constexpr size_t local = ~size_t(0);   // submit hint: the caller's own queue if it is a worker of the class, else rotate

    // The worker counts for a host: the owner's reserve (cores left to the device's encode threads, the OS, ggml's pool)
    // comes out of the performance class, leaving at least one worker.
    static core_classes sized(core_classes host, size_t reserve);

    // Which core class a task of this qos runs on, and whether a worker of `c` may take a task from a bucket
    // (`own_queue`: it is the worker's own queue). Pure: the routing and stealing rules, testable with no threads.
    static core_class class_for(qos c, bool has_efficiency);
    static bool       may_take(core_class c, unsigned bucket, bool own_queue);

    // At least one performance worker. promote_after_frames: a task waiting more than this many frames in a bucket
    // moves up one (the owner's measured choice; UINT64_MAX disables).
    workers(core_classes layout, uint64_t promote_after_frames);
    ~workers();
    workers(const workers &) = delete;
    workers & operator=(const workers &) = delete;

    // False after stop(). A submit racing stop() may be dropped with the queued tasks. `hint` picks the queue within
    // the task's class (modulo its workers).
    bool submit(priority p, std::function<void()> fn, size_t hint = local);

    frame_clock & clock() { return clock_; }
    frame_no      frame() const { return clock_.now(); }
    frame_no      advance_frame();   // the quantum: bump the frame, run hooks, promote waiting tasks
    size_t        size() const { return slots_.size(); }
    core_class    class_of(size_t worker) const { return slots_[worker]->cls; }
    // Per-worker counters, for measurement: tasks run, tasks taken from another worker's queue, times parked.
    struct worker_stats { uint64_t runs = 0, steals = 0, parks = 0; };
    worker_stats  stats(size_t worker) const;
    static size_t this_worker();     // the calling thread's worker index, or `local` if it is not a worker

    // Finishes running tasks, drops queued ones, joins every thread. Idempotent.
    void stop();

private:
    struct alignas(64) slot {
        core_class cls; run_queue q; parker pk; std::thread th;
        std::atomic<uint64_t> runs{0}, steals{0}, parks{0};   // written by this worker only, read by stats()
    };
    void loop(size_t self);
    bool take(size_t self, task & out, bool & stolen);
    void wake_one(size_t near, unsigned bucket);
    size_t queue_for(core_class c, size_t hint);

    const uint64_t                     promote_after_;
    const size_t                       performance_;     // workers [0, performance_) are performance, the rest efficiency
    frame_clock                        clock_;
    std::vector<std::unique_ptr<slot>> slots_;
    std::atomic<bool>                  stopping_{false};
    std::atomic<size_t>                rotor_{0};
};

} // namespace llama_sage
