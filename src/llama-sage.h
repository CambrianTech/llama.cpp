// llama_sage: the fork's small mirror of the SAGE substrate's core contracts (THE-FORK-ON-SAGE.md, lane 2).
// Same names and semantics as continuum-sage (Rust): state (newest value + frame), stream (ordered, bounded,
// never dropping), urgency/need, component (typed intake, handle, rest, need), workers (one set, by priority).
// Internal: not part of include/llama.h. Policy (what matters) stays in Rust; this only executes.
//
// Rules every part keeps: no sleeps, timeouts or polls (a wait ends on an event); no lock across a handler;
// no global singletons (the owner constructs `workers` and passes it); a component never runs two handles at once.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

namespace llama_sage {

// ---- frame_no: the heartbeat. Monotonic; every publication carries the frame it was computed for. ----------------
struct frame_no {
    uint64_t v = 0;
    friend bool operator==(frame_no a, frame_no b) { return a.v == b.v; }
    friend bool operator!=(frame_no a, frame_no b) { return a.v != b.v; }
    friend bool operator< (frame_no a, frame_no b) { return a.v <  b.v; }
    friend bool operator<=(frame_no a, frame_no b) { return a.v <= b.v; }
};

// ---- state<T>: newest value with its frame; readers never wait for a writer's work -------------------------------
template <class T>
struct versioned {
    frame_no frame;
    T        value;
};

// One writer publishes (the owner of the fact); any number of readers read. A reader gets an immutable snapshot it
// may hold as long as it likes. Changes coalesce: a reader sees the newest, never a queue of older ones.
// Safety: a snapshot is immutable and shared_ptr-owned, so a reader's copy outlives the swap; the writer builds the
// new snapshot BEFORE the swap, so the only shared step is one pointer exchange (std::atomic_load/store on
// shared_ptr: a pointer-sized critical section, never held across user work; not lock-free on every libstdc++/libc++).
template <class T>
class state {
public:
    using snapshot = std::shared_ptr<const versioned<T>>;

    void publish(frame_no frame, T value) {
        snapshot next = std::make_shared<const versioned<T>>(versioned<T>{frame, std::move(value)});
        std::atomic_store_explicit(&cur_, std::move(next), std::memory_order_release);
    }
    // Null until the first publication.
    snapshot read() const { return std::atomic_load_explicit(&cur_, std::memory_order_acquire); }

private:
    snapshot cur_;
};

// ---- stream<T>: every event in order to its one subscriber, bounded, never dropped --------------------------------
// SINGLE producer, SINGLE consumer (a ring). push() waits only for room (a condition variable woken by the consumer's
// pop; the wait is counted and timed in stats). The producer thread may change over time if hand-offs are ordered
// (happens-before); two producers at once are not allowed.
struct stream_stats {
    uint64_t pushed       = 0;
    uint64_t waits        = 0;   // pushes that found no room
    uint64_t wait_ns      = 0;   // total time producers spent waiting for room
};

template <class T>
class stream {
public:
    explicit stream(size_t capacity) : slots_(capacity < 1 ? 1 : capacity) {}

    // Called (on the producer's thread) after each accepted push, so an owner can schedule its consumer.
    void on_push(std::function<void()> fn) { on_push_ = std::move(fn); }  // set before first push

    // Blocks only while the ring is full. Returns false (value not taken) if closed.
    bool push(T value) {
        if (full() && !closed_.load(std::memory_order_acquire)) {
            const auto t0 = std::chrono::steady_clock::now();
            std::unique_lock<std::mutex> lk(m_);
            // seq_cst store + seq_cst head load (Dekker with pop's head store + waiting load): no lost wakeup.
            waiting_.store(true, std::memory_order_seq_cst);
            cv_.wait(lk, [&] { return !full() || closed_.load(std::memory_order_acquire); });
            waiting_.store(false, std::memory_order_relaxed);
            lk.unlock();
            const uint64_t ns = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - t0).count();
            waits_.fetch_add(1, std::memory_order_relaxed);
            wait_ns_.fetch_add(ns, std::memory_order_relaxed);
        }
        if (closed_.load(std::memory_order_acquire)) { return false; }
        const uint64_t t = tail_.load(std::memory_order_relaxed);   // only the producer writes tail
        slots_[t % slots_.size()] = std::move(value);
        tail_.store(t + 1, std::memory_order_release);              // publishes the slot to the consumer
        pushed_.fetch_add(1, std::memory_order_relaxed);
        if (on_push_) { on_push_(); }
        return true;
    }

    // Never blocks. Empty -> nullopt.
    std::optional<T> pop() {
        const uint64_t h = head_.load(std::memory_order_relaxed);   // only the consumer writes head
        if (h == tail_.load(std::memory_order_acquire)) { return std::nullopt; }
        T v = std::move(slots_[h % slots_.size()]);                 // slot is the consumer's until head advances
        head_.store(h + 1, std::memory_order_seq_cst);
        if (waiting_.load(std::memory_order_seq_cst)) {
            { std::lock_guard<std::mutex> lk(m_); }                  // orders us after the producer's predicate check
            cv_.notify_one();
        }
        return v;
    }

    size_t size() const { return (size_t)(tail_.load(std::memory_order_acquire) - head_.load(std::memory_order_acquire)); }
    bool   empty() const { return size() == 0; }

    // Wakes a producer waiting for room; later pushes return false.
    void close() {
        closed_.store(true, std::memory_order_release);
        { std::lock_guard<std::mutex> lk(m_); }
        cv_.notify_all();
    }

    stream_stats stats() const {
        return { pushed_.load(std::memory_order_relaxed), waits_.load(std::memory_order_relaxed),
                 wait_ns_.load(std::memory_order_relaxed) };
    }

private:
    bool full() const {
        return tail_.load(std::memory_order_seq_cst) - head_.load(std::memory_order_seq_cst) >= slots_.size();
    }

    std::vector<T>          slots_;
    std::atomic<uint64_t>   head_{0}, tail_{0};
    std::atomic<bool>       waiting_{false}, closed_{false};
    std::atomic<uint64_t>   pushed_{0}, waits_{0}, wait_ns_{0};
    std::mutex              m_;
    std::condition_variable cv_;
    std::function<void()>   on_push_;
};

// ---- need / priority -----------------------------------------------------------------------------------------------
// Mirrors Rust `Urgency` (Content < Want < Urgent) and `Need` (urgency + inputs waiting, a fact the engine adds).
enum class urgency : uint8_t { Content = 0, Want = 1, Urgent = 2 };

struct need {
    urgency urg     = urgency::Want;
    size_t  waiting = 0;
};

// A task's priority: urgency class, numeric importance, and the frame it was enqueued (for aging).
struct priority {
    urgency  urg        = urgency::Content;
    uint32_t importance = 0;
    frame_no enqueued;

    // Class dominates importance (importance < 2^32); each frame waited adds `aging_per_frame`, so a waiting task
    // eventually outranks any steady stream of higher ones and nothing starves.
    int64_t effective(frame_no now, int64_t aging_per_frame) const {
        const int64_t waited = now.v > enqueued.v ? (int64_t)(now.v - enqueued.v) : 0;
        return ((int64_t) urg << 32) + (int64_t) importance + waited * aging_per_frame;
    }
};

// ---- workers: ONE set per node, run tasks by priority ---------------------------------------------------------
class workers {
public:
    // The owner passes the reserve (cores left to the device's encode threads, the OS, ggml's pool); read once.
    static size_t sized_from_cores(size_t reserve);

    // threads >= 1. aging_per_frame: effective-priority gain per frame waited (the owner's measured choice).
    workers(size_t threads, int64_t aging_per_frame);
    ~workers() { stop(); }
    workers(const workers &) = delete;
    workers & operator=(const workers &) = delete;

    // Queue `fn` on worker queue `hint % threads`; any idle worker may take it (stealing). Returns false after stop().
    bool submit(priority p, std::function<void()> fn, size_t hint = 0);
    // The frame counter the owner advances (the Core's frame); aging reads it. Returns the new frame.
    frame_no advance_frame();
    frame_no frame() const { return frame_no{frame_.load(std::memory_order_acquire)}; }
    size_t   size() const { return threads_.size(); }

    // Finishes running tasks, drops queued ones, joins every thread. Idempotent.
    void stop();

private:
    struct task { priority p; std::function<void()> fn; };
    void   loop(size_t self);
    bool   take(size_t self, task & out);   // requires m_ held

    const int64_t                      aging_;
    std::atomic<uint64_t>              frame_{0};
    // One mutex guards every queue and the stop flag: critical sections are a scan and a move (no user code), and a
    // single park mutex makes "task queued" vs "worker parks" race-free (no lost wakeup) with no timeouts.
    std::mutex                         m_;
    std::condition_variable            cv_;
    std::vector<std::vector<task>>     queues_;     // per-worker; scanned by effective priority (it changes with age)
    bool                               stopping_ = false;
    std::vector<std::thread>           threads_;
};

// ---- component: typed intake, handle, rest, need ----------------------------------------------------------------------
struct ctx {
    frame_no  frame;    // the frame this input is being handled on
    workers & pool;
};

// Derive, override handle (and optionally rest/need). Create with std::make_shared, then start(pool). Tasks hold a
// shared_ptr, so a component outlives every task scheduled for it. The `workers` must outlive sends.
// Invariant: `scheduled_` is true from the first send until the handler loop finds the intake empty, so at most one
// task for this component exists and handles never overlap; the release/acquire on it hands the intake's consumer role
// from one worker to the next. A component with no new input is not scheduled and does nothing.
template <class Input>
class component : public std::enable_shared_from_this<component<Input>> {
public:
    explicit component(size_t intake_capacity) : intake_(intake_capacity) {}
    virtual ~component() = default;

    void start(workers & pool) { pool_ = &pool; intake_.on_push([this] { kick(); }); }

    // Deliver an input (single producer; waits only for room). False if the intake is closed.
    bool send(Input in) { return intake_.push(std::move(in)); }
    void close() { intake_.close(); }
    stream_stats intake_stats() const { return intake_.stats(); }

    // Give back what it holds; its next input wakes it. Default: nothing held. Run by the owner, not by `send`.
    virtual void rest() {}
    virtual need  need_now() const { return need{}; }   // its own urgency; `waiting` is filled in by the engine

protected:
    virtual void handle(Input in, ctx & c) = 0;

private:
    void kick() {
        if (!scheduled_.exchange(true, std::memory_order_acq_rel)) { schedule(); }
    }
    void schedule() {
        const need n = need_now();
        priority p{n.urg, (uint32_t) std::min<size_t>(intake_.size(), 0xffffffffu), pool_->frame()};
        auto self = this->shared_from_this();
        const size_t hint = (size_t)(reinterpret_cast<uintptr_t>(this) >> 6);   // stable queue per component
        if (!pool_->submit(p, [self] { self->run_one(); }, hint)) { scheduled_.store(false, std::memory_order_release); }
    }
    void run_one() {
        if (auto in = intake_.pop()) {
            ctx c{pool_->frame(), *pool_};
            handle(std::move(*in), c);
        }
        if (!intake_.empty()) { schedule(); return; }         // more: requeue at its fresh priority (not hog a worker)
        scheduled_.store(false, std::memory_order_release);
        if (!intake_.empty()) { kick(); }                     // a push raced the clear: whoever wins reschedules
    }

    stream<Input>     intake_;
    workers *         pool_ = nullptr;
    std::atomic<bool> scheduled_{false};
};

} // namespace llama_sage
