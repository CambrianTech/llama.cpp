// component<Input>: typed intake, handle, rest, need; scheduled on the worker set when it has new input.
// Mirrors continuum-sage `Component` (core/continuum-sage/src/component/mod.rs: `handle`, `rest`, `need`; need.rs).
// Not reusable directly: the Rust trait is async and run by `start` on tokio; the fork's component is a plain object
// run by `workers`, never awaiting.
#pragma once

#include "intake.h"
#include "workers.h"

#include <algorithm>
#include <memory>

namespace llama_sage {

struct ctx {
    frame_no  frame;    // the frame this input is handled on
    workers & pool;
};

// Derive, override handle (and optionally rest/need_now), create with std::make_shared, start(pool). Tasks hold a
// shared_ptr, so a component outlives every task scheduled for it; the workers must outlive sends.
// Invariant: scheduled_ is true from a push until the handler loop finds the intake empty, so at most one task for this
// component exists and handles never overlap; the acq/rel on scheduled_ hands the intake's single-consumer role from one
// worker to the next. A component with no new input is not scheduled and does nothing. Producers are many (intake.h).
template <class Input>
class component : public std::enable_shared_from_this<component<Input>> {
public:
    explicit component(size_t intake_capacity) : intake_(intake_capacity) {}
    virtual ~component() = default;

    void start(workers & pool) { pool_ = &pool; intake_.on_push([this] { kick(); }); }

    bool send(Input in) { return intake_.push(std::move(in)); }   // any thread; waits only for room
    void close() { intake_.close(); }
    stream_stats intake_stats() const { return intake_.stats(); }

    virtual void rest() {}                              // give back what it holds; its next input wakes it
    virtual need need_now() const { return need{}; }    // its own urgency; `waiting` is the engine's fact
    virtual qos  qos_class() const { return qos::Work; }   // its class floor (Rust `Component::QOS`)

protected:
    virtual void handle(Input in, ctx & c) = 0;

private:
    void kick() {
        std::atomic_thread_fence(std::memory_order_seq_cst);   // Dekker with run_one's clear: push visible before this read
        if (!scheduled_.exchange(true, std::memory_order_seq_cst)) { schedule(); }
    }
    void schedule() {
        const need n = need_now();
        priority p{qos_class(), n.urg, (uint32_t) std::min<size_t>(intake_.size(), 0xffffffffu), pool_->frame()};
        auto self = this->shared_from_this();
        const size_t hint = (size_t)(reinterpret_cast<uintptr_t>(this) >> 6);   // a stable home queue per component
        if (!pool_->submit(p, [self] { self->run_one(); }, hint)) { scheduled_.store(false, std::memory_order_release); }
    }
    void run_one() {
        if (auto in = intake_.pop()) {
            ctx c{pool_->frame(), *pool_};
            handle(std::move(*in), c);
        }
        if (intake_.ready()) { schedule(); return; }          // more: requeue at its fresh priority, never hog a worker
        scheduled_.store(false, std::memory_order_seq_cst);
        if (intake_.ready()) { kick(); }                      // a push raced the clear: whoever wins reschedules
    }

    intake<Input>     intake_;
    workers *         pool_ = nullptr;
    std::atomic<bool> scheduled_{false};
};

} // namespace llama_sage
