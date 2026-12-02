// frame_clock: the one frame counter of an owner, and the per-frame hooks run at its quantum.
// Mirrors continuum-sage's `Clock` and frame counter (core/continuum-sage/src/component/ctx.rs, `Ctx::after` timers on
// the one Clock). Not reusable directly: Rust's clock is async-task driven; this one is a plain atomic read by
// threads that must never await.
#pragma once

#include "frame.h"

#include <atomic>
#include <functional>
#include <mutex>
#include <utility>
#include <vector>

namespace llama_sage {

class frame_clock {
public:
    using hook_id = uint64_t;

    frame_no now() const { return frame_no{n_.load(std::memory_order_seq_cst)}; }

    // The quantum: bump the frame, then run the subscribed hooks (epoch reclamation, run-queue promotion).
    frame_no advance() {
        const frame_no f{n_.fetch_add(1, std::memory_order_seq_cst) + 1};
        // Hooks run under m_ so unsubscribe() (an owner's destructor) cannot return while its hook is mid-run.
        std::lock_guard<std::mutex> lk(m_);
        for (auto & h : hooks_) { h.second(f); }
        return f;
    }

    hook_id subscribe(std::function<void(frame_no)> fn) {
        std::lock_guard<std::mutex> lk(m_);
        hooks_.emplace_back(++next_, std::move(fn));
        return next_;
    }
    void unsubscribe(hook_id id) {
        std::lock_guard<std::mutex> lk(m_);
        for (size_t i = 0; i < hooks_.size(); i++) {
            if (hooks_[i].first == id) { hooks_.erase(hooks_.begin() + (std::ptrdiff_t) i); return; }
        }
    }

private:
    std::atomic<uint64_t> n_{0};
    std::mutex            m_;   // guards hooks_ only; never on a reader's or the scheduler's pick path
    hook_id               next_ = 0;
    std::vector<std::pair<hook_id, std::function<void(frame_no)>>> hooks_;
};

} // namespace llama_sage
