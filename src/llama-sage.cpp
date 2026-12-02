#include "llama-sage.h"

#include <algorithm>

namespace llama_sage {

size_t workers::sized_from_cores(size_t reserve) {
    const size_t hw = std::thread::hardware_concurrency();   // 0 = unknown: one worker, never zero
    return hw > reserve ? hw - reserve : 1;
}

workers::workers(size_t threads, int64_t aging_per_frame)
    : aging_(aging_per_frame), queues_(threads < 1 ? 1 : threads) {
    for (size_t i = 0; i < queues_.size(); i++) {
        threads_.emplace_back([this, i] { loop(i); });
    }
}

frame_no workers::advance_frame() { return frame_no{frame_.fetch_add(1, std::memory_order_acq_rel) + 1}; }

bool workers::submit(priority p, std::function<void()> fn, size_t hint) {
    {
        std::lock_guard<std::mutex> lk(m_);
        if (stopping_) { return false; }
        queues_[hint % queues_.size()].push_back(task{p, std::move(fn)});
    }
    cv_.notify_one();   // the push happened under m_, so a parking worker either saw it or is already waiting
    return true;
}

// Highest effective priority across all queues (own queue wins ties: locality); earlier enqueue wins within a tie.
bool workers::take(size_t self, task & out) {
    const frame_no now = frame();
    int64_t best = 0; size_t bq = 0, bi = 0; bool found = false;
    for (size_t k = 0; k < queues_.size(); k++) {
        const size_t q = (self + k) % queues_.size();
        auto & v = queues_[q];
        for (size_t i = 0; i < v.size(); i++) {
            const int64_t e = v[i].p.effective(now, aging_);
            if (!found || e > best) { best = e; bq = q; bi = i; found = true; }
        }
    }
    if (!found) { return false; }
    out = std::move(queues_[bq][bi]);
    queues_[bq].erase(queues_[bq].begin() + (std::ptrdiff_t) bi);   // order kept: FIFO within equal priority
    return true;
}

void workers::loop(size_t self) {
    for (;;) {
        task t;
        {
            std::unique_lock<std::mutex> lk(m_);
            for (;;) {
                if (stopping_) { return; }
                if (take(self, t)) { break; }
                cv_.wait(lk);   // parks until submit() or stop() notifies; no timeout
            }
        }
        t.fn();   // no lock held; never preempted
    }
}

void workers::stop() {
    {
        std::lock_guard<std::mutex> lk(m_);
        stopping_ = true;
        for (auto & q : queues_) { q.clear(); }
    }
    cv_.notify_all();
    for (auto & t : threads_) { if (t.joinable() && t.get_id() != std::this_thread::get_id()) { t.join(); } }
}

} // namespace llama_sage
