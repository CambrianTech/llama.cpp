#include "workers.h"

namespace llama_sage {

namespace {
// Which worker (of which set) this thread is, so a task's submit lands on its own queue. Per thread, not shared state.
thread_local const workers * tls_pool = nullptr;
thread_local size_t          tls_self = 0;
}

size_t workers::sized_from_cores(size_t reserve) {
    const size_t hw = std::thread::hardware_concurrency();   // 0 = unknown: one worker, never zero
    return hw > reserve ? hw - reserve : 1;
}

workers::workers(size_t threads, uint64_t promote_after_frames) : promote_after_(promote_after_frames) {
    const size_t n = threads < 1 ? 1 : threads;
    for (size_t i = 0; i < n; i++) { slots_.push_back(std::make_unique<slot>()); }
    for (size_t i = 0; i < n; i++) { slots_[i]->th = std::thread([this, i] { loop(i); }); }
}

workers::~workers() { stop(); }

frame_no workers::advance_frame() {
    const frame_no f = clock_.advance();
    for (auto & s : slots_) { s->q.promote(f, promote_after_); }   // each queue under its own lock
    return f;
}

void workers::wake_one(size_t near) {
    for (size_t k = 0; k < slots_.size(); k++) {
        if (slots_[(near + k) % slots_.size()]->pk.wake()) { return; }
    }
}

bool workers::submit(priority p, std::function<void()> fn, size_t hint) {
    if (stopping_.load(std::memory_order_seq_cst)) { return false; }
    size_t q;
    if (hint != local)             { q = hint % slots_.size(); }
    else if (tls_pool == this)     { q = tls_self; }
    else                           { q = rotor_.fetch_add(1, std::memory_order_relaxed) % slots_.size(); }
    p.enqueued = frame();
    slots_[q]->q.push(task{p, std::move(fn), 0}, p.enqueued);
    wake_one(q);   // after the queue bit is published (seq_cst), see parker.h
    return true;
}

// Highest bucket across all queues (own first on ties): O(threads) atomic loads, then one victim's lock.
bool workers::take(size_t self, task & out) {
    for (;;) {
        int best = -1; size_t bq = 0;
        for (size_t k = 0; k < slots_.size(); k++) {
            const size_t q = (self + k) % slots_.size();
            const int t = slots_[q]->q.top();
            if (t > best) { best = t; bq = q; }
        }
        if (best < 0) { return false; }
        if (slots_[bq]->q.pop_top(out)) { return true; }   // lost a race to another taker: look again
    }
}

void workers::loop(size_t self) {
    tls_pool = this; tls_self = self;
    parker & pk = slots_[self]->pk;
    task t;
    for (;;) {
        if (stopping_.load(std::memory_order_seq_cst)) { return; }
        if (take(self, t)) { t.fn(); t = task{}; continue; }   // no lock held while it runs
        const uint64_t token = pk.prepare();
        if (stopping_.load(std::memory_order_seq_cst)) { pk.cancel(); return; }
        if (take(self, t)) { pk.cancel(); t.fn(); t = task{}; continue; }
        pk.commit(token);   // parks until a submit or stop wakes this worker; no timeout
    }
}

void workers::stop() {
    if (stopping_.exchange(true, std::memory_order_seq_cst)) { return; }
    for (auto & s : slots_) { s->pk.bump(); }
    for (auto & s : slots_) { if (s->th.joinable()) { s->th.join(); } }
    for (auto & s : slots_) { s->q.clear(); }
}

} // namespace llama_sage
