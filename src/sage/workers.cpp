#include "workers.h"

namespace llama_sage {

namespace {
// Which worker (of which set) this thread is, so a task's submit lands on its own queue. Per thread, not shared state.
thread_local const workers * tls_pool = nullptr;
thread_local size_t          tls_self = workers::local;

}

size_t workers::this_worker() { return tls_self; }

core_classes workers::sized(core_classes host, size_t reserve) {
    core_classes c = host;
    if (c.performance < 1) { c.performance = 1; }
    c.performance = c.performance > reserve ? c.performance - reserve : 1;
    return c;
}

core_class workers::class_for(qos c, bool has_efficiency) {
    return (c <= qos::Utility && has_efficiency) ? core_class::efficiency : core_class::performance;
}

bool workers::may_take(core_class c, unsigned bucket, bool own_queue) {
    return c == core_class::performance || own_queue || bucket < kEfficiencyBuckets;   // buckets below it are Utility and Background
}

workers::workers(core_classes layout, uint64_t promote_after_frames)
    : promote_after_(promote_after_frames), performance_(layout.performance < 1 ? 1 : layout.performance) {
    for (size_t i = 0; i < performance_ + layout.efficiency; i++) {
        auto s = std::make_unique<slot>();
        s->cls = i < performance_ ? core_class::performance : core_class::efficiency;
        slots_.push_back(std::move(s));
    }
    for (size_t i = 0; i < slots_.size(); i++) { slots_[i]->th = std::thread([this, i] { loop(i); }); }
}

workers::~workers() { stop(); }

frame_no workers::advance_frame() {
    const frame_no f = clock_.advance();
    for (auto & s : slots_) { s->q.promote(f, promote_after_); }   // each queue under its own lock
    return f;
}

// A queue of class c: the hint (modulo the class's workers), the caller's own queue if it is of that class, else rotate.
size_t workers::queue_for(core_class c, size_t hint) {
    const size_t base  = c == core_class::performance ? 0 : performance_;
    const size_t count = c == core_class::performance ? performance_ : slots_.size() - performance_;
    if (hint != local) { return base + hint % count; }
    if (tls_pool == this && slots_[tls_self]->cls == c) { return tls_self; }
    return base + rotor_.fetch_add(1, std::memory_order_relaxed) % count;
}

// Wake a parked worker that may take a task of this bucket, the queue's own class first.
void workers::wake_one(size_t near, unsigned bucket) {
    for (int pass = 0; pass < 2; pass++) {
        for (size_t k = 0; k < slots_.size(); k++) {
            const size_t w = (near + k) % slots_.size();
            if (pass == 0 && slots_[w]->cls != slots_[near]->cls) { continue; }
            if (!may_take(slots_[w]->cls, bucket, w == near)) { continue; }
            if (slots_[w]->pk.wake()) { return; }
        }
    }
}

bool workers::submit(priority p, std::function<void()> fn, size_t hint) {
    if (stopping_.load(std::memory_order_seq_cst)) { return false; }
    const size_t q = queue_for(class_for(p.cls, slots_.size() > performance_), hint);
    p.enqueued = frame();
    const unsigned bucket = p.bucket();
    slots_[q]->q.push(task{p, std::move(fn), 0}, p.enqueued);
    wake_one(q, bucket);   // after the queue bit is published (seq_cst), see parker.h
    return true;
}

// Highest bucket among the queues this worker may take from (own first on ties): O(threads) atomic loads, then one
// victim's lock; the limit is re-checked under the lock. (Own-queue-first was measured: about 8% more throughput at 8
// workers, but a high-priority task behind a busy worker would then wait for an idle thief; strict priority kept.)
bool workers::take(size_t self, task & out, bool & stolen) {
    const core_class cls = slots_[self]->cls;
    for (;;) {
        int best = -1; size_t bq = 0;
        for (size_t k = 0; k < slots_.size(); k++) {
            const size_t q = (self + k) % slots_.size();
            const int t = slots_[q]->q.top();
            if (t > best && may_take(cls, (unsigned) t, q == self)) { best = t; bq = q; }
        }
        if (best < 0) { return false; }
        const unsigned limit = may_take(cls, kBuckets - 1, bq == self) ? kBuckets - 1 : kEfficiencyBuckets - 1;
        if (slots_[bq]->q.pop_top(out, limit)) { stolen = bq != self; return true; }   // lost a race to another taker: look again
    }
}

void workers::loop(size_t self) {
    tls_pool = this; tls_self = self;
    parker & pk = slots_[self]->pk;
    qos cur = slots_[self]->cls == core_class::performance ? qos::Work : qos::Utility;
    host::set_thread_qos(cur);
    slot & me = *slots_[self];
    bool stolen = false;
    task t;
    auto run = [&] {
        const qos want = t.p.cls;
        if (want != cur) { host::set_thread_qos(want); cur = want; }   // a syscall only when the task's class differs
        me.runs.fetch_add(1, std::memory_order_relaxed);
        if (stolen) { me.steals.fetch_add(1, std::memory_order_relaxed); }
        t.fn();                                                         // no lock held while it runs
        t = task{};
    };
    for (;;) {
        if (stopping_.load(std::memory_order_seq_cst)) { return; }
        if (take(self, t, stolen)) { run(); continue; }
        const uint64_t token = pk.prepare();
        if (stopping_.load(std::memory_order_seq_cst)) { pk.cancel(); return; }
        if (take(self, t, stolen)) { pk.cancel(); run(); continue; }
        me.parks.fetch_add(1, std::memory_order_relaxed);
        pk.commit(token);   // parks until a submit or stop wakes this worker; no timeout
    }
}

workers::worker_stats workers::stats(size_t w) const {
    const slot & s = *slots_[w];
    return { s.runs.load(std::memory_order_relaxed), s.steals.load(std::memory_order_relaxed), s.parks.load(std::memory_order_relaxed) };
}

void workers::stop() {
    if (stopping_.exchange(true, std::memory_order_seq_cst)) { return; }
    for (auto & s : slots_) { s->pk.bump(); }
    for (auto & s : slots_) { if (s->th.joinable()) { s->th.join(); } }
    for (auto & s : slots_) { s->q.clear(); }
}

} // namespace llama_sage
