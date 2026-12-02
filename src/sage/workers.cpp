#include "workers.h"

namespace llama_sage {

namespace {
// Which worker (of which set) this thread is, so a task's submit lands on its own queue. Per thread, not shared state.
thread_local const workers * tls_pool = nullptr;
thread_local size_t          tls_self = workers::local;

constexpr unsigned class_of_bucket(unsigned b) { return b / kBucketsPerClass; }
// The highest class whose tasks a worker of this core class takes from OTHER queues (it always runs its own).
constexpr int top_takeable(core_class c) { return c == core_class::performance ? (int) qos::Work : (int) qos::Utility; }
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

workers::workers(core_classes layout, uint64_t promote_after_frames, class_bounds bounds)
    : promote_after_(promote_after_frames), bounds_(bounds), performance_(layout.performance < 1 ? 1 : layout.performance) {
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
    interactive_.promote(f, promote_after_);
    for (auto & s : slots_) { s->q.promote(f, promote_after_); }   // each queue under its own lock
    mark_owed(f);
    return f;
}

// A class is owed when its oldest queued task (over every queue) has waited longer than the class's bound. Only sets
// bits; serving a class clears its bit (take_owed), and the next frame re-evaluates.
void workers::mark_owed(frame_no now) {
    const struct { qos c; uint64_t bound; } classes[] = {
        {qos::Work, bounds_.work}, {qos::Utility, bounds_.utility}, {qos::Background, bounds_.background}};
    uint8_t mask = 0;
    for (const auto & k : classes) {
        uint64_t oldest = ~uint64_t(0);
        for (auto & s : slots_) { const uint64_t o = s->q.oldest(k.c); if (o < oldest) { oldest = o; } }
        if (oldest != ~uint64_t(0) && now.v > oldest && now.v - oldest > k.bound) { mask |= (uint8_t)(1u << (unsigned) k.c); }
    }
    if (mask) { owed_.fetch_or(mask, std::memory_order_seq_cst); }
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

// An Interactive task wakes an idle performance worker. If none is idle every performance worker is running a task
// and checks the global queue first when it returns: there is no preemption to wake.
void workers::wake_performance() {
    const size_t start = rotor_.fetch_add(1, std::memory_order_relaxed);
    for (size_t k = 0; k < performance_; k++) {
        if (slots_[(start + k) % performance_]->pk.wake()) { return; }
    }
}

bool workers::submit(priority p, std::function<void()> fn, size_t hint) {
    if (stopping_.load(std::memory_order_seq_cst)) { return false; }
    p.enqueued = frame();
    if (p.cls == qos::Interactive) {
        interactive_.push(task{p, std::move(fn), 0}, p.enqueued);
        wake_performance();   // after the queue bit is published (seq_cst), see parker.h
        return true;
    }
    const size_t q = queue_for(class_for(p.cls, slots_.size() > performance_), hint);
    const unsigned bucket = p.bucket();
    slots_[q]->q.push(task{p, std::move(fn), 0}, p.enqueued);
    wake_one(q, bucket);
    return true;
}

// An owed class takes this pick, ahead of higher classes (the lane's `background_owed`): the worker's own queue first,
// then the others'. A class with no queued task anywhere stays flagged until the next frame recomputes.
bool workers::take_owed(size_t self, task & out, bool & stolen) {
    const unsigned owed = owed_.load(std::memory_order_seq_cst);
    if (owed == 0) { return false; }
    const core_class cls = slots_[self]->cls;
    for (int c = (int) qos::Work; c >= (int) qos::Background; c--) {
        if (!(owed & (1u << c))) { continue; }
        if (cls == core_class::efficiency && c > (int) qos::Utility) { continue; }   // it may not run Work
        for (size_t k = 0; k < slots_.size(); k++) {
            const size_t q = (self + k) % slots_.size();
            if (slots_[q]->q.pop_class((qos) c, out)) {
                owed_.fetch_and((uint8_t) ~(1u << c), std::memory_order_seq_cst);
                stolen = q != self;
                return true;
            }
        }
    }
    return false;
}

// Load balancing: the victim with the highest bucket this worker may take, of a class above `own_class` (-1: own queue
// empty, anything it may take). The limit is re-checked under the victim's lock.
bool workers::steal(size_t self, int own_class, task & out) {
    const core_class cls = slots_[self]->cls;
    for (;;) {
        int best = -1; size_t bq = 0;
        for (size_t k = 1; k < slots_.size(); k++) {
            const size_t q = (self + k) % slots_.size();
            const int t = slots_[q]->q.top();
            if (t > best && (int) class_of_bucket((unsigned) t) > own_class && may_take(cls, (unsigned) t, false)) { best = t; bq = q; }
        }
        if (best < 0) { return false; }
        const unsigned limit = cls == core_class::performance ? kBuckets - 1 : kEfficiencyBuckets - 1;
        if (slots_[bq]->q.pop_top(out, limit)) { return true; }   // lost a race to another taker: look again
    }
}

bool workers::take(size_t self, task & out, bool & stolen) {
    slot & me = *slots_[self];
    stolen = false;
    if (take_owed(self, out, stolen)) { return true; }
    // Interactive: strict and global, performance workers only. One load of a line written only by Interactive traffic.
    if (me.cls == core_class::performance && interactive_.top() >= 0 && interactive_.pop_top(out, kBuckets - 1)) { return true; }
    // Own queue first. A worker looks outward only if its own holds nothing at the highest class it takes from others.
    const int own = me.q.top();
    const int own_class = own < 0 ? -1 : (int) class_of_bucket((unsigned) own);
    if (own_class >= top_takeable(me.cls)) { return me.q.pop_top(out, kBuckets - 1); }
    if (steal(self, own_class, out)) { stolen = true; return true; }
    return own >= 0 && me.q.pop_top(out, kBuckets - 1);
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
    interactive_.clear();
}

} // namespace llama_sage
