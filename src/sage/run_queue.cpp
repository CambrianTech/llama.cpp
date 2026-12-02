#include "run_queue.h"
#include "host/bits.h"

namespace llama_sage {

void run_queue::publish_bitmap() {
    uint64_t bits = 0;
    for (unsigned i = 0; i < kBuckets; i++) { if (!b_[i].empty()) { bits |= uint64_t(1) << i; } }
    bits_ = bits;
    bitmap_.store(bits, std::memory_order_seq_cst);   // seq_cst: pairs with the parker's Dekker (parker.h)
}

void run_queue::push(task t, frame_no now) {
    t.since = now.v;
    const unsigned b = t.p.bucket();
    std::lock_guard<std::mutex> lk(m_);
    b_[b].push_back(std::move(t));
    publish_bitmap();
}

int run_queue::top() const {
    const uint64_t bits = bitmap_.load(std::memory_order_seq_cst);
    return bits == 0 ? -1 : host::highest_bit(bits);
}

bool run_queue::pop_top(task & out, unsigned max_bucket) {
    std::lock_guard<std::mutex> lk(m_);
    if (bits_ == 0) { return false; }
    const unsigned top = host::highest_bit(bits_);
    if (top > max_bucket) { return false; }
    auto & q = b_[top];
    out = std::move(q.front());
    q.pop_front();
    publish_bitmap();
    return true;
}

void run_queue::promote(frame_no now, uint64_t after) {
    std::lock_guard<std::mutex> lk(m_);
    for (unsigned b = kBuckets - 1; b-- > 0;) {   // top-1 down to 0
        if ((b + 1) % kBucketsPerClass == 0) { continue; }   // the top bucket of a class: nowhere to go within it
        auto & q = b_[b];
        // now > since guards a task stamped by a submit that raced this advance
        while (!q.empty() && now.v > q.front().since && now.v - q.front().since > after) {
            task t = std::move(q.front());
            q.pop_front();
            t.since = now.v;
            b_[b + 1].push_back(std::move(t));
        }
    }
    publish_bitmap();
}

bool run_queue::pop_class(qos c, task & out) {
    const uint64_t mask = ((uint64_t(1) << kBucketsPerClass) - 1) << ((unsigned) c * kBucketsPerClass);
    std::lock_guard<std::mutex> lk(m_);
    const uint64_t bits = bits_ & mask;
    if (bits == 0) { return false; }
    auto & q = b_[host::highest_bit(bits)];
    out = std::move(q.front());
    q.pop_front();
    publish_bitmap();
    return true;
}

uint64_t run_queue::oldest(qos c) {
    uint64_t o = ~uint64_t(0);
    std::lock_guard<std::mutex> lk(m_);
    for (unsigned b = (unsigned) c * kBucketsPerClass; b < ((unsigned) c + 1) * kBucketsPerClass; b++) {
        for (const task & t : b_[b]) { if (t.p.enqueued.v < o) { o = t.p.enqueued.v; } }
    }
    return o;
}

void run_queue::clear() {
    std::lock_guard<std::mutex> lk(m_);
    for (auto & q : b_) { q.clear(); }
    publish_bitmap();
}

} // namespace llama_sage
