// component<Input>: one handle at a time, many producers.
#include "../../src/sage/sage.h"
#include "check.h"
#include "sections.h"
#include "bounds.h"
#include "gate.h"

#include <thread>

using namespace llama_sage;

namespace {
constexpr int P = 3, N = 3000;
struct counter : component<int> {
    std::atomic<int> inside{0}, max_inside{0}, handled{0}; int next[P] = {0}; latch & l;
    counter(size_t cap, latch & l) : component<int>(cap), l(l) {}
    void handle(int in, ctx &) override {
        const int n = inside.fetch_add(1) + 1;
        int m = max_inside.load(); while (n > m && !max_inside.compare_exchange_weak(m, n)) {}
        const int p = in / 100000;
        CHECK(in % 100000 == next[p]);                        // each producer's inputs in its own order
        next[p]++;
        inside.fetch_sub(1); handled++; l.down();
    }
};
}

// what this catches: two handles of one component overlapping (state corruption), lost inputs, and one producer's
// order broken, with many workers and several producers racing the handler's rescheduling.
void test_component() {
    workers w({4, 0}, 8, kNoBound);
    latch l(P * N);
    auto c = std::make_shared<counter>(8, l);
    c->start(w);
    std::vector<std::thread> producers;
    for (int p = 0; p < P; p++) {
        producers.emplace_back([&, p] { for (int i = 0; i < N; i++) { CHECK(c->send(p * 100000 + i)); } });
    }
    for (auto & t : producers) { t.join(); }
    CHECK(l.wait());
    CHECK(c->handled == P * N);
    CHECK(c->max_inside == 1);
    // A component with no new input does nothing: nothing more runs.
    const int h = c->handled; w.advance_frame();
    CHECK(c->handled == h);
}
