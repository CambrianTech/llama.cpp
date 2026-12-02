// intake<T>: many producers, one consumer.
#include "../../src/sage/sage.h"
#include "check.h"
#include "sections.h"

#include <thread>

using namespace llama_sage;

// what this catches: lost or duplicated values with several producers racing for a small ring, and one producer's
// values arriving out of its own order.
void test_intake() {
    intake<int> q(4);
    const int P = 4, N = 3000;
    std::vector<std::thread> producers;
    for (int p = 0; p < P; p++) {
        producers.emplace_back([&, p] { for (int i = 0; i < N; i++) { CHECK(q.push(p * 100000 + i)); } });
    }
    int next[P] = {0}, got = 0;
    while (got < P * N) {
        if (auto v = q.pop()) {
            const int p = *v / 100000, i = *v % 100000;
            CHECK(i == next[p]); next[p]++; got++;
            if (got % 500 == 0) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
        }
    }
    for (auto & t : producers) { t.join(); }
    CHECK(!q.pop());
    CHECK(q.stats().pushed == (uint64_t) P * N);
    CHECK(q.stats().waits > 0);                                 // producers really waited for room, measured
}
