// stream<T>: single producer, single consumer ring.
#include "../../src/sage/sage.h"
#include "check.h"
#include "sections.h"

#include <thread>

using namespace llama_sage;

// what this catches: a ring that drops or reorders under backpressure; the producer must only wait for room.
void test_stream() {
    stream<int> s(4);
    const int N = 2000;
    std::thread producer([&] { for (int i = 0; i < N; i++) { CHECK(s.push(i)); } });
    int expect = 0;
    while (expect < N) {
        if (auto v = s.pop()) {
            CHECK(*v == expect); expect++;
            if (expect % 100 == 0) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }   // slow consumer
        }
    }
    producer.join();
    CHECK(s.empty());
    CHECK(s.stats().pushed == (uint64_t) N);
    CHECK(s.stats().waits > 0 && s.stats().wait_ns > 0);        // backpressure was real and measured
    s.close();
    CHECK(!s.push(1));
}
