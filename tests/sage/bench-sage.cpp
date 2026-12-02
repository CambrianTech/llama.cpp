// bench-sage: scheduler throughput by worker count. A MEASUREMENT, not a test: it prints, never asserts, and is not in ctest.
// Chain workload: each task does ~2 us of work the compiler cannot fold, then submits its successor to its own queue;
// idle workers steal. A single lock or a scan would flatten the curve; the host's core classes explain where it bends.
#include "../../src/sage/sage.h"
#include "gate.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>

using namespace llama_sage;

static double tasks_per_s(size_t threads, int total) {
    workers w({threads, 0}, 8);
    std::atomic<int> launched{0};
    latch done(total);
    std::function<void()> step = [&] {
        uint64_t x = 1;
        for (int i = 0; i < 2000; i++) { x = x * 6364136223846793005ULL + 1442695040888963407ULL; asm volatile("" : "+r"(x)); }
        static thread_local std::atomic<uint64_t> sink; sink.store(x, std::memory_order_relaxed);
        done.down();
        if (launched.fetch_add(1) < total) { w.submit({urgency::Want, 0, w.frame()}, step); }
    };
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < threads * 4; i++) { launched++; w.submit({urgency::Want, 0, w.frame()}, step); }
    if (!done.wait()) { fprintf(stderr, "bench: timed out\n"); exit(1); }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    w.stop();
    return total / s;
}

int main() {
    const core_classes h = host::read_core_classes();
    printf("host: %zu performance + %zu efficiency logical cores\n", h.performance, h.efficiency);
    printf("workers   tasks/s   speedup\n");
    const size_t counts[] = {1, 2, 4, 8};
    double base = 0;
    for (size_t n : counts) {
        const double t = tasks_per_s(n, 200000);
        if (base == 0) { base = t; }
        printf("%7zu  %9.0f   x%.2f\n", n, t, t / base);
    }
    return 0;
}
