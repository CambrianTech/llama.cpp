// bench-sage: scheduler throughput by worker count. A MEASUREMENT, not a test: it prints, never asserts, and is not in ctest.
// Chain workload: each task does ~2 us of work the compiler cannot fold, then submits its successor to its own queue;
// idle workers steal. Per worker it prints what explains the curve: tasks run, steals, parks, the mean wall and thread-CPU
// time of a task (a task on an efficiency core takes longer; wall > cpu means the OS descheduled the thread), and the
// number of independent chains (the workload's own parallelism).
#include "../../src/sage/sage.h"
#include "gate.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <memory>

using namespace llama_sage;

namespace {
uint64_t thread_cpu_ns() {
    timespec ts; clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return (uint64_t) ts.tv_sec * 1000000000ull + (uint64_t) ts.tv_nsec;
}
uint64_t wall_ns() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
struct alignas(64) per_worker { uint64_t tasks = 0, wall = 0, cpu = 0; };   // written by its worker only
}

static double run(size_t threads, size_t chains, int total, bool print_workers) {
    // Bounds that never fire: this measures dispatch, not the owed guarantee.
    workers w({threads, 0}, 8, class_bounds{~uint64_t(0), ~uint64_t(0), ~uint64_t(0)});
    std::vector<per_worker> pw(threads);
    // No shared counter per task: each chain owns its remaining count and only a chain's end touches shared state,
    // so the benchmark itself adds no cross-worker cache traffic.
    struct alignas(64) chain { int left; std::function<void()> step; };
    std::vector<chain> cs(chains);
    std::atomic<size_t> chains_left{chains};
    latch done(1);
    auto make_step = [&](chain & c) { return [&, cc = &c] {
        per_worker & me = pw[workers::this_worker()];
        const uint64_t w0 = wall_ns(), c0 = thread_cpu_ns();
        uint64_t x = 1;
        for (int i = 0; i < 2000; i++) { x = x * 6364136223846793005ULL + 1442695040888963407ULL; asm volatile("" : "+r"(x)); }
        static thread_local std::atomic<uint64_t> sink; sink.store(x, std::memory_order_relaxed);
        me.cpu += thread_cpu_ns() - c0; me.wall += wall_ns() - w0; me.tasks++;
        if (--cc->left > 0) { w.submit({qos::Work, urgency::Want, 0, w.frame()}, cc->step); }
        else if (chains_left.fetch_sub(1) == 1) { done.down(); }
    }; };
    const uint64_t t0 = wall_ns();
    for (size_t i = 0; i < chains; i++) {
        cs[i].left = total / (int) chains; cs[i].step = make_step(cs[i]);
        w.submit({qos::Work, urgency::Want, 0, w.frame()}, cs[i].step);
    }
    done.wait();
    const double s = (double) (wall_ns() - t0) / 1e9;
    w.stop();
    if (print_workers) {
        for (size_t i = 0; i < threads; i++) {
            const auto st = w.stats(i);
            printf("          worker %zu: %7llu run %7llu stolen %7llu parks   task wall %.2f us  cpu %.2f us\n", i,
                   (unsigned long long) st.runs, (unsigned long long) st.steals, (unsigned long long) st.parks,
                   pw[i].tasks ? pw[i].wall / 1e3 / (double) pw[i].tasks : 0.0, pw[i].tasks ? pw[i].cpu / 1e3 / (double) pw[i].tasks : 0.0);
        }
    }
    return (double) (total / (int) chains * (int) chains) / s;
}

int main() {
    const core_classes h = host::read_core_classes();
    printf("host: %zu performance + %zu efficiency logical cores\n", h.performance, h.efficiency);
    printf("workers  chains   tasks/s   speedup\n");
    const size_t counts[] = {1, 2, 4, 8};
    double base = 0;
    for (size_t n : counts) {
        const size_t chains = n * 4;
        const double t = run(n, chains, 200000, true);
        if (base == 0) { base = t; }
        printf("%7zu %7zu  %9.0f   x%.2f\n", n, chains, t, t / base);
    }
    return 0;
}
