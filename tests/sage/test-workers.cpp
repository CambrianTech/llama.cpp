// workers: priority order, stealing, aging, scaling, stop.
#include "../../src/sage/sage.h"
#include "check.h"
#include "sections.h"
#include "gate.h"

#include <chrono>
#include <thread>

using namespace llama_sage;

// what this catches: priority ignored at dispatch. One worker is held; three tasks are queued low, high, mid; they
// must run high, mid, low.
static void priority_order() {
    workers w(1, ~uint64_t(0));
    gate g; std::mutex om; std::vector<int> order;
    w.submit({urgency::Urgent, 0, w.frame()}, [&] { g.arrive(); g.wait(); });
    CHECK(g.wait_arrived(1));
    latch l(3);
    auto rec = [&](int id) { return [&, id] { { std::lock_guard<std::mutex> lk(om); order.push_back(id); } l.down(); }; };
    w.submit({urgency::Content, 9, w.frame()}, rec(0));
    w.submit({urgency::Urgent,  1, w.frame()}, rec(2));
    w.submit({urgency::Want,    5, w.frame()}, rec(1));
    g.release();
    CHECK(l.wait());
    CHECK((order == std::vector<int>{2, 1, 0}));
}

// what this catches: idle workers not stealing. All tasks are queued on worker 0's queue; with N workers all N must be
// running at the same instant (the gate holds each until all have arrived).
static void stealing_keeps_workers_busy() {
    const int N = 4;
    workers w(N, ~uint64_t(0));
    gate g; latch l(N);
    for (int i = 0; i < N; i++) {
        w.submit({urgency::Want, 0, w.frame()}, [&] { g.arrive(); g.wait(); l.down(); }, /*hint=*/0);
    }
    CHECK(g.wait_arrived(N));       // only possible if every worker took one
    g.release();
    CHECK(l.wait());
}

// what this catches: starvation. One worker, a steady Urgent task that re-queues itself and advances the frame each run;
// a Content task queued first must run once promotion lifts it, and (control) must not with promotion off.
static int run_aging(uint64_t promote_after, int iterations) {
    workers w(1, promote_after);
    std::atomic<int> low_ran_at{-1}, iter{0};
    latch done(1);
    std::function<void()> high = [&] {
        const int i = iter.fetch_add(1);
        w.advance_frame();
        if (low_ran_at.load() >= 0 || i >= iterations) { done.down(); return; }
        w.submit({urgency::Urgent, 0, w.frame()}, high);
    };
    gate hold;
    w.submit({urgency::Urgent, 0, w.frame()}, [&] { hold.arrive(); hold.wait(); });   // queue both before either runs
    CHECK(hold.wait_arrived(1));
    w.submit({urgency::Content, 0, w.frame()}, [&] { low_ran_at = iter.load(); });
    w.submit({urgency::Urgent, 0, w.frame()}, high);
    hold.release();
    CHECK(done.wait());
    w.stop();
    return low_ran_at.load();
}
static void aging_prevents_starvation() {
    const int r = run_aging(1, 1000);                         // 8 buckets up at >1 frame each: runs within ~20 frames
    CHECK(r >= 0 && r < 40);
    CHECK(run_aging(~uint64_t(0), 300) >= 300);               // control: without promotion it runs only after the load ends
}

// Throughput of a chain workload: each task does a little work then submits its successor to its own queue; idle
// workers steal. A single lock or a scan would flatten this curve.
static double tasks_per_s(size_t threads, int total) {
    workers w(threads, 8);
    std::atomic<int> launched{0};
    latch done(total);
    std::function<void()> step = [&] {
        uint64_t x = 1; for (int i = 0; i < 2000; i++) { x = x * 6364136223846793005ULL + 1442695040888963407ULL; asm volatile("" : "+r"(x)); }   // ~2 us of work the compiler cannot fold
        static thread_local std::atomic<uint64_t> sink; sink.store(x, std::memory_order_relaxed);
        done.down();
        if (launched.fetch_add(1) < total) { w.submit({urgency::Want, 0, w.frame()}, step); }
    };
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < threads * 4; i++) { launched++; w.submit({urgency::Want, 0, w.frame()}, step); }
    CHECK(done.wait());
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    w.stop();
    return total / s;
}
// what this catches: a scheduler bottleneck (one lock, one queue, a scan) that stops throughput rising with workers.
static void throughput_scales() {
    const int total = 200000;
    const size_t counts[4] = {1, 2, 4, 8};
    double tps[4];
    for (int i = 0; i < 4; i++) { tps[i] = tasks_per_s(counts[i], total); }
    printf("workers  tasks/s\n");
    for (int i = 0; i < 4; i++) { printf("%7zu  %10.0f   (x%.2f)\n", counts[i], tps[i], tps[i] / tps[0]); }
    // A sanitizer build serializes on its own shadow-memory bookkeeping; scaling is judged on the plain build only.
#if defined(__SANITIZE_THREAD__)
    const size_t cores = 0;
#elif defined(__has_feature)
#  if __has_feature(thread_sanitizer)
    const size_t cores = 0;
#  else
    const size_t cores = std::thread::hardware_concurrency();
#  endif
#else
    const size_t cores = std::thread::hardware_concurrency();
#endif
    if (cores >= 2) { CHECK(tps[1] > tps[0] * 1.3); }
    if (cores >= 4) { CHECK(tps[2] > tps[1] * 1.2); }
    // Past the fast cores (hybrid CPUs: 6 P + 12 E on the dev M5) more workers cannot add speed, but a lock convoy would
    // make throughput FALL; it must not.
    if (cores >= 8) { CHECK(tps[3] > tps[2] * 0.8); }
}

// what this catches: stop() hanging on parked workers, joining mid-task, or dropped queued tasks being run after stop.
static void stop_joins_cleanly() {
    std::atomic<int> ran{0};
    {
        workers w(4, 1);
        gate g;
        w.submit({urgency::Want, 0, w.frame()}, [&] { g.arrive(); g.wait(); ran++; });
        CHECK(g.wait_arrived(1));
        std::thread rel([&] { g.release(); });
        w.stop();                                             // finishes the running task, joins all
        rel.join();
        CHECK(!w.submit({urgency::Want, 0, w.frame()}, [&] { ran += 100; }));   // refused after stop
        w.stop();                                             // idempotent
    }
    CHECK(ran.load() == 1);
    { workers idle(3, 1); }                                   // parked workers wake and join on destruction
}

void test_workers() {
    priority_order();
    stealing_keeps_workers_busy();
    aging_prevents_starvation();
    stop_joins_cleanly();
    throughput_scales();
}
