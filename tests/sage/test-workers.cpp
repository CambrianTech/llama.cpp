// workers: priority order, stealing, aging, scaling, stop.
#include "../../src/sage/sage.h"
#include "check.h"
#include "sections.h"
#include "bounds.h"
#include "gate.h"

#include <chrono>
#include <thread>

using namespace llama_sage;

// what this catches: priority ignored at dispatch. One worker is held; three tasks are queued low, high, mid; they
// must run high, mid, low.
static void priority_order() {
    workers w({1, 0}, ~uint64_t(0), kNoBound);
    gate g; std::mutex om; std::vector<int> order;
    w.submit({qos::Work, urgency::Urgent, 0, w.frame()}, [&] { g.arrive(); g.wait(); });
    CHECK(g.wait_arrived(1));
    latch l(3);
    auto rec = [&](int id) { return [&, id] { { std::lock_guard<std::mutex> lk(om); order.push_back(id); } l.down(); }; };
    w.submit({qos::Utility, urgency::Content, 9, w.frame()}, rec(0));
    w.submit({qos::Work, urgency::Urgent,  1, w.frame()}, rec(2));
    w.submit({qos::Work, urgency::Want,    5, w.frame()}, rec(1));
    g.release();
    CHECK(l.wait());
    CHECK((order == std::vector<int>{2, 1, 0}));
}

// what this catches: idle workers not stealing. All tasks are queued on worker 0's queue; with N workers all N must be
// running at the same instant (the gate holds each until all have arrived).
static void stealing_keeps_workers_busy() {
    const int N = 4;
    workers w({(size_t) N, 0}, ~uint64_t(0), kNoBound);
    gate g; latch l(N);
    for (int i = 0; i < N; i++) {
        w.submit({qos::Work, urgency::Want, 0, w.frame()}, [&] { g.arrive(); g.wait(); l.down(); }, /*hint=*/0);
    }
    CHECK(g.wait_arrived(N));       // only possible if every worker took one
    g.release();
    CHECK(l.wait());
}

// One worker, a steady Urgent Work task that re-queues itself and advances the frame each run; a `low` task queued first.
// Returns the iteration at which `low` ran (>= iterations: only after the load ended).
static int run_aging(qos low, uint64_t promote_after, class_bounds bounds, int iterations) {
    workers w({1, 0}, promote_after, bounds);
    std::atomic<int> low_ran_at{-1}, iter{0};
    latch done(1);
    std::function<void()> high = [&] {
        const int i = iter.fetch_add(1);
        w.advance_frame();
        if (low_ran_at.load() >= 0 || i >= iterations) { done.down(); return; }
        w.submit({qos::Work, urgency::Urgent, 0, w.frame()}, high);
    };
    gate hold;
    w.submit({qos::Work, urgency::Urgent, 0, w.frame()}, [&] { hold.arrive(); hold.wait(); });   // queue both before either runs
    CHECK(hold.wait_arrived(1));
    w.submit({low, urgency::Content, 0, w.frame()}, [&] { low_ran_at = iter.load(); });
    w.submit({qos::Work, urgency::Urgent, 0, w.frame()}, high);
    hold.release();
    CHECK(done.wait());
    w.stop();
    return low_ran_at.load();
}
// what this catches: (1) aging that fails to lift a task within its class, (2) aging that crosses classes (an OS boost never
// changes class), (3) the owed guarantee failing to serve a starved Background task within its bound, or serving it with no
// bound set.
static void aging_and_owed() {
    const class_bounds work_only{~uint64_t(0), ~uint64_t(0), ~uint64_t(0)};
    const int r = run_aging(qos::Work, 1, work_only, 1000);          // Work/Content to Work/Urgent: 8 buckets at >1 frame each
    CHECK(r >= 0 && r < 40);
    CHECK(run_aging(qos::Work, ~uint64_t(0), work_only, 300) >= 300); // control: promotion off, it runs only after the load ends
    CHECK(run_aging(qos::Utility, 1, work_only, 300) >= 300);        // promotion never carries Utility into the Work class
    const uint64_t B = 10;
    const int o = run_aging(qos::Background, ~uint64_t(0), class_bounds{~uint64_t(0), ~uint64_t(0), B}, 1000);
    CHECK(o >= 0 && o <= (int) B + 3);                               // owed once its oldest waited past B frames
    CHECK(run_aging(qos::Background, ~uint64_t(0), work_only, 300) >= 300);   // control: no bound, no guarantee
}

// what this catches: Interactive not running first (strict, global) when no class is owed, and an owed class not being
// served once ahead of Interactive. One worker is held while work queues.
static std::vector<int> order_after_hold(const class_bounds & bounds, bool let_background_age) {
    workers w({1, 0}, ~uint64_t(0), bounds);
    gate g; std::mutex om; std::vector<int> order; latch l(3);
    w.submit({qos::Work, urgency::Urgent, 0, w.frame()}, [&] { g.arrive(); g.wait(); });
    CHECK(g.wait_arrived(1));
    auto rec = [&](int id) { return [&, id] { { std::lock_guard<std::mutex> lk(om); order.push_back(id); } l.down(); }; };
    w.submit({qos::Background, urgency::Content, 0, w.frame()}, rec(0));
    if (let_background_age) { for (int i = 0; i < 3; i++) { w.advance_frame(); } }   // owed: waited 3 > bound 1
    w.submit({qos::Interactive, urgency::Content, 0, w.frame()}, rec(1));
    w.submit({qos::Work, urgency::Content, 0, w.frame()}, rec(2));
    g.release();
    CHECK(l.wait());
    return order;
}
static void interactive_strict_and_owed() {
    CHECK((order_after_hold(kNoBound, false) == std::vector<int>{1, 2, 0}));   // Interactive, Work, Background
    const class_bounds bg1{~uint64_t(0), ~uint64_t(0), 1};
    CHECK((order_after_hold(bg1, true) == std::vector<int>{0, 1, 2}));         // owed Background once, then Interactive resumes
}

// what this catches: stop() hanging on parked workers, joining mid-task, or dropped queued tasks being run after stop.
static void stop_joins_cleanly() {
    std::atomic<int> ran{0};
    {
        workers w({4, 0}, 1, kNoBound);
        gate g;
        w.submit({qos::Work, urgency::Want, 0, w.frame()}, [&] { g.arrive(); g.wait(); ran++; });
        CHECK(g.wait_arrived(1));
        std::thread rel([&] { g.release(); });
        w.stop();                                             // finishes the running task, joins all
        rel.join();
        CHECK(!w.submit({qos::Work, urgency::Want, 0, w.frame()}, [&] { ran += 100; }));   // refused after stop
        w.stop();                                             // idempotent
    }
    CHECK(ran.load() == 1);
    { workers idle({3, 0}, 1, kNoBound); }                                   // parked workers wake and join on destruction
}

// what this catches: a lost wakeup (a task submitted while every worker is between its last look and parking). Each round
// submits one task to an idle set and waits for it; a lost wakeup leaves the task unrun and the wait times out.
static void no_lost_wakeups() {
    workers w({4, 0}, ~uint64_t(0), kNoBound);
    for (int i = 0; i < 20000; i++) {
        latch l(1);
        w.submit({qos::Work, urgency::Want, 0, w.frame()}, [&] { l.down(); });
        CHECK(l.wait());
    }
}

void test_workers() {
    no_lost_wakeups();
    priority_order();
    stealing_keeps_workers_busy();
    aging_and_owed();
    interactive_strict_and_owed();
    stop_joins_cleanly();
}
