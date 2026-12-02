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
    workers w({1, 0}, ~uint64_t(0));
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
    workers w({(size_t) N, 0}, ~uint64_t(0));
    gate g; latch l(N);
    for (int i = 0; i < N; i++) {
        w.submit({qos::Work, urgency::Want, 0, w.frame()}, [&] { g.arrive(); g.wait(); l.down(); }, /*hint=*/0);
    }
    CHECK(g.wait_arrived(N));       // only possible if every worker took one
    g.release();
    CHECK(l.wait());
}

// what this catches: starvation. One worker, a steady Urgent task that re-queues itself and advances the frame each run;
// a Content task queued first must run once promotion lifts it, and (control) must not with promotion off.
static int run_aging(uint64_t promote_after, int iterations) {
    workers w({1, 0}, promote_after);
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
    w.submit({qos::Utility, urgency::Content, 0, w.frame()}, [&] { low_ran_at = iter.load(); });
    w.submit({qos::Work, urgency::Urgent, 0, w.frame()}, high);
    hold.release();
    CHECK(done.wait());
    w.stop();
    return low_ran_at.load();
}
static void aging_prevents_starvation() {
    const int r = run_aging(1, 1000);                         // 20 buckets up (Utility to Work Urgent) at >1 frame each
    CHECK(r >= 0 && r < 100);
    CHECK(run_aging(~uint64_t(0), 300) >= 300);               // control: without promotion it runs only after the load ends
}

// what this catches: stop() hanging on parked workers, joining mid-task, or dropped queued tasks being run after stop.
static void stop_joins_cleanly() {
    std::atomic<int> ran{0};
    {
        workers w({4, 0}, 1);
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
    { workers idle({3, 0}, 1); }                                   // parked workers wake and join on destruction
}

// what this catches: a lost wakeup (a task submitted while every worker is between its last look and parking). Each round
// submits one task to an idle set and waits for it; a lost wakeup leaves the task unrun and the wait times out.
static void no_lost_wakeups() {
    workers w({4, 0}, ~uint64_t(0));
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
    aging_prevents_starvation();
    stop_joins_cleanly();
}
