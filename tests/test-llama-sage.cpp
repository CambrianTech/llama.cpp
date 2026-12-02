// llama_sage (src/llama-sage.h): state, stream, workers by priority, component (THE-FORK-ON-SAGE.md lane 2).

#include "../src/llama-sage.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace llama_sage;

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #cond); exit(1); } } while (0)

// A one-shot gate: tasks wait on it (an event), the test opens it. Waits carry a deadline only so a failing test
// fails instead of hanging; the library itself has no timeouts.
struct gate {
    std::mutex m; std::condition_variable cv; bool open = false; int arrived = 0;
    void wait() { std::unique_lock<std::mutex> lk(m); cv.wait(lk, [&] { return open; }); }
    void arrive() { { std::lock_guard<std::mutex> lk(m); arrived++; } cv.notify_all(); }
    bool wait_arrived(int n) {
        std::unique_lock<std::mutex> lk(m);
        return cv.wait_for(lk, std::chrono::seconds(20), [&] { return arrived >= n; });
    }
    void release() { { std::lock_guard<std::mutex> lk(m); open = true; } cv.notify_all(); }
};

struct latch {
    std::mutex m; std::condition_variable cv; int n;
    explicit latch(int n) : n(n) {}
    void down() { { std::lock_guard<std::mutex> lk(m); n--; } cv.notify_all(); }
    bool wait() { std::unique_lock<std::mutex> lk(m); return cv.wait_for(lk, std::chrono::seconds(20), [&] { return n <= 0; }); }
};

// what this catches: a reader seeing a torn/stale-forever value, or being blocked by a writer; the newest must win
// and frames must never go backwards for one reader.
static void test_state_coalesces_and_never_blocks() {
    state<std::vector<int>> s;
    CHECK(s.read() == nullptr);
    std::atomic<bool> done{false};
    std::thread writer([&] {
        for (uint64_t f = 1; f <= 20000; f++) { s.publish(frame_no{f}, std::vector<int>(8, (int) f)); }
        done = true;
    });
    uint64_t last = 0, reads = 0;
    while (!done.load()) {
        auto snap = s.read();
        if (!snap) { continue; }
        CHECK(snap->frame.v >= last);                          // newest only, monotonic for a reader
        for (int x : snap->value) { CHECK(x == (int) snap->frame.v); }   // a snapshot is never torn
        last = snap->frame.v; reads++;
    }
    writer.join();
    CHECK(s.read()->frame.v == 20000);                        // coalesced to the newest
    CHECK(reads > 0);
}

// what this catches: a ring that drops or reorders under backpressure; the producer must only wait for room.
static void test_stream_order_no_drop_slow_consumer() {
    stream<int> s(4);
    const int N = 2000;
    std::thread producer([&] { for (int i = 0; i < N; i++) { CHECK(s.push(i)); } });
    int expect = 0;
    while (expect < N) {
        if (auto v = s.pop()) {
            CHECK(*v == expect); expect++;
            if (expect % 100 == 0) { std::this_thread::yield(); std::this_thread::sleep_for(std::chrono::milliseconds(1)); }  // slow consumer
        }
    }
    producer.join();
    CHECK(s.empty());
    CHECK(s.stats().pushed == (uint64_t) N);
    CHECK(s.stats().waits > 0 && s.stats().wait_ns > 0);      // backpressure was real and measured
}

// what this catches: priority ignored at dispatch. One worker is held; three tasks are queued low, high, mid; they must
// run high, mid, low.
static void test_priority_order() {
    workers w(1, 0);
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
static void test_stealing_keeps_workers_busy() {
    const int N = 4;
    workers w(N, 0);
    gate g; latch l(N);
    for (int i = 0; i < N; i++) {
        w.submit({urgency::Want, 0, w.frame()}, [&] { g.arrive(); g.wait(); l.down(); }, /*hint=*/0);
    }
    CHECK(g.wait_arrived(N));       // only possible if every worker took one
    g.release();
    CHECK(l.wait());
}

// what this catches: starvation. One worker, a steady Urgent task that re-queues itself and advances the frame each run;
// a Content task queued first must run once aging lifts it, and (control) must not with aging off.
static int run_aging(int64_t aging, int iterations) {
    workers w(1, aging);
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
static void test_aging_prevents_starvation() {
    const int r = run_aging((int64_t) 1 << 31, 1000);         // class gap 2^33 -> crossed after ~4 frames
    CHECK(r >= 0 && r < 20);
    CHECK(run_aging(0, 300) >= 300);                         // control: without aging it runs only after the load ends
}

// what this catches: two handles of one component overlapping (state corruption), lost inputs, and out-of-order handling,
// with many workers and a producer racing the handler's rescheduling.
struct counter : component<int> {
    std::atomic<int> inside{0}, max_inside{0}, handled{0}, last{-1}; latch & l;
    counter(size_t cap, latch & l) : component<int>(cap), l(l) {}
    void handle(int in, ctx &) override {
        const int n = inside.fetch_add(1) + 1;
        int m = max_inside.load(); while (n > m && !max_inside.compare_exchange_weak(m, n)) {}
        CHECK(in == last.load() + 1);                         // in order
        last = in;
        inside.fetch_sub(1); handled++; l.down();
    }
};
static void test_component_never_two_handles() {
    const int N = 5000;
    workers w(4, 1 << 20);
    latch l(N);
    auto c = std::make_shared<counter>(8, l);
    c->start(w);
    for (int i = 0; i < N; i++) { CHECK(c->send(i)); }
    CHECK(l.wait());
    CHECK(c->handled == N);
    CHECK(c->max_inside == 1);
    // A component with no new input does nothing: nothing more runs.
    const int h = c->handled; w.advance_frame();
    CHECK(c->handled == h);
}

// what this catches: stop() hanging on parked workers, joining mid-task, or dropped queued tasks being run after stop.
static void test_stop_joins_cleanly() {
    std::atomic<int> ran{0};
    {
        workers w(4, 0);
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
    { workers idle(3, 0); }                                   // parked workers wake and join on destruction
}

int main() {
    test_state_coalesces_and_never_blocks();
    test_stream_order_no_drop_slow_consumer();
    test_priority_order();
    test_stealing_keeps_workers_busy();
    test_aging_prevents_starvation();
    test_component_never_two_handles();
    test_stop_joins_cleanly();
    printf("test-llama-sage: ok\n");
    return 0;
}
