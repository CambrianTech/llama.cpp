// gate and latch: event-based test synchronization (no sleeps, no deadlines): a failing test hangs and ctest's own
// timeout fails it. (A timed wait also trips a libc++/TSan interception bug on macOS: "timed_wait failed: Invalid argument".)
// Every notify happens UNDER the lock: a waiter that returns may destroy the object (these live on the test's stack and
// are reused by the next round), and a notify after the unlock would touch a destroyed or re-initialised condition variable.
#pragma once
#include <condition_variable>
#include <mutex>

struct gate {
    std::mutex m; std::condition_variable cv; bool open = false; int arrived = 0;
    void wait() { std::unique_lock<std::mutex> lk(m); cv.wait(lk, [&] { return open; }); }
    void arrive() { std::lock_guard<std::mutex> lk(m); arrived++; cv.notify_all(); }
    bool wait_arrived(int n) { std::unique_lock<std::mutex> lk(m); cv.wait(lk, [&] { return arrived >= n; }); return true; }
    void release() { std::lock_guard<std::mutex> lk(m); open = true; cv.notify_all(); }
};

struct latch {
    std::mutex m; std::condition_variable cv; int n;
    explicit latch(int n) : n(n) {}
    void down() { std::lock_guard<std::mutex> lk(m); n--; cv.notify_all(); }
    bool wait() { std::unique_lock<std::mutex> lk(m); cv.wait(lk, [&] { return n <= 0; }); return true; }
};
