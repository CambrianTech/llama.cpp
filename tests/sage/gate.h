// gate and latch: event-based test synchronization (no sleeps). Waits carry a deadline only so a failing test fails
// instead of hanging; the library under test has no timeouts.
#pragma once
#include <chrono>
#include <condition_variable>
#include <mutex>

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
