// state<T> + epoch: coalescing, lock-free reads, frame-epoch reclamation.
#include "../../src/sage/sage.h"
#include "check.h"
#include "sections.h"

#include <thread>

using namespace llama_sage;

namespace {
std::atomic<int> g_live{0};
struct counted {   // counts live instances: proves old values are freed, and never freed under a reader
    std::vector<int> v; bool alive = true;
    explicit counted(int x) : v(8, x) { g_live++; }
    counted(const counted &) = delete;
    counted(counted && o) noexcept : v(std::move(o.v)) { o.alive = false; g_live++; }
    ~counted() { g_live--; }
};
}

// what this catches: a reader seeing a torn or freed value (use-after-free under the TSan/ASan build), a frame going
// backwards for one reader, or retired values never being reclaimed once readers leave.
void test_state() {
    frame_clock clock;
    epoch ep(clock, 4);
    {
        state<counted> s(ep);
        auto r0 = ep.make_reader();
        CHECK(r0);
        { auto g = s.read(*r0); CHECK(!g); }                      // nothing published yet
        std::atomic<bool> done{false};
        std::thread writer([&] {
            for (uint64_t f = 1; f <= 20000; f++) {
                s.publish(frame_no{f}, counted((int) f));
                if (f % 16 == 0) { clock.advance(); }             // the quantum frees what no reader can hold
            }
            done = true;
        });
        std::vector<std::thread> readers;
        for (int i = 0; i < 3; i++) {
            readers.emplace_back([&] {
                auto r = ep.make_reader(); CHECK(r);
                uint64_t last = 0;
                while (!done.load()) {
                    auto g = s.read(*r);
                    if (!g) { continue; }
                    CHECK(g->frame.v >= last);                    // newest only, monotonic for a reader
                    for (int x : g->value.v) { CHECK(x == (int) g->frame.v); }   // never torn, never freed
                    last = g->frame.v;
                }
            });
        }
        writer.join();
        for (auto & t : readers) { t.join(); }
        { auto g = s.read(*r0); CHECK(g && g->frame.v == 20000); } // coalesced to the newest
        clock.advance();                                          // no reader in a section: everything old is freed
        CHECK(ep.retired_count() == 0);
    }
    CHECK(g_live.load() == 0);
}
