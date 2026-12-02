// run_queue: buckets, the bitmap pick, promotion.
#include "../../src/sage/sage.h"
#include "check.h"
#include "sections.h"

using namespace llama_sage;

static task mk(urgency u, uint32_t imp, int id, std::vector<int> & log) {
    return task{priority{u, imp, {}}, [&log, id] { log.push_back(id); }, 0};
}

// what this catches: a wrong pick order (class, then level, then FIFO) and a bitmap that disagrees with the buckets.
void test_run_queue() {
    std::vector<int> log;
    run_queue q;
    CHECK(q.top() == -1);
    q.push(mk(urgency::Content, 0, 0, log), {1});
    q.push(mk(urgency::Urgent,  0, 1, log), {1});
    q.push(mk(urgency::Want,  100, 2, log), {1});      // level 3 of Want, still below Urgent level 0
    q.push(mk(urgency::Urgent,  0, 3, log), {1});      // FIFO behind task 1
    q.push(mk(urgency::Urgent,  5, 4, log), {1});      // higher level than 1 and 3
    task t;
    while (q.pop_top(t, kBuckets - 1)) { t.fn(); }
    CHECK((log == std::vector<int>{4, 1, 3, 2, 0}));
    CHECK(q.top() == -1);
}

// what this catches: aging that never lifts a waiting task, lifts it per pick instead of per frame, or lifts it twice
// in one frame.
void test_run_queue_promote() {
    std::vector<int> log;
    run_queue q;
    q.push(mk(urgency::Content, 0, 0, log), {0});
    CHECK(q.top() == 0);
    q.promote({2}, 2);                                  // waited 2: not more than 2
    CHECK(q.top() == 0);
    q.promote({3}, 2);                                  // waited 3 > 2: one bucket up, once
    CHECK(q.top() == 1);
    q.promote({3}, 2);
    CHECK(q.top() == 1);
}

// what this catches: a thief limited to low buckets taking a higher one (it must refuse under the lock, not just at its peek).
void test_run_queue_limit() {
    std::vector<int> log;
    run_queue q;
    q.push(mk(urgency::Content, 0, 0, log), {1});
    q.push(mk(urgency::Urgent,  0, 1, log), {1});
    task t;
    CHECK(!q.pop_top(t, kImportanceLevels - 1));       // the top bucket is Urgent: a Content-only taker gets nothing
    CHECK(q.pop_top(t, kBuckets - 1)); t.fn();         // an unrestricted taker takes the Urgent one
    CHECK(q.pop_top(t, kImportanceLevels - 1)); t.fn();// now the Content one is the top and allowed
    CHECK((log == std::vector<int>{1, 0}));
}
