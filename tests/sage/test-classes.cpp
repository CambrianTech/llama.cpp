// Core classes: sizing, routing by urgency and stealing rules, with INJECTED host facts (no real sysctl in tests).
#include "../../src/sage/sage.h"
#include "check.h"
#include "bounds.h"
#include "gate.h"
#include "sections.h"

using namespace llama_sage;

// what this catches: a reserve that empties the performance class, and routing/stealing rules that let urgent work run
// on an efficiency core or leave Content work on a performance core when an efficiency class exists.
static void rules() {
    const core_classes m5{6, 12};
    CHECK(workers::sized(m5, 2).performance == 4 && workers::sized(m5, 2).efficiency == 12);
    CHECK(workers::sized(m5, 99).performance == 1);                       // never zero
    CHECK(workers::sized({0, 0}, 0).performance == 1);

    CHECK(workers::class_for(qos::Interactive, true)  == core_class::performance);
    CHECK(workers::class_for(qos::Work,        true)  == core_class::performance);
    CHECK(workers::class_for(qos::Utility,     true)  == core_class::efficiency);
    CHECK(workers::class_for(qos::Background,  true)  == core_class::efficiency);
    CHECK(workers::class_for(qos::Background,  false) == core_class::performance);   // a one-class host

    const unsigned low_top = kEfficiencyBuckets - 1, work0 = kEfficiencyBuckets;   // Utility/Background end; Work begins
    CHECK(workers::may_take(core_class::performance, kBuckets - 1, false));          // performance steals anything
    CHECK(!workers::may_take(core_class::efficiency, work0, false));                    // efficiency never steals Work+
    CHECK(workers::may_take(core_class::efficiency, low_top, false));                  // ... but steals Utility/Background
    CHECK(workers::may_take(core_class::efficiency, kBuckets - 1, true));            // ... and runs its own queue's work
}

// what this catches: Content work running on a performance core, or urgent work on an efficiency core, in a live set
// of 2 performance + 2 efficiency workers. Both performance workers are held, so a Content task can only run on an
// efficiency worker, and an Urgent task must wait for a performance worker (an efficiency one may not take it).
static void routing() {
    workers w({2, 2}, ~uint64_t(0), kNoBound);
    CHECK(w.size() == 4 && w.class_of(1) == core_class::performance && w.class_of(2) == core_class::efficiency);
    gate hold;
    for (size_t i = 0; i < 2; i++) { w.submit({qos::Work, urgency::Urgent, 0, w.frame()}, [&] { hold.arrive(); hold.wait(); }, i); }
    CHECK(hold.wait_arrived(2));

    core_class content_ran = core_class::performance, urgent_ran = core_class::efficiency, inter_ran = core_class::efficiency;
    latch c(1), u(1), i(2);
    w.submit({qos::Utility, urgency::Content, 0, w.frame()}, [&] { content_ran = w.class_of(workers::this_worker()); c.down(); });
    CHECK(c.wait());
    CHECK(content_ran == core_class::efficiency);

    w.submit({qos::Work, urgency::Urgent, 0, w.frame()}, [&] { urgent_ran = w.class_of(workers::this_worker()); u.down(); });
    w.submit({qos::Interactive, urgency::Content, 0, w.frame()}, [&] { inter_ran = w.class_of(workers::this_worker()); i.down(); i.down(); });
    hold.release();
    CHECK(u.wait());
    CHECK(i.wait());
    CHECK(urgent_ran == core_class::performance);
    CHECK(inter_ran == core_class::performance);                      // Interactive is global but never on an efficiency core
}

void test_classes() {
    rules();
    routing();
}
