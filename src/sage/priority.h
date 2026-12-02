// urgency, need, priority and the bucket a priority maps to.
// Mirrors continuum-sage `Urgency` and `Need` (core/continuum-sage/src/component/need.rs) and the class floor `Qos`
// (qos.h). The Rust types are serde-serialized and fold through a tree; the fork needs a plain value type and an O(1)
// bucket index for its run queues, which Rust's `Need::max` fold does not give.
#pragma once

#include "frame.h"
#include "qos.h"

#include <cstddef>
#include <cstdint>

namespace llama_sage {

enum class urgency : uint8_t { Content = 0, Want = 1, Urgent = 2 };   // ordered, as Rust `Urgency`: the need within a class

struct need {
    urgency urg     = urgency::Want;
    size_t  waiting = 0;   // inputs waiting: a fact the engine adds, never set by the component
};

constexpr unsigned kImportanceLevels = 4;
constexpr unsigned kUrgencies        = 3;
constexpr unsigned kQosClasses       = 4;
constexpr unsigned kBucketsPerClass  = kUrgencies * kImportanceLevels;
constexpr unsigned kBuckets          = kQosClasses * kBucketsPerClass;   // 48; fits a uint64 bitmap
// Buckets below this are Utility and Background: the work an efficiency core may take from another worker's queue.
constexpr unsigned kEfficiencyBuckets = 2 * kBucketsPerClass;

struct priority {
    qos      cls        = qos::Work;
    urgency  urg        = urgency::Content;
    uint32_t importance = 0;
    frame_no enqueued;

    // Ordered by (qos, urgency, importance level): a higher class never waits behind a lower one; higher bucket runs first.
    unsigned bucket() const {
        const unsigned level = importance == 0 ? 0 : importance < 4 ? 1 : importance < 64 ? 2 : 3;
        return ((unsigned) cls * kUrgencies + (unsigned) urg) * kImportanceLevels + level;
    }
};

} // namespace llama_sage
