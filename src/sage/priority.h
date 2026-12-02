// urgency, need, priority and the bucket a priority maps to.
// Mirrors continuum-sage `Urgency` and `Need` (core/continuum-sage/src/component/need.rs). The Rust types are
// serde-serialized and fold through a tree; the fork needs a plain value type and an O(1) bucket index for its run
// queues, which Rust's `Need::max` fold does not give.
#pragma once

#include "frame.h"

#include <cstddef>
#include <cstdint>

namespace llama_sage {

enum class urgency : uint8_t { Content = 0, Want = 1, Urgent = 2 };   // ordered, as Rust `Urgency`

struct need {
    urgency urg     = urgency::Want;
    size_t  waiting = 0;   // inputs waiting: a fact the engine adds, never set by the component
};

constexpr unsigned kImportanceLevels = 4;
constexpr unsigned kBuckets          = 3 * kImportanceLevels;   // urgency class x importance level; fits a uint32 bitmap

struct priority {
    urgency  urg        = urgency::Content;
    uint32_t importance = 0;
    frame_no enqueued;

    // Class dominates level: bucket = urgency * levels + level(importance); higher bucket runs first.
    unsigned bucket() const {
        const unsigned level = importance == 0 ? 0 : importance < 4 ? 1 : importance < 64 ? 2 : 3;
        return (unsigned) urg * kImportanceLevels + level;
    }
};

} // namespace llama_sage
