// frame_no and versioned<T>: the heartbeat's number and a value stamped with it.
// Mirrors continuum-sage `dataflow` frame stamps (core/continuum-sage/src/dataflow/). The fork carries its own because
// continuum-sage is Rust and cannot run inside a ggml callback or a Metal completion handler.
#pragma once

#include <cstdint>

namespace llama_sage {

// Monotonic frame number; every publication carries the frame it was computed for.
struct frame_no {
    uint64_t v = 0;
    friend bool operator==(frame_no a, frame_no b) { return a.v == b.v; }
    friend bool operator!=(frame_no a, frame_no b) { return a.v != b.v; }
    friend bool operator< (frame_no a, frame_no b) { return a.v <  b.v; }
    friend bool operator<=(frame_no a, frame_no b) { return a.v <= b.v; }
};

template <class T>
struct versioned {
    frame_no frame;
    T        value;
};

} // namespace llama_sage
