#pragma once

// Continuum fork: device-timed events, for a receipt of how long queued work took on the device itself (a mind's row
// copies, UNIFIED-PAGING.md), read after it landed so nothing waits to measure it. A backend offers them through its
// registry's proc address "ggml_backend_timed_events"; a backend without them returns NULL, and its work is untimed.

#include "ggml-backend.h"

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_backend_timed_events_i {
    // An event that can be timed against another of the same backend's (recorded and freed through the plain event API).
    ggml_backend_event_t (*event_new_timed)(ggml_backend_t backend);
    // Whether everything queued before the event's record has run, without waiting.
    bool (*event_done)(ggml_backend_event_t event);
    // Device time between two recorded, completed events, in microseconds; false when either has not completed.
    bool (*elapsed_us)(ggml_backend_event_t start, ggml_backend_event_t end, uint64_t * us);
};

#define GGML_BACKEND_TIMED_EVENTS_PROC "ggml_backend_timed_events"

#ifdef __cplusplus
}
#endif
