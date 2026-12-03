// Continuum fork: CUDA events created with timing (ggml-backend-timing.h). The plain events the backend makes are
// created with cudaEventDisableTiming, which is right for ordering; these are only for receipts.

#include "timed-events.cuh"

#include "common.cuh"
#include "ggml-backend-impl.h"
#include "ggml-backend-timing.h"

#include <cstring>

// HIP and MUSA build these sources too; their vendor maps carry no event query or elapsed time, so their native names
// are chosen here (no vendor header is edited). Event creation uses the already-mapped cudaEventCreateWithFlags.
#if defined(GGML_USE_HIP)
#define TIMED_EVENT_QUERY   hipEventQuery
#define TIMED_NOT_READY     hipErrorNotReady
#define TIMED_ELAPSED_TIME  hipEventElapsedTime
#elif defined(GGML_USE_MUSA)
#define TIMED_EVENT_QUERY   musaEventQuery
#define TIMED_NOT_READY     musaErrorNotReady
#define TIMED_ELAPSED_TIME  musaEventElapsedTime
#else
#define TIMED_EVENT_QUERY   cudaEventQuery
#define TIMED_NOT_READY     cudaErrorNotReady
#define TIMED_ELAPSED_TIME  cudaEventElapsedTime
#endif

static ggml_backend_event_t cuda_event_new_timed(ggml_backend_t backend) {
    auto * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    cudaEvent_t event;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, 0)); // timing on: no cudaEventDisableTiming
    return new ggml_backend_event { /* .device = */ backend->device, /* .context = */ event };
}

static bool cuda_event_done(ggml_backend_event_t event) {
    const auto state = TIMED_EVENT_QUERY((cudaEvent_t) event->context);
    if (state == TIMED_NOT_READY) {
        return false;
    }
    CUDA_CHECK(state);
    return true;
}

static bool cuda_elapsed_us(ggml_backend_event_t start, ggml_backend_event_t end, uint64_t * us) {
    if (!cuda_event_done(start) || !cuda_event_done(end)) {
        return false;
    }
    float ms = 0.0f;
    CUDA_CHECK(TIMED_ELAPSED_TIME(&ms, (cudaEvent_t) start->context, (cudaEvent_t) end->context));
    *us = (uint64_t) (ms * 1000.0f);
    return true;
}

static const ggml_backend_timed_events_i cuda_timed_events = {
    /* .event_new_timed = */ cuda_event_new_timed,
    /* .event_done      = */ cuda_event_done,
    /* .elapsed_us      = */ cuda_elapsed_us,
};

void * ggml_cuda_continuum_proc(const char * name) {
    if (std::strcmp(name, GGML_BACKEND_TIMED_EVENTS_PROC) == 0) {
        return (void *) &cuda_timed_events;
    }
    return nullptr;
}
