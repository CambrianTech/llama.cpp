// Continuum fork: CUDA events created with timing (ggml-backend-timing.h). The plain events the backend makes are
// created with cudaEventDisableTiming, which is right for ordering; these are only for receipts.

#include "timed-events.cuh"

#include "common.cuh"
#include "ggml-backend-impl.h"
#include "ggml-backend-timing.h"

#include <cstring>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// (HIP and MUSA build these sources too, and their vendor maps carry no event query or elapsed time: they offer no
// timed events, and a copy there is untimed, never wrong.)
static ggml_backend_event_t cuda_event_new_timed(ggml_backend_t backend) {
    auto * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    cudaEvent_t event;
    CUDA_CHECK(cudaEventCreate(&event)); // timing on: the default flags
    return new ggml_backend_event { /* .device = */ backend->device, /* .context = */ event };
}

static bool cuda_event_done(ggml_backend_event_t event) {
    const cudaError_t state = cudaEventQuery((cudaEvent_t) event->context);
    if (state == cudaErrorNotReady) {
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
    CUDA_CHECK(cudaEventElapsedTime(&ms, (cudaEvent_t) start->context, (cudaEvent_t) end->context));
    *us = (uint64_t) (ms * 1000.0f);
    return true;
}

static const ggml_backend_timed_events_i cuda_timed_events = {
    /* .event_new_timed = */ cuda_event_new_timed,
    /* .event_done      = */ cuda_event_done,
    /* .elapsed_us      = */ cuda_elapsed_us,
};

#endif

void * ggml_cuda_continuum_proc(const char * name) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (std::strcmp(name, GGML_BACKEND_TIMED_EVENTS_PROC) == 0) {
        return (void *) &cuda_timed_events;
    }
#else
    GGML_UNUSED(name);
#endif
    return nullptr;
}
