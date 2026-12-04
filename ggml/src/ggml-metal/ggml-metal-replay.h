#pragma once

// Continuum fork: a reused graph is encoded once and its encoder calls are replayed on every later compute.
//
// For a graph the scheduler hands back with the same non-zero uid (llama reuses a decode graph token after
// token), every op's encode is a pure function of the graph: the same pipelines, argument bytes, buffers,
// threadgroup memory, dispatch sizes and barriers. The first compute records that call stream per command
// buffer; later computes replay it and skip the op layer (pipeline name formatting and lookup, fusion checks,
// argument building, concurrency analysis). A stream records raw buffer handles, so any Metal buffer free
// retires every stream recorded before it.

#include "ggml-metal-device.h"

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ggml_metal_replay * ggml_metal_replay_t;

ggml_metal_replay_t ggml_metal_replay_init(void);
void                ggml_metal_replay_free(ggml_metal_replay_t replay);

// true when replay holds the finished stream of nodes [i0, i1) of graph uid, recorded since the last buffer free
bool ggml_metal_replay_ready(ggml_metal_replay_t replay, uint64_t uid, int i0, int i1);

// the encoder calls made on this thread are recorded into replay until ggml_metal_replay_finish;
// a stream finished incomplete (an encode that stopped early) is never replayed
void ggml_metal_replay_record(ggml_metal_replay_t replay, uint64_t uid, int i0, int i1);
void ggml_metal_replay_finish(ggml_metal_replay_t replay, bool complete);

// issues the recorded stream through the encoder wrappers
void ggml_metal_replay_run(ggml_metal_replay_t replay, ggml_metal_encoder_t encoder);

// a Metal buffer was freed: every stream recorded so far may hold its handle
void ggml_metal_replay_buffers_changed(void);

// the hooks in the encoder wrappers (ggml-metal-device.m): each appends to the stream this thread records
ggml_metal_replay_t ggml_metal_replay_recording(void);
void ggml_metal_replay_push_pipeline(ggml_metal_replay_t replay, ggml_metal_pipeline_t pipeline);
void ggml_metal_replay_push_bytes   (ggml_metal_replay_t replay, const void * data, size_t size, int idx);
void ggml_metal_replay_push_buffer  (ggml_metal_replay_t replay, struct ggml_metal_buffer_id buffer, int idx);
void ggml_metal_replay_push_tg_mem  (ggml_metal_replay_t replay, size_t size, int idx);
void ggml_metal_replay_push_dispatch(ggml_metal_replay_t replay, int tg0, int tg1, int tg2, int tptg0, int tptg1, int tptg2);
void ggml_metal_replay_push_barrier (ggml_metal_replay_t replay);

#ifdef __cplusplus
}
#endif
