#import "ggml-metal-replay.h"

#import "ggml-impl.h"

#include <stdlib.h>
#include <string.h>

// Continuum fork: record a reused graph's encoder calls once, replay them on every later compute (ggml-metal-replay.h)

enum ggml_metal_replay_kind {
    GGML_METAL_REPLAY_PIPELINE,
    GGML_METAL_REPLAY_BYTES,
    GGML_METAL_REPLAY_BUFFER,
    GGML_METAL_REPLAY_TG_MEM,
    GGML_METAL_REPLAY_DISPATCH,
    GGML_METAL_REPLAY_BARRIER,
};

struct ggml_metal_replay_cmd {
    enum ggml_metal_replay_kind kind;
    int idx;
    union {
        ggml_metal_pipeline_t       pipeline;
        struct { size_t off, size; } bytes; // a range of the stream's byte arena
        struct ggml_metal_buffer_id buffer;
        size_t                      tg_mem;
        int                         grid[6];
    };
};

struct ggml_metal_replay {
    struct ggml_metal_replay_cmd * cmds;
    size_t n_cmds;
    size_t cap_cmds;

    uint8_t * arena;
    size_t n_arena;
    size_t cap_arena;

    uint64_t uid;
    int i0;
    int i1;
    uint64_t generation; // the buffer generation the stream was recorded in
    bool finished;
};

static uint64_t g_ggml_metal_replay_generation = 0;

static _Thread_local ggml_metal_replay_t g_ggml_metal_replay_recording = NULL;

static uint64_t ggml_metal_replay_generation(void) {
    return __atomic_load_n(&g_ggml_metal_replay_generation, __ATOMIC_ACQUIRE);
}

void ggml_metal_replay_buffers_changed(void) {
    __atomic_fetch_add(&g_ggml_metal_replay_generation, 1, __ATOMIC_ACQ_REL);
}

ggml_metal_replay_t ggml_metal_replay_init(void) {
    ggml_metal_replay_t res = calloc(1, sizeof(struct ggml_metal_replay));
    GGML_ASSERT(res != NULL);
    return res;
}

void ggml_metal_replay_free(ggml_metal_replay_t replay) {
    if (replay == NULL) {
        return;
    }
    free(replay->cmds);
    free(replay->arena);
    free(replay);
}

bool ggml_metal_replay_ready(ggml_metal_replay_t replay, uint64_t uid, int i0, int i1) {
    return uid != 0 && replay->finished && replay->uid == uid && replay->i0 == i0 && replay->i1 == i1 &&
           replay->generation == ggml_metal_replay_generation();
}

void ggml_metal_replay_record(ggml_metal_replay_t replay, uint64_t uid, int i0, int i1) {
    replay->n_cmds     = 0;
    replay->n_arena    = 0;
    replay->uid        = uid;
    replay->i0         = i0;
    replay->i1         = i1;
    replay->generation = ggml_metal_replay_generation();
    replay->finished   = false;

    g_ggml_metal_replay_recording = replay;
}

void ggml_metal_replay_finish(ggml_metal_replay_t replay, bool complete) {
    GGML_ASSERT(g_ggml_metal_replay_recording == replay);
    g_ggml_metal_replay_recording = NULL;
    replay->finished = complete;
}

ggml_metal_replay_t ggml_metal_replay_recording(void) {
    return g_ggml_metal_replay_recording;
}

static struct ggml_metal_replay_cmd * ggml_metal_replay_push(ggml_metal_replay_t replay, enum ggml_metal_replay_kind kind, int idx) {
    if (replay->n_cmds == replay->cap_cmds) {
        replay->cap_cmds = replay->cap_cmds ? 2*replay->cap_cmds : 4096;
        replay->cmds = realloc(replay->cmds, replay->cap_cmds*sizeof(struct ggml_metal_replay_cmd));
        GGML_ASSERT(replay->cmds != NULL);
    }
    struct ggml_metal_replay_cmd * cmd = &replay->cmds[replay->n_cmds++];
    cmd->kind = kind;
    cmd->idx  = idx;
    return cmd;
}

void ggml_metal_replay_push_pipeline(ggml_metal_replay_t replay, ggml_metal_pipeline_t pipeline) {
    ggml_metal_replay_push(replay, GGML_METAL_REPLAY_PIPELINE, 0)->pipeline = pipeline;
}

void ggml_metal_replay_push_bytes(ggml_metal_replay_t replay, const void * data, size_t size, int idx) {
    if (replay->n_arena + size > replay->cap_arena) {
        size_t cap = replay->cap_arena ? replay->cap_arena : 64*1024;
        while (cap < replay->n_arena + size) {
            cap *= 2;
        }
        replay->arena = realloc(replay->arena, cap);
        GGML_ASSERT(replay->arena != NULL);
        replay->cap_arena = cap;
    }
    memcpy(replay->arena + replay->n_arena, data, size);

    struct ggml_metal_replay_cmd * cmd = ggml_metal_replay_push(replay, GGML_METAL_REPLAY_BYTES, idx);
    cmd->bytes.off  = replay->n_arena;
    cmd->bytes.size = size;

    replay->n_arena += size;
}

void ggml_metal_replay_push_buffer(ggml_metal_replay_t replay, struct ggml_metal_buffer_id buffer, int idx) {
    ggml_metal_replay_push(replay, GGML_METAL_REPLAY_BUFFER, idx)->buffer = buffer;
}

void ggml_metal_replay_push_tg_mem(ggml_metal_replay_t replay, size_t size, int idx) {
    ggml_metal_replay_push(replay, GGML_METAL_REPLAY_TG_MEM, idx)->tg_mem = size;
}

void ggml_metal_replay_push_dispatch(ggml_metal_replay_t replay, int tg0, int tg1, int tg2, int tptg0, int tptg1, int tptg2) {
    struct ggml_metal_replay_cmd * cmd = ggml_metal_replay_push(replay, GGML_METAL_REPLAY_DISPATCH, 0);
    cmd->grid[0] = tg0;   cmd->grid[1] = tg1;   cmd->grid[2] = tg2;
    cmd->grid[3] = tptg0; cmd->grid[4] = tptg1; cmd->grid[5] = tptg2;
}

void ggml_metal_replay_push_barrier(ggml_metal_replay_t replay) {
    ggml_metal_replay_push(replay, GGML_METAL_REPLAY_BARRIER, 0);
}

void ggml_metal_replay_run(ggml_metal_replay_t replay, ggml_metal_encoder_t encoder) {
    GGML_ASSERT(g_ggml_metal_replay_recording == NULL);

    for (size_t i = 0; i < replay->n_cmds; ++i) {
        const struct ggml_metal_replay_cmd * cmd = &replay->cmds[i];
        switch (cmd->kind) {
            case GGML_METAL_REPLAY_PIPELINE:
                ggml_metal_encoder_set_pipeline(encoder, (struct ggml_metal_pipeline_with_params) { .pipeline = cmd->pipeline });
                break;
            case GGML_METAL_REPLAY_BYTES:
                ggml_metal_encoder_set_bytes(encoder, replay->arena + cmd->bytes.off, cmd->bytes.size, cmd->idx);
                break;
            case GGML_METAL_REPLAY_BUFFER:
                ggml_metal_encoder_set_buffer(encoder, cmd->buffer, cmd->idx);
                break;
            case GGML_METAL_REPLAY_TG_MEM:
                ggml_metal_encoder_set_threadgroup_memory_size(encoder, cmd->tg_mem, cmd->idx);
                break;
            case GGML_METAL_REPLAY_DISPATCH:
                ggml_metal_encoder_dispatch_threadgroups(encoder, cmd->grid[0], cmd->grid[1], cmd->grid[2],
                                                                  cmd->grid[3], cmd->grid[4], cmd->grid[5]);
                break;
            case GGML_METAL_REPLAY_BARRIER:
                ggml_metal_encoder_memory_barrier(encoder);
                break;
        }
    }
}
