#pragma once

// Continuum fork (CONTINUUM-ENGINE 4.14): a persona's execution state, out of the memory pool, as native blocks.
// Moving a persona between the pool and host memory is raw row copies plus her small records; nothing is walked,
// serialized or recomputed. Every move is two-phase: check (decides every condition, reserves the destination and every
// byte and node the commit needs; refuses with a typed outcome) and commit (copies, swaps and reserved-node inserts:
// nothing allocates, so it cannot fail), so a refusal never leaves her split.

#include "llama.h"
#include "llama-kv-cells.h"
#include "llama-persona-rows.h"
#include "ggml-cpp.h"

#include <cstdint>
#include <set>
#include <vector>

// her attention KV in storage of her own, for life, on the Core (one stream): per KV layer a K and a V tensor shaped
// exactly as the Core's one stream, over memory the caller owns (her mapped file). The stream views it while she is
// bound; it never changes hands.
class llama_kv_cache;

struct llama_kv_storage {
    std::vector<ggml_context_ptr>        ctxs; // her tensors' metadata
    std::vector<ggml_backend_buffer_ptr> bufs; // the memory her tensors point into (hers for life)
    std::vector<ggml_tensor *> k; // per KV layer
    std::vector<ggml_tensor *> v; // per KV layer (nullptr for a layer without V)
    // the cache whose stream views this storage now, or nullptr: a storage dropped while viewed first
    // points that stream back at its own memory, so a stream never views freed memory
    llama_kv_cache * viewer = nullptr;
    // nonzero only when her storage is memory the caller owns (her mapped file): her rows are already in it, so
    // her record never carries them, and a record that says so binds only to storage of exactly these bytes
    size_t attached_bytes = 0;
    bool held() const { return !k.empty(); }

    llama_kv_storage() = default;
    llama_kv_storage(const llama_kv_storage &) = delete;
    llama_kv_storage & operator=(const llama_kv_storage &) = delete;
    llama_kv_storage(llama_kv_storage && other) noexcept;
    llama_kv_storage & operator=(llama_kv_storage && other) noexcept;
    ~llama_kv_storage();
};

// her attention state: per KV layer, the rows she uses of one stream, and her cell metadata OWNED here (exchanged with
// the stream's by swap; the stream receives an already-empty object, so a move never resets or walks cells)
struct llama_kv_stream_blocks {
    uint32_t                          n_rows = 0;
    // the Core (one stream): her KV in her own storage, exchanged by pointer (k and v below stay empty)
    llama_kv_storage                  storage;
    // no storage of her own (a discrete device): her rows copied out, held in pinned host memory
    std::vector<llama_persona_rows> k;     // per KV layer: n_rows rows of K
    std::vector<llama_persona_rows> v;     // per KV layer: n_rows rows of V (empty for a layer without V)
    // which rows these are: set when a stream is loaded from them, cleared when the CPU writes them (a file restore).
    // A stream remembers whose rows it was loaded from and how many it still holds unchanged, so her next save copies
    // only the rows past those (a context only appends: a switch moves her new rows, never her whole history)
    uint64_t                        rows_id = 0;
    llama_kv_cells                    cells; // hers while she is out; an empty, stream-sized object while she is in
};

// a memory tensor's own data, recorded before its first view so a view can point it back (llama-persona-view.h)
struct llama_persona_memory {
    void *                data   = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    void *                extra  = nullptr;
};

// a mind's tensors shaped exactly as a memory's own list, and the memory they live in (llama-persona-view.h)
struct llama_persona_tensors {
    std::vector<ggml_context_ptr>        ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;
    std::vector<ggml_tensor *>           t;
};

// her recurrent state in storage of her own, for life, on the Core (one cell, so each layer's r, s and p tensors are
// exactly her rows in every snapshot group): the memory views it while she is bound, so a switch copies none of it
// (UNIFIED-PAGING.md, slice 2c). Laid out after her KV in the same run of memory.
class llama_memory_recurrent;

struct llama_rs_storage {
    llama_persona_tensors    own; // per recurrent layer r, s, p (nullptr where the memory has none), layer-major
    // the memory viewing this storage now, or nullptr: a storage dropped while viewed first points it back
    llama_memory_recurrent * viewer = nullptr;
    bool held() const { return !own.t.empty(); }

    llama_rs_storage() = default;
    llama_rs_storage(const llama_rs_storage &) = delete;
    llama_rs_storage & operator=(const llama_rs_storage &) = delete;
    llama_rs_storage(llama_rs_storage && other) noexcept;
    llama_rs_storage & operator=(llama_rs_storage && other) noexcept;
    ~llama_rs_storage();
};

// her recurrent state: per layer, her row in every snapshot group (live group 0, then the rollback groups), and her
// cell's record
struct llama_rs_seq_blocks {
    bool                              has_state = false;
    llama_pos                         pos       = -1;
    uint32_t                          rs_idx    = 0;
    // the Core: her rows in her own storage, viewed by pointer (r and s below stay empty)
    llama_rs_storage                  storage;
    std::vector<llama_persona_rows> r; // per layer: (1 + n_rs_seq) rows of r, group-major
    std::vector<llama_persona_rows> s; // per layer: (1 + n_rs_seq) rows of s, group-major
};

// the byte geometry of this memory's rows, recorded once by persona_prepare from the memory's own tensors: a read of her
// file checks every length against it BEFORE allocating, so a truncated or foreign file is refused without sizing any
// buffer from what the file claims (Codex on CambrianTech/llama.cpp#155)
struct llama_persona_geometry {
    std::vector<size_t> k_row;   // per KV layer: bytes of one K row
    std::vector<size_t> v_row;   // per KV layer: bytes of one V row (0 for a layer without V)
    std::vector<size_t> r_bytes; // per recurrent layer: bytes of her r rows in every snapshot group (0 without r)
    std::vector<size_t> s_bytes; // per recurrent layer: bytes of her s rows in every snapshot group (0 without s)
};

// her identity travels with her blocks: the sequence her metadata is tagged with, and the layout of the memory they
// were prepared for (a fingerprint of layer count, stream size, row types and sizes, snapshot groups)
// Who a move is for: the persona and epoch whose token history the blocks belong to.
struct llama_persona_identity {
    uint64_t persona = 0;
    uint64_t epoch   = 0;
};

// what her last save or load moved: the receipt a swap reports, counted as queued (bytes, never estimated)
struct llama_persona_traffic {
    uint64_t kv        = 0; // attention rows copied
    uint64_t rs        = 0; // recurrent rows copied
    uint64_t kept_rows = 0; // attention rows a save did not copy: the stream still held them as she was loaded
    uint64_t waited    = 0; // backends this move waited on for her previous move's copies (0: they had landed)
    uint64_t move      = 0; // which of her moves this is (her blocks count them from 1): what its device time names
};

struct llama_persona_blocks {
    // what her last move left queued on the device (llama-persona-rows.h): declared first, so a move-assign settles it
    // before her old rows are replaced, and settled by the destructor before any row is freed
    llama_persona_pending  pending;
    // why her last file write or read failed (llama_persona_last_io_failure): written by those calls, which take her const
    mutable llama_persona_io_receipt io_failed { LLAMA_PERSONA_IO_NONE, 0 };
    llama_seq_id           seq       = -1;
    // whose blocks these are: the owner of her token history when they were saved (persona + epoch), stamped by a
    // completed save and checked by every load, native or public, before anything is written; never retagged
    bool                   owned       = false;
    uint64_t               owner       = 0;
    uint64_t               owner_epoch = 0;

    bool belongs_to(const llama_persona_identity & who) const {
        return !owned || (owner == who.persona && owner_epoch == who.epoch);
    }
    uint64_t               kv_layout = 0;
    // the attention layout without the stream size (layers, row types and widths): a file restores her into any stream of
    // this memory that holds her rows, whatever window a restart's planner chose (CONTINUUM-ENGINE 4.16)
    uint64_t               kv_rows   = 0;
    uint64_t               rs_layout = 0;
    // A saved mind owns one recurrent cell. The groups, layers, types and widths
    // still identify its rows when the next context has a different cell count.
    uint64_t               rs_rows = 0;
    bool accepts_recorded_rs(uint64_t layout, bool recorded_context) const {
        return layout == rs_rows || (recorded_context && layout == rs_layout);
    }
    llama_persona_geometry geometry;
    llama_kv_stream_blocks kv;
    llama_rs_seq_blocks    rs;
    llama_persona_traffic  moved; // her last move's copies (reset as each save or load begins)
    uint64_t               moves = 0; // her moves so far

    llama_persona_blocks() = default;
    llama_persona_blocks(llama_persona_blocks &&) noexcept = default;
    llama_persona_blocks & operator=(llama_persona_blocks &&) noexcept = default;
    ~llama_persona_blocks() { pending.settle(); }
};

// where a load puts her, reserved by the check phase: the attention stream, the recurrent cell, and the cell's
// sequence-set node (built in the check phase so the commit inserts it without allocating)
struct llama_persona_slot {
    uint32_t                          stream = 0;
    int32_t                           cell   = -1;
    std::set<llama_seq_id>::node_type node;
};

enum class llama_persona_move {
    done,
    unsupported,        // this memory has no persona move
    no_such_stream,     // stream out of range, or the cache is unified (one stream holds every sequence)
    transposed_v,       // V is stored transposed (flash attention off): her V rows are not contiguous
    stream_not_empty,   // a load requires an empty stream
    cells_not_prepared, // her blocks do not hold an empty, stream-sized cells object (persona_prepare once)
    layout_mismatch,    // her blocks do not match this memory's layers, row sizes or groups
    invalid_seq,        // sequence id out of range
    seq_holds_state,    // a load requires her sequence to hold no state
    shared_cell,        // her recurrent cell is shared with another sequence: not hers alone to move
    no_free_cell,       // no free recurrent cell to load into
    wrong_persona,      // her blocks belong to another sequence (her metadata is tagged with it; never retagged)
    invalid_rollback,   // her rollback index exceeds this memory's snapshot groups
    wrong_owner,        // her blocks were saved by another persona or another epoch of her
    out_of_memory,      // growing or shrinking her token history failed to allocate; nothing changed
    no_empty_stream,    // a bind found no empty stream to place her in
    no_checkpoint,      // a rewind was asked of a checkpoint never taken
    checkpoint_ahead,   // a rewind was asked to a position past what she holds: a rewind never moves forward
    checkpoint_stale,   // her cells are not the lineage the checkpoint was taken from, or were cut at or below it since
    io_error,           // her blocks' file could not be written or read whole
    file_mismatch,      // her blocks' file is not hers or not this memory's (owner, epoch, layout, sizes): nothing was read
};

// A copy of a bound persona at one of her positions, taken WITHOUT moving her: her recurrent rows (every snapshot
// group), her recurrent position and rollback index. Her attention KV is not copied: it stays in place, and a rewind
// cuts it back past the checkpoint's position. So a checkpoint costs her recurrent rows, never her KV (CONTINUUM-ENGINE
// 4.15: a request whose prefix matches her up to a stable boundary prefills only what follows it).
struct llama_persona_checkpoint_blocks {
    bool                taken     = false;
    llama_seq_id        seq       = -1;
    llama_pos           pos       = -1; // her last position held when taken (attention and recurrent agree)
    // whose it is (the persona and epoch it was taken for) and the lineage of the cells it was taken from: a rewind is
    // refused for another owner, or for cells that are not that lineage or were cut at or below `pos` since (a slot
    // reused by another mind, a restart, an eviction), so her rows are never spliced onto someone else's KV
    llama_persona_identity owner;
    uint64_t            lineage   = 0;
    llama_kv_cells::checkpoint_position mark;
    uint64_t            rs_layout = 0;
    llama_rs_seq_blocks rs;
};

const char * llama_persona_move_name(llama_persona_move m);
