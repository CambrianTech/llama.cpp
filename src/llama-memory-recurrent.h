#pragma once

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-memory.h"

#include <map>
#include <set>
#include <vector>

//
// llama_memory_recurrent
//

// TODO: extract the cache state used for graph computation into llama_memory_recurrent_context_i
//       see the implementation of llama_kv_cache_context_i for an example how to do it
class llama_memory_recurrent : public llama_memory_i {
public:
    llama_memory_recurrent(
            const llama_model & model,
                         bool   no_alloc,
                    ggml_type   type_r,
                    ggml_type   type_s,
                         bool   offload,
                     uint32_t   mem_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_rs_seq,
                         bool   rs_replay,
        const layer_filter_cb & filter);

    ~llama_memory_recurrent(); // Continuum fork: lets go of the storage it views (llama-persona-recurrent-storage.cpp)

    //
    // llama_memory_i
    //

    const char * training_error(const llama_batch & batch, bool flash_attn) const override;

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;
    llama_memory_context_ptr init_full_single_stream(uint32_t rows) override { (void) rows; return init_full(); } // recurrent state has no rows to bound

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;
    bool has_pending_update() const override { return false; }

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;
    std::vector<llama_memory_cells> cell_usage() const override;

    bool prepare(const std::vector<llama_ubatch> & ubatches);
    bool has_protected_graph_range() const { return protected_count != 0; }
    void protect_graph_range(uint32_t first, uint32_t count) { protected_first = first; protected_count = count; }

    // find a contiguous slot of memory cells and emplace the ubatch there
    bool find_slot(const llama_ubatch & ubatch);

    bool get_can_shift() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    uint32_t head = 0; // the location where the batch will be placed in the cache (see find_slot())
    uint32_t size = 0; // total number of cells, shared across all sequences
    uint32_t used = 0; // used cells (i.e. at least one seq_id)

    // number of recurrent-state snapshots per seq for rollback; tensors are widened to (1 + n_rs_seq) groups
    uint32_t n_rs_seq = 0;

    // per-seq rollback index
    std::vector<uint32_t> rs_idx;

    // deferred commit: keep one state plane plus the inputs of the last ubatch, replay the accepted part in the next ubatch
    bool rs_replay = false;

    void set_rs_idx(llama_seq_id seq_id, uint32_t idx);

    // Continuum fork (CONTINUUM-ENGINE 4.14): her row in every snapshot group copied raw, her cell's record carried;
    // a load takes the free cell reserved by check_load (a search over this memory's cells, one per sequence slot:
    // bounded by the slot count, not by context length). Her sequence id is kept.
    llama_persona_move persona_prepare(llama_persona_blocks & blocks) const override;
    uint64_t persona_layout() const { return persona_layout_id; }
    llama_persona_move persona_check_save(llama_seq_id seq_id, llama_persona_blocks & out) const override;
    llama_device_access persona_save_access(llama_seq_id seq_id, const llama_persona_blocks & out) const override;
    llama_device_access persona_load_access(const llama_persona_blocks & in) const override;
    llama_persona_move persona_check_load(llama_seq_id seq_id, uint32_t stream, const llama_persona_blocks & in,
                                          llama_persona_slot & slot) const override;
    void persona_commit_save(llama_seq_id seq_id, llama_persona_blocks & out) override;
    void persona_commit_load(llama_seq_id seq_id, llama_persona_slot & slot, llama_persona_blocks & in) override;
    // Her recurrent rows for a checkpoint and a rewind, used only by the hybrid memory, whose attention half checks the
    // lineage, the newest-take serial and the lowest cut before these run. Standalone recurrent memory has no lineage to
    // check, so it does not override the checkpoint verbs: a checkpoint of it is refused as unsupported, never rewound
    // onto a reused slot (Codex on CambrianTech/llama.cpp#153).
    llama_persona_move persona_check_checkpoint_rows(llama_seq_id seq_id, llama_persona_checkpoint_blocks & out) const;
    void persona_commit_checkpoint_rows(llama_seq_id seq_id, llama_persona_checkpoint_blocks & out);
    llama_persona_move persona_check_rewind_rows(llama_seq_id seq_id, const llama_persona_checkpoint_blocks & in) const;
    void persona_commit_rewind_rows(llama_seq_id seq_id, const llama_persona_checkpoint_blocks & in);

    // Her recurrent state by pointer (llama-persona-recurrent-storage.cpp, UNIFIED-PAGING slice 2c): on the Core's one
    // cell each layer's r, s and p tensors are exactly her rows, so binding her points them at her storage and parking
    // her points them back; no row is copied.
    bool persona_by_pointer() const;
    std::vector<ggml_tensor *> persona_tensors() const; // per layer r, s, p (nullptr where absent), layer-major
    void persona_view(llama_rs_storage * storage);
    void persona_copy_with(const llama_persona_copier * copier) override;
    bool persona_copies_queued() const; // every state tensor's copy runs on its device's queue
    bool persona_clear_view(); // zero what the memory reads now, never a parked mind's storage
    size_t persona_storage_bytes() const override;
    bool persona_storage_viewable() const override;
    llama_persona_move persona_reserve_storage(llama_persona_blocks & blocks) const override;
    llama_persona_move persona_attach_storage(llama_persona_blocks & blocks, void * base, size_t bytes) const override;

    // an undo of a draft is pending on this sequence: its next read takes a snapshot group, not the
    // live state (group 0) a training graph reads and writes (llm_graph_context::rs_keep)
    bool rollback_pending(llama_seq_id seq_id) const {
        return n_rs_seq > 0 && seq_id >= 0 && (size_t) seq_id < rs_idx.size() && rs_idx[seq_id] != 0;
    }

    // computed before each graph build
    uint32_t n = 0;

    // first zero-ed state
    int32_t rs_z = -1;

    // TODO: optimize for recurrent state needs
    struct mem_cell {
        llama_pos pos  = -1;
        int32_t   src  = -1; // used to know where states should be copied from
        int32_t   src0 = -1; // like src, but only used when setting the inputs (allowing to copy once)
        int32_t   tail = -1;

        // largest rollback whose snapshot the last ubatch guarantees: a ubatch of n <= n_rs_seq + 1 tokens
        // writes snapshots 0..n-1, a longer one only guarantees the final state (ggml_ssm_scan)
        uint32_t rs_max = 0;

        // rs_replay: valid tokens in the pending rows, and the pending tokens the current ubatch replays
        uint32_t rs_pend = 0;
        uint32_t rs_rep  = 0;

        std::set<llama_seq_id> seq_id;

        bool has_seq_id(const llama_seq_id & id) const {
            return seq_id.find(id) != seq_id.end();
        }

        bool is_empty() const {
            return seq_id.empty();
        }

        bool is_same_seq(const mem_cell & other) const {
            return seq_id == other.seq_id;
        }
    };

    std::vector<mem_cell> cells;

    // per layer
    std::vector<ggml_tensor *> r_l;
    std::vector<ggml_tensor *> s_l;
    // a second conv history that must stay replicated across devices, so it cannot share the r row
    std::vector<ggml_tensor *> p_l;
    // rs_replay pending gdn inputs: k, v, and the gates then the betas
    std::vector<ggml_tensor *> spk_l;
    std::vector<ggml_tensor *> spv_l;
    std::vector<ggml_tensor *> spgb_l;

private:
    uint32_t protected_first = 0, protected_count = 0;

    // this memory's persona layout fingerprint, computed once at construction (the allocation layout is immutable)
    uint64_t persona_layout_id = 0;
    uint64_t compute_persona_layout() const;
    std::vector<llama_persona_memory> persona_own;        // per layer r, s, p: this memory's own, before its first view
    llama_rs_storage *                persona_viewed = nullptr; // the mind's storage this memory views now, or nullptr
    const llama_persona_copier *      persona_copier = nullptr; // how her rows move without storage of her own (the context's)
    //const llama_model & model;
    const llama_hparams & hparams;

    const uint32_t n_seq_max = 1;

    // ggml contexts for the RS cache along with the allocated backend buffers:
    llama_memory_bufs ctxs_bufs;

    // true if no layers - can happen if the layer filter removes all layers
    bool is_empty() const;

    size_t total_size() const;

    size_t size_r_bytes() const;
    size_t size_s_bytes() const;
    size_t size_p_bytes() const;

    void state_write_meta(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges, llama_seq_id seq_id = -1) const;
    void state_write_data(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges) const;

    bool state_read_meta(llama_io_read_i & io, uint32_t cell_count, llama_seq_id dest_seq_id = -1);
    bool state_read_data(llama_io_read_i & io, uint32_t cell_count);

    void state_clear(llama_seq_id seq_id, uint32_t cell_head, uint32_t cell_count);
};

class llama_memory_recurrent_context : public llama_memory_context_i {
public:
    // used for errors
    llama_memory_recurrent_context(llama_memory_status status);

    // used to create a full-cache or update context
    llama_memory_recurrent_context(
            llama_memory_recurrent * mem);

    // used to create a batch processing context from a batch
    llama_memory_recurrent_context(
            llama_memory_recurrent * mem,
            std::vector<llama_ubatch> ubatches);

    virtual ~llama_memory_recurrent_context();

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    //
    // llama_memory_recurrent_context specific API
    //

    uint32_t get_n_rs() const;
    uint32_t get_head() const;
    int32_t  get_rs_z() const;
    uint32_t get_size() const;
    bool     get_rs_in_place() const; // every state of the ubatch is read from its own cell

    ggml_tensor * get_r_l(int32_t il) const;
    ggml_tensor * get_s_l(int32_t il) const;
    ggml_tensor * get_p_l(int32_t il) const;
    ggml_tensor * get_spk_l (int32_t il) const;
    ggml_tensor * get_spv_l (int32_t il) const;
    ggml_tensor * get_spgb_l(int32_t il) const;

    int32_t s_copy(int i) const;

    bool     get_rs_replay() const;
    bool     get_rs_snapshots() const; // rollback keeps per-seq snapshots: the states are never in place
    uint32_t get_rs_rep(int i) const; // pending tokens replayed by ubatch seq i

private:
    const llama_memory_status status;

    llama_memory_recurrent * mem;

    size_t i_next = 0;

    std::vector<llama_ubatch> ubatches;

    //
    // data needed for building the compute graph for the current ubatch:
    // A later sequence may change the memory owner's current batch before this
    // context's retained graph inputs are populated.
    uint32_t batch_head = 0, batch_n = 0;
    int32_t batch_rs_z = 0;
    //

    const bool is_full = false;
};
