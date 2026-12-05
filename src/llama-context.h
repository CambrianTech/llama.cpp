#pragma once

#include "llama.h"
#include "llama-ext.h"
#include "llama-cparams.h"
#include "llama-graph.h"
#include "llama-adapter.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-moe-cache.h"
#include "llama-lived-routing.h"
#include "llama-graph-slots.h"
#include "llama-output-ring.h"
#include "llama-device-fences.h"

#include "ggml-cpp.h"
#include "ggml-opt.h"

#include <atomic>
#include <array>
#include <map>
#include <vector>

struct llama_model;
class llama_batch_allocr;
class llama_moe_cache;
struct llama_lm_head_coarse;

class llama_io_read_i;
class llama_io_write_i;

// "memory" as in abstract memory for the context
struct llama_memory_i;
struct llama_memory_context_i;

// stores copy of the memory in device buffer. used for fast state save/load
struct llama_memory_buffer {
    int n_tensors = 0;
    size_t total_size = 0;

    ggml_backend_buffer_ptr buf;

    ggml_context_ptr ctx;

    std::vector<ggml_tensor *> org;
    std::vector<ggml_tensor *> cpy;
};

using llama_memory_buffers = std::map<ggml_backend_buffer_type_t, llama_memory_buffer>;

struct llama_context {
    // init scheduler and compute buffers, reserve worst-case graphs
    llama_context(
            const llama_model & model,
                  llama_context_params params);

    ~llama_context();

    // reserve a new backend scheduler (if needed)
    // for example, when:
    //   - changing loras
    //   - changing samplers
    //   - changing attention type
    //   - etc.
    void sched_reserve();

    void synchronize();

    // Continuum fork (CONTINUUM-ENGINE 4.14): move a persona's state between the memory and host memory. Fences the
    // queued device work, checks every condition (reserving the destination), then commits raw copies; a refusal
    // changes nothing.
    llama_persona_move persona_prepare(llama_persona_blocks & blocks) const;
    llama_persona_move persona_save(llama_seq_id seq_id, llama_persona_blocks & out, const llama_persona_identity & who);
    llama_persona_move persona_load(llama_seq_id seq_id, uint32_t stream, llama_persona_blocks & in, const llama_persona_identity & who);
    // a move may exchange the KV storage a built graph points into: no graph is reused across it
    void persona_moved();
    void persona_copies_ready(); // Continuum: the copier her rows move by, built once the backends exist
    // load her into an empty stream the memory chooses (no_empty_stream when none is)
    llama_persona_move persona_bind(llama_seq_id seq_id, llama_persona_blocks & in, const llama_persona_identity & who);
    llama_persona_move persona_checkpoint(llama_seq_id seq_id, llama_persona_checkpoint_blocks & out, const llama_persona_identity & who);
    llama_persona_move persona_rewind(llama_seq_id seq_id, const llama_persona_checkpoint_blocks & in, const llama_persona_identity & who);
    bool opt_state_write_initial(FILE * optimizer, const char * binding);
    bool opt_state_write(FILE * optimizer, const char * binding);
    bool opt_shadow_state_write(const llama_adapter_lora * shadow, FILE * optimizer, const char * binding);
    bool opt_state_restore(llama_adapter_lora * shadow, FILE * weights, FILE * optimizer, const char * binding);
    bool opt_prepare_restore(const llama_batch & retained);

    const llama_model   & get_model()   const;
    const llama_cparams & get_cparams() const;

    ggml_backend_sched_t get_sched() const;

    uint32_t n_ctx()     const;
    uint32_t n_ctx_seq() const;
    uint32_t n_batch()   const;
    uint32_t n_ubatch()  const;
    uint32_t n_seq_max() const;

    uint32_t n_threads()       const;
    uint32_t n_threads_batch() const;

    llama_memory_t get_memory() const;

    // return true if the memory was updated
    bool memory_update(bool optimize);

    enum llama_pooling_type pooling_type() const;

    float * get_logits();
    float * get_logits_ith(int32_t i);

    float * get_embeddings();
    float * get_embeddings_ith(int32_t i);
    float * get_embeddings_seq(llama_seq_id seq_id);
    float * get_embeddings_span(int32_t span);

    float * get_embeddings_nextn();
    float * get_embeddings_nextn_ith(int32_t i);

    float * get_embeddings_layer_inp(uint32_t lid);

    ggml_tensor * get_layer_inp_dev() const { return layer_inp_dev; }
    ggml_tensor * get_h_nextn_dev()   const { return h_nextn_dev; }

    llama_token * get_sampled_tokens() const;
    llama_token   get_sampled_token_ith(int32_t idx);

    float * get_sampled_logits_ith(int32_t idx);
    size_t  get_sampled_logits_count(int32_t idx);

    float * get_sampled_probs_ith(int32_t idx);
    size_t  get_sampled_probs_count(int32_t idx);

    const llama_token * get_sampled_candidates_ith(int32_t idx);
    size_t get_sampled_candidates_count(int32_t idx);

    bool get_causal_attn() const;

    void attach_threadpool(
            ggml_threadpool_t threadpool,
            ggml_threadpool_t threadpool_batch);

    void detach_threadpool();

    void set_n_threads(int32_t n_threads, int32_t n_threads_batch);

    void set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data);

    void set_embeddings (bool value);
    void set_embeddings_nextn(bool value, bool masked);
    void set_embeddings_layer_inp(uint32_t lid, bool enable);
    void set_embeddings_layer_inp_dev(bool value);

    // whether decode accepts entries whose embd is a row of ctx_other's layer input device buffer
    bool supports_embd_row() const;

    // h_nextn device buffer, see llama_set_embeddings_nextn_dev()
    bool set_embeddings_nextn_dev(bool value);
    bool get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out);
    bool set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data);

    // state rows read from the h_nextn device buffer of ctx_src, see llama_set_ctx_state_src()
    bool set_ctx_state_src(llama_context * ctx_src);
    bool supports_state_row() const;
    void set_nextn_layer_offset(int32_t offset);
    void set_causal_attn(bool value);

    void set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end);

    // process a single ubatch with a specific graph type
    // if memory_context is provided, it will be applied first to the context's memory
    // ret contains the status of the graph computation
    // returns nullptr only if ret != GGML_STATUS_SUCCESS
    llm_graph_result * process_ubatch(
                const llama_ubatch & ubatch,
                    llm_graph_type   gtype,
            llama_memory_context_i * mctx,
                       ggml_status & ret);

    int encode(const llama_batch_ext & batch_inp);
    int decode(const llama_batch_ext & batch_inp);

    // compat version
    int encode(const llama_batch & batch_inp);
    int decode(const llama_batch & batch_inp);

    //
    // state save/load
    //

    size_t state_get_size();
    size_t state_get_data(      uint8_t * dst, size_t size);
    size_t state_set_data(const uint8_t * src, size_t size);

    size_t state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags);

    size_t state_seq_get_data(llama_seq_id seq_id,       uint8_t * dst, size_t size, llama_state_seq_flags flags);
    size_t state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags);

    bool state_load_file(
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    bool state_save_file(
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    size_t state_seq_load_file(
          llama_seq_id   seq_id,
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    size_t state_seq_file_size(llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count);

    // Continuum fork: the file body (state_seq_write_data at flags 0) through host memory
    size_t state_seq_file_body_size(llama_seq_id seq_id);
    size_t state_seq_get_file_body(llama_seq_id seq_id, uint8_t * dst, size_t size);
    size_t state_seq_set_file_body(llama_seq_id seq_id, const uint8_t * src, size_t size);

    size_t state_seq_save_file(
          llama_seq_id   seq_id,
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    //
    // perf
    //

    llama_perf_context_data perf_get_data() const;
    void perf_reset();

    llama_context_buffer_bytes buffer_bytes() const;
    int32_t memory_rows(llama_context_memory_row * out, int32_t n_max) const; // Continuum, llama-context-api.cpp
    // Continuum: her routing as lived (llama-lived-routing.h, .cpp)
    llama_routing_capture set_routing_capture(bool on);
    bool set_pinned_experts(llama_seq_id seq, int32_t n_layer, int32_t n_used, llama_pos pos0, int32_t n_pos, const int32_t * ids);
    bool pin_lived(llama_seq_id seq, llama_pos pos0, int32_t n_pos);
    void clear_pin();
    bool routing_capture_alloc(int64_t rows);  // the capture buffer for `rows` tokens a graph
    void routing_capture_fit(uint32_t n_tokens); // grown before a larger graph is built
    void routing_queue(const llm_graph_result * res, const llama_ubatch & ubatch); // after a serving ubatch computes
    void routing_settle();                                                         // at synchronize
    void drop_reusable_graphs(); // no cached graph is reused across a change it cannot see
    void set_graph_slots(size_t n);    // each mind's decode graph kept across a switch (llama-graph-slots.cpp)
    size_t graph_slots_bytes() const;
    void set_graph_slot_key(llama_seq_id seq, uint64_t key);
    // Continuum: each sequence's own adapter set (llama-adapter-seq.cpp)
    int32_t set_seq_adapters_lora(llama_seq_id seq, llama_adapter_lora ** adapters, size_t n_adapters, const float * scales);
    void clear_seq_adapters_lora(llama_seq_id seq);
    llama_adapter_set seq_adapters_context_set() const;
    bool seq_adapters_refuse(const llama_batch_ext & batch) const;
    void seq_adapters_graph_params(llm_graph_params & params, const llama_ubatch & ubatch) const;
    uint32_t seq_adapters_max_nodes() const;
    llama_adapter_seq_sets seq_adapters;
    bool set_output_ring(bool on);       // Continuum: each decode's outputs readable by ticket (llama-output-ring.cpp)
    const llama_device_fences & device_fences() const { return fences; } // Continuum: its receipts (waits, skips)
    int64_t output_ticket() const;
    float * ticket_logits(int64_t ticket, int32_t j);
    llama_lived_routing lived_routing;
    struct routing_pending {
        std::vector<std::vector<llama_seq_id>> seqs; // per ubatch row
        std::vector<llama_pos> pos;
        std::vector<uint8_t>   out;   // per ubatch row: an output row
        std::vector<uint8_t>   pinned;
        uint32_t n_tokens = 0;
        std::vector<std::pair<int32_t, int64_t>> layers; // il, rows it holds at rows [il * n_tokens, ...)
        std::vector<int32_t> ids;                        // the buffer's first n_layer * n_tokens rows
    };
    std::vector<routing_pending> routing_queued; // reused: [0, routing_used) wait for synchronize
    size_t routing_used = 0;
    llama_memory_breakdown memory_breakdown() const;

    //
    // training
    //

    bool opt_init(struct llama_model * model, struct llama_opt_params lopt_params);
    // why `adapter` cannot train on this context, or nullptr; checked before anything is changed
    const char * opt_untrainable(const llama_adapter_lora * adapter, const struct llama_opt_params & lopt_params) const;
    // make `adapter` the trained shadow, creating its optimizer the first time it trains
    bool opt_select(const llama_adapter_lora * adapter, struct llama_opt_params lopt_params);
    // forget `adapter`'s optimizer (its moments go); false when it has none
    bool opt_release(const llama_adapter_lora * adapter);
    bool opt_release_workspace();

    // TODO: more flexible combinations of logical/physical batch size and context size
    // set by llama_opt_stop from any thread; opt_epoch returns at the next data item
    std::atomic<bool> opt_stop_requested{false};
    llama_opt_step_callback opt_step_callback = nullptr;
    void * opt_step_callback_data = nullptr;
    // set when an epoch's graph could not be allocated (llama_opt_failed); the epoch stops
    std::atomic<bool> opt_alloc_failed{false};
    // why it was refused, copied from ggml_opt_refusal when the epoch stops (llama_opt_failure);
    // empty for the memory gate
    std::string opt_failure;
    // what training may add per GPU device (llama_opt_set_memory_budget); 0 = no cap
    size_t opt_memory_budget = 0;
    // the exact walk's host memory per window (llama_opt_set_walk_host_budget); 0 = no cap
    size_t opt_walk_host_budget = 0;
    size_t opt_walk_host_bytes  = 0; // the largest window's, measured by its own arithmetic
    uint32_t opt_walk_horizon_used = 0; // the gradient horizon the last exact window trained at (0 = all)
    // the largest training graph the allocation preflight measured on a GPU device (bytes)
    size_t opt_graph_bytes() const;
    void opt_visit_memory(llama_opt_memory_callback callback, void * user_data) const;
    enum class opt_measure_phase { accumulation_and_commit, whole_reply_commit };
    bool opt_measure_memory(llama_opt_memory_callback callback, void * user_data, opt_measure_phase phase, ggml_backend_sched_t held = nullptr, uint32_t reply_rows = 0, uint32_t lesson_rows = 0);
    bool opt_measure_shadow(llama_opt_params params, llama_opt_memory_callback callback, void * user_data, opt_measure_phase phase, uint32_t reply_rows = 0, uint32_t lesson_rows = 0);
    ggml_opt_params opt_params_for(llama_opt_params params);
    int64_t opt_shadow_steps(const llama_adapter_lora * shadow) const;

    struct opt_tiles; // a live reply learning in tiles through the exact walk (llama-context-learn-tiles.cpp)
    struct opt_tiles_free { void operator()(opt_tiles * tiles) const; };
    struct opt_live_reply {
        llama_seq_id seq;
        llama_pos prefix;
        std::vector<llama_token> tokens, labels, restore_tokens;
        std::vector<uint8_t> snapshot;
        llama_memory_i * attention = nullptr;
        class llama_memory_recurrent * recurrent = nullptr;
        llama_batch batch{};
        ggml_opt_result_t result = nullptr;
        int32_t chunk_tokens = 0, cursor = 0, n_train = 0;
        int64_t n_labels = 0, labels_done = 0;
        // Zero keeps synchronous evaluation; positive values resume graph nodes.
        int graph_nodes = 0;
        ggml_context_ptr graph_meta;
        bool graph_preparing = false;
        llama_ubatch graph_ubatch{};
        llama_memory_context_ptr graph_memory;
        uint32_t recurrent_graph_head = 0, recurrent_graph_count = 0;
        std::vector<int32_t> graph_targets;
        std::vector<float> graph_weights;
        ggml_backend_sched_ptr serving_sched;
        std::array<llm_graph_result_ptr, 2> serving_graph; // both of the serving context's result slots
        llm_graph_result * graph_result = nullptr; // the result slot the retained learning graph was built in
        llm_graph_result_ptr serving_reserve;
        bool drain_graph = false;
        bool restoring = false;
        std::unique_ptr<opt_tiles, opt_tiles_free> tiles; // set: the reply learns in tiles, one per step
        std::string failure;
        ~opt_live_reply() { if (batch.token) { llama_batch_free_impl(batch); } }
    };
    std::unique_ptr<opt_live_reply> opt_reply;
    bool opt_serving_continuation = false;
    ggml_backend_sched_allocation_callback opt_workspace_admission = nullptr;
    void * opt_workspace_admission_data = nullptr;
    static bool opt_admit_serving_workspace(ggml_backend_buffer_type_t buft, size_t required, size_t held, void * data);
    int opt_decode_beside_graph(const llama_batch & batch);
    bool opt_learn_begin(llama_seq_id seq, llama_pos n_cached, const llama_token * tokens,
            const llama_token * labels, int32_t n, const llama_token * restore_tokens, int32_t n_restore, ggml_opt_result_t result);
    llama_opt_learn_status opt_learn_step();
    bool opt_lesson(int64_t n_labels); // Continuum (llama-context-lesson.cpp)
    bool opt_lesson_admits(int64_t n_labels) const;
    void opt_lesson_evaluated(int64_t n_labels);
    bool opt_learn_tile(uint32_t tile);
    bool opt_tiles_past_ubatch();
    bool opt_tiles_admit(const llama_token * labels, int32_t n);
    llama_opt_learn_status opt_tiles_step();
    bool opt_tiles_unit(opt_tiles & tiles);
    llama_opt_learn_unit opt_last_unit = {0, 0}; // the last tiled step's work (llama_opt_learn_last_unit)
    bool opt_learn_drain();
    bool opt_learn_needs_gradient() const;

    bool opt_learn(llama_seq_id seq, llama_pos n_cached, const llama_token * tokens, const llama_token * labels, int32_t n,
            ggml_opt_result_t result);

    void opt_epoch(
            ggml_opt_dataset_t      dataset,
            ggml_opt_result_t       result_train,
            ggml_opt_result_t       result_eval,
            int64_t                 idata_split,
            ggml_opt_epoch_callback callback_train,
            ggml_opt_epoch_callback callback_eval);

    void opt_epoch_iter(
            ggml_opt_dataset_t               dataset,
            ggml_opt_result_t                result,
            const std::vector<llama_token> & tokens,
            const std::vector<llama_token> & labels_sparse,
            llama_batch                    & batch,
            ggml_opt_epoch_callback          callback,
            bool                             train,
            int64_t                          idata_in_loop,
            int64_t                          ndata_in_loop,
            int64_t                          t_loop_start);

private:
    // one window's walk (llama-context-opt.cpp)
    struct opt_walk;

    // stops the epoch on a failure: llama_opt_failed, and llama_opt_failure reads `why` (empty
    // for the memory gate, which the exact walk answers by shrinking its horizon); `what` names
    // the step that failed, for the log
    void opt_fail(std::string why, const std::string & what = "");

    // THE EXTRAS A LABELLED UBATCH SWITCHES ON (llama-context-opt.cpp). process_ubatch runs a
    // ubatch whose rows carry labels through ggml_opt instead of graph_compute: the same graph,
    // plus the loss over the labelled rows, the backward and, at a period's end, the optimizer
    // step. A walk driving the decode adds its taps to that graph.
    bool opt_ubatch(llm_graph_result * res, ggml_cgraph * gf, const llama_ubatch & ubatch, bool prepare_restore = false);
    bool opt_fa_back_native() const;

    //
    // output
    //

    // Make sure enough space is available for outputs.
    // Returns max number of outputs for which space was reserved.
    uint32_t output_reserve(int32_t n_outputs);

    void output_reorder();

    // copy t_embd_span rows to embd_span, see llama_ubatch_get_spans()
    void output_embd_spans(const llama_ubatch & ubatch, ggml_tensor * t_embd_span);

    // map the output row index `i` to batch index
    int64_t output_resolve_row(int32_t i) const;

    // async-copy enabled layer-input tensors (per cparams.output_layer_inp)
    // from backend into host-side embd_layer_inp buffers
    bool extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens);

    // (re)allocate the device buffer for cparams.embeddings_layer_inp_dev
    void layer_inp_dev_alloc();

    // (re)allocate the device buffer for cparams.embeddings_nextn_dev, false if it does not fit
    bool h_nextn_dev_alloc();

    ggml_backend_t backend_from_dev(ggml_backend_dev_t dev) const;

    //
    // graph
    //

public:
    uint32_t graph_max_nodes() const;

    // can reuse the llm_graph_result instance of the context (for example to update a memory module)
    llm_graph_result * get_gf_res_reserve() const;

    // returns the result of ggml_backend_sched_graph_compute_async execution
    ggml_status graph_compute(ggml_cgraph * gf, bool batched);

    // reserve a graph with a dummy ubatch of the specified size
    ggml_cgraph * graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only = false, size_t * sizes = nullptr);

    bool set_sampler(llama_seq_id seq_id, llama_sampler * sampler);

private:
    llm_graph_result * get_gf_res_prev();

    llm_graph_params graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const;

    // the graph type this context's type builds (decoder, or the MTP head)
    llm_graph_type graph_type() const;

    llm_graph_cb graph_get_cb() const;

    // parameters defining the backend scheduler instance
    struct sched_params {
        size_t max_nodes  = 0;
        bool   parallel   = false;
        bool   op_offload = false;

        // a scheduler can serve any graph of up to max_nodes nodes
        bool can_reuse(const sched_params & other) const {
            return parallel   == other.parallel
                && op_offload == other.op_offload
                && max_nodes  <= other.max_nodes;
        }
    };

    // create a new backend scheduler with the given parameters, unless the current one can be reused
    void sched_new(const sched_params & params);

    // ggml_backend_sched copy callback, copies only the experts used by MUL_MAT_ID and updates the MoE cache
    static bool sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data);

    // ggml_backend_sched realloc callback, counts and traces the graph reallocations of this context
    static void sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data);

    // disable auto fused ops (Flash Attention, Gated Delta Net) whose op lands on a device
    // that differs from the layer it belongs to (usually due to missing backend support)
    void resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs);

    // TODO: read/write lora adapters and cvec
    size_t state_write_data(llama_io_write_i & io);
    size_t state_read_data (llama_io_read_i  & io);

    size_t state_seq_write_file(llama_io_write_i & io, llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count);
    size_t state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags);
    size_t state_seq_read_data (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags);

    //
    // members
    //

    const llama_model & model;

    llama_cparams cparams;

    llama_adapter_cvec_ptr  cvec;
    llama_adapter_loras_ptr loras;

    llama_cross cross; // TODO: tmp for handling cross-attention - need something better probably

    llama_memory_ptr memory;
    llama_moe_cache_ptr moe_cache;
    std::unique_ptr<llama_lm_head_coarse> lm_head_coarse; // the two-pass LM head's coarse copy, when cparams.n_lm_head_candidates > 0

    // decode output (2-dimensional array: [n_outputs][n_vocab])
    buffer_view<float> logits = {nullptr, 0};

    // embeddings output (2-dimensional array: [n_outputs][n_embd])
    // populated only when pooling_type == LLAMA_POOLING_TYPE_NONE
    buffer_view<float> embd = {nullptr, 0};

    // hidden state required by the nextn layers (2-dimensional array: [n_outputs][n_embd])
    // populated only when cparams.embeddings_nextn is enabled and the model graph
    // sets llm_graph_result::t_h_nextn
    buffer_view<float> embd_nextn = {nullptr, 0};

    // host buffers for output layer input embeddings, per layer
    // populated when cparams.output_layer_inp[il] is true
    std::vector<buffer_view<float>> embd_layer_inp;
    std::vector<int32_t> embd_batch_idxs; // extracted index -> original batch index

    struct sampling_info {
        // !samplers.empty() to check if any samplers are active
        std::map<llama_seq_id, llama_sampler *> samplers;

        buffer_view<float>       logits     = {nullptr, 0};
        buffer_view<llama_token> sampled    = {nullptr, 0};
        buffer_view<float>       probs      = {nullptr, 0};
        buffer_view<llama_token> candidates = {nullptr, 0};

        std::vector<uint32_t> logits_count;
        std::vector<uint32_t> probs_count;
        std::vector<uint32_t> candidates_count;

        // optimization
        std::vector<llama_token> token_ids_full_vocab;
    };

    sampling_info sampling;

    // sequence embeddings output (map of [n_embd] vectors)
    // populated only when pooling_type != LLAMA_POOLING_TYPE_NONE
    std::map<llama_seq_id, std::vector<float>> embd_seq;

    // span embeddings output, see llama_get_embeddings_pool_span()
    std::map<int32_t, std::vector<float>> embd_span;

    // reuse the batch_allocr to avoid unnecessary memory allocations
    std::unique_ptr<llama_batch_allocr> balloc;

    uint32_t n_input_tensors = 0; // number of tensors marked as input during the last graph reserve
    uint32_t n_outputs = 0; // number of actually-used outputs in the current ubatch or last logical batch

    std::vector<int32_t> output_ids; // map batch token positions to ids of the logits and embd buffers

    struct swap_info {
        uint32_t i0;
        uint32_t i1;
    };

    std::vector<swap_info> output_swaps;

    ggml_backend_sched_ptr sched;

    sched_params sched_params_cur;

    bool sched_need_reserve = true;
    size_t sched_max_nodes = 0; // Continuum: the node budget the scheduler was reserved for (set_adapters_lora)

    // Continuum: the minds' decode schedulers, swapped in for a step (llama-graph-slots.cpp)
    llama_graph_slots graph_slots;
    llama_output_ring output_ring; // Continuum (llama-output-ring.cpp)
    llama_device_fences fences { 8 }; // Continuum: the one owner of waiting on the device (llama-device-fences.cpp)
    llama_persona_copier persona_copier; // Continuum: how a mind's rows move on a device that cannot view host memory
    void output_ring_swap();
    void output_ring_record();
    void graph_slot_swap(llama_graph_slot & slot);
    void graph_slot_enter(const llama_ubatch & ubatch);
    void graph_slot_leave();
    void graph_slots_drop();
    void graph_slots_forget();
    void graph_slots_breakdown(std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> & ret, ggml_backend_t backend) const;
    struct graph_slot_scope { // slots serve decode() only, and never outlive it
        llama_context & ctx;
        explicit graph_slot_scope(llama_context & c) : ctx(c) { ctx.graph_slots.in_decode = true; }
        ~graph_slot_scope() { ctx.graph_slot_leave(); ctx.graph_slots.in_decode = false; }
    };

    // whether the reserve graph has a logits tensor, set in sched_reserve()
    // true until then, because the first output_reserve() runs before any graph is reserved
    bool graph_has_logits = true;

    // state of sched_copy_experts, reset before each graph compute
    struct copy_experts_info {
        const ggml_tensor *  ids = nullptr;
        std::vector<int32_t> ids_data;
        std::vector<bool>    used;

        void reset() {
            ids = nullptr;
            ids_data.clear();
            used.clear();
        }
    };

    copy_experts_info copy_experts;

    // graph reallocations during inference where the backend assignments did not change, split by whether the
    // graph size is the same as the previously scheduled one (unexpected) or different
    int32_t n_reallocs_same = 0;
    int32_t n_reallocs_diff = 0;

    ggml_backend_t backend_cpu = nullptr;
    std::vector<ggml_backend_ptr> backends;

    // training
    // the ACTIVE optimizer: the one adapter-or-base this context's next training step updates
    ggml_opt_context_t opt_ctx = nullptr;
    // one optimizer per shadow on a serving context (each mind's moments and accumulators, kept
    // across switches); opt_ctx points at the active one. Empty when the base itself trains.
    std::map<const llama_adapter_lora *, ggml_opt_context_t> opt_minds;
    // each shadow's storage for its optimizer state (llama_opt_block), kept for as long as its optimizer
    std::map<const llama_adapter_lora *, llama_opt_params> opt_storages;
    // the optimizer parameters every shadow's optimizer is created with (set by the first opt_init)
    ggml_opt_params opt_params_base{};
    // this context is configured for training (its scheduler and graph sized for it, and some
    // optimizer holds that scheduler), whether or not a step is active
    bool opt_configured() const { return opt_ctx != nullptr || !opt_minds.empty(); }

    // Continuum: the hooks upstream's llama-context.cpp calls, one line each (llama-context-opt.cpp, -api.cpp)
    void continuum_params(const llama_context_params & params);
    void opt_free_all();
    bool adapters_restore_uncertain(const char * who) const;
    bool opt_beside_graph() const;
    bool labels_refused(const char * who) const;
    bool opt_host_outputs() const;
    bool opt_retains_graph(llama_memory_context_ptr & mctx, const llm_graph_result * res);
    void opt_reset_graph_results(size_t max_nodes);
    bool opt_refuses_ubatch(const llama_ubatch & ubatch, ggml_status & ret);
    bool opt_mark_training(const llama_ubatch & ubatch);
    llm_graph_result * opt_train_ubatch(llm_graph_result * res, ggml_cgraph * gf, const llama_ubatch & ubatch, ggml_status & ret);
    bool opt_alloc_graph(llm_graph_result * res, ggml_cgraph * gf);
    void opt_graph_params(llm_graph_params & params, const llama_ubatch & ubatch) const;
    void opt_breakdown_serving(std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> & ret, ggml_backend_t backend) const;
    // the training window this context's opt loop runs at; kept HERE, never written into the
    // model's hparams, because several contexts share one model (a serving context and a
    // training context on the same resident weights)
    uint32_t opt_n_ctx_train = 0;
    bool     opt_walk_exact   = false; // llama_opt_params::walk_exact
    uint32_t opt_walk_horizon_req = 0; // llama_opt_params::walk_horizon, as requested
    uint32_t opt_walk_horizon = 0;     // this window's: starts at the request, shrinks to fit the device

    // the adapter being trained (llama_opt_params::adapter): applied to labelled rows only
    // (llm_graph_params::shadow); null when the base itself trains
    const llama_adapter_lora * opt_shadow = nullptr;

    // set by a walk for the decode it drives: whose taps join the graph, where the loss lands,
    // whether its labelled rows only fill the cache (the shadow on, no loss, no backward), and
    // that the logits rows are the loss's alone (no host copy)
    opt_walk *        opt_walk_active   = nullptr;
    ggml_opt_result_t opt_result_active = nullptr;
    bool              opt_forward_only  = false;
    // the batch's outputs feed only the in-graph loss (llama_opt_learn; a walk): no host logits are
    // reserved, copied or mapped for them (a 512-row chunk at a 248k vocabulary is 485 MiB of host RAM)
    bool              opt_outputs_internal = false;
    // llama_opt_learn's one step: its labelled rows in all, and those trained so far (the ubatch that
    // completes them takes the step, each weighted by its share)
    int64_t           opt_learn_labels      = 0;
    int64_t           opt_learn_labels_done = 0;
    // llama_opt_lesson: the labels above belong to a lesson riding ordinary decodes, closed by the ubatch that completes it
    bool              opt_lesson_open       = false;

    ggml_threadpool_t threadpool       = nullptr;
    ggml_threadpool_t threadpool_batch = nullptr;

    ggml_abort_callback abort_callback      = nullptr;
    void *              abort_callback_data = nullptr;

    std::vector<std::pair<ggml_backend_t, ggml_backend_set_n_threads_t>> set_n_threads_fns;

    // pointers and buffer types used for the compute buffer of each backend
    std::vector<ggml_backend_t>             backend_ptrs;
    std::vector<ggml_backend_buffer_type_t> backend_buft;
    std::vector<size_t>                     backend_buf_exp_size; // expected buffer sizes

    // Separate arenas give batches with and without outputs distinct CUDA graph cache keys.
    std::array<llm_graph_result_ptr, 2> gf_res_prev;
    llm_graph_result_ptr gf_res_reserve;

    llm_graph_result * gf_res_prev_active = nullptr;

    // host buffer for the model output (logits and embeddings)
    ggml_backend_buffer_ptr buf_output;

    // device buffer with enabled layer inputs, [n_layer_inp*n_embd, n_batch], row = batch index
    ggml_context_ptr        ctx_layer_inp_dev;
    ggml_backend_buffer_ptr buf_layer_inp_dev;
    ggml_tensor *           layer_inp_dev = nullptr;
    ggml_backend_dev_t      layer_inp_dev_dev = nullptr;
    ggml_backend_t          layer_inp_backend = nullptr;

    // ordering with the reader context (no host sync):
    //   written - recorded by this context after the batch, waited on by the reader
    //   read    - recorded by the reader after it consumed the rows, waited on by this context
    ggml_backend_event_ptr ev_layer_inp_written;
    ggml_backend_event_ptr ev_layer_inp_read;
    bool ev_layer_inp_read_recorded = false;

    // device buffer with the h_nextn rows, F32 [n_embd_out, n_batch + n_seq_max]:
    // row r < n_batch is the token at batch index r of the last decode, row n_batch + s is set by the host for seq s
    // ordered with the reader context like the layer input buffer
    ggml_context_ptr        ctx_h_nextn_dev;
    ggml_backend_buffer_ptr buf_h_nextn_dev;
    ggml_tensor *           h_nextn_dev = nullptr;
    ggml_backend_dev_t      h_nextn_dev_dev = nullptr;
    ggml_backend_t          h_nextn_backend = nullptr;
    ggml_backend_event_ptr  ev_h_nextn_written;
    ggml_backend_event_ptr  ev_h_nextn_read;
    bool ev_h_nextn_written_recorded = false;
    bool ev_h_nextn_read_recorded    = false;

    // keep copies of the per-sequence memory on the device
    std::map<llama_seq_id, llama_memory_buffers> mem_storage;

    bool has_evaluated_once = false;

    // env: LLAMA_GRAPH_REUSE_DISABLE
    bool graph_reuse_disable = false;

    // true after the prism.hadamard coverage check passes on a reserved graph
    bool hadamard_verified = false;

    // perf
    mutable int64_t t_start_us  = 0;
    mutable int64_t t_load_us   = 0;
    mutable int64_t t_p_eval_us = 0;
    mutable int64_t t_eval_us   = 0;

    mutable int64_t t_compute_start_us = 0;
    mutable int64_t n_queued_tokens    = 0;

    mutable int32_t n_p_eval = 0; // number of tokens in eval calls for the prompt (with batch size > 1)
    mutable int32_t n_eval   = 0; // number of eval calls

    mutable int32_t n_reused = 0; // number of times the previous graph was reused
};
