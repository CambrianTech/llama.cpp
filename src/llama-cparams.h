#pragma once

#include "llama.h"

#include <cstdint>
#include <vector>

#define LLAMA_MAX_SEQ 256

struct llama_cparams {
    uint32_t n_ctx;           // context size used during inference
    // set by llama_opt_init: the graph is built for a backward pass, so attention reads K/V
    // from this ubatch directly rather than through the KV cache (see build_attn)
    bool     training = false;

    // THE EXACT WALK (llama_context::opt_epoch_iter, walk_exact): a chunk's training graph in
    // the reverse pass. walk_grad_from: the first cached prefix position whose K/V carry a
    // gradient (positions [walk_grad_from, n_past) attend through a gradient tap; [0,
    // walk_grad_from) stay constants). walk_surrogate: later chunks accumulated a gradient on
    // this chunk's own K/V, so its graph adds the surrogate term that carries it in.
    // walk_acc_k / walk_acc_v: per layer, dL/d(cached K / V) of the run being trained, [n_embd_*_gqa,
    // the run's positions] F32 in host memory (null for a recurrent layer), row 0 at position
    // walk_acc_base; a chunk's backward adds its prefix's share into rows [walk_grad_from, n_past)
    // and its surrogate reads its own rows.
    // the attention backward is one op (ggml_flash_attn_back) on every device that would run it
    // (llama_context::opt_init probes them), else the composed tiles
    bool     fa_back_native = false;
    bool     walk_exact     = false;
    bool     walk_active    = false;
    uint32_t walk_grad_from = 0;
    bool     walk_surrogate = false;
    ggml_tensor * const * walk_acc_k = nullptr;
    ggml_tensor * const * walk_acc_v = nullptr;
    uint32_t walk_acc_base  = 0;
    // a later chunk's gradient sits on the recurrent state this chunk leaves
    bool     walk_state_surrogate = false;
    // her routing as lived: captured by serving graphs, replayed by the MoE graphs that train its rows; set while capture or a pin is on (llama-lived-routing.h)
    const struct llama_lived_routing * lived_routing = nullptr;
    uint32_t n_ctx_seq;       // context for a single sequence
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    uint32_t n_rs_seq;        // number of recurrent-state snapshots per seq for rollback
    bool     rs_replay;       // roll back by replaying kept tokens instead of keeping n_rs_seq snapshots
    uint32_t n_outputs_max;   // max outputs supported by the context
    uint32_t n_outputs_max_per_seq;
    int32_t  n_threads;       // number of threads to use for generation
    int32_t  n_threads_batch; // number of threads to use for batch processing

    int32_t  nextn_layer_offset = 0;

    float rope_freq_base;
    float rope_freq_scale;

    uint32_t n_ctx_orig_yarn;
    // These hyperparameters are not exposed in GGUF, because all
    // existing YaRN models use the same values for them.
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;

    bool embeddings;
    bool embeddings_only = false;
    bool embeddings_nextn;        // also extract the hidden state before the final output norm
    bool embeddings_nextn_masked; // extract for only rows where batch.logits != 0
    bool causal_attn;
    bool offload_kqv;
    bool flash_attn;
    bool auto_fa;
    bool fused_dsv4_hc_pre;
    bool fused_dsv4_hc_comb;
    bool fused_dsv4_hc_post;
    bool auto_fhc;
    bool fused_top_k_mask;   // use fused top-k sparse attention mask
    bool auto_ftkm;
    bool fused_kv_rows;      // unified cache: attend to the cells of each sequence only (ggml_flash_attn_ext_rows)
    bool auto_fkvr;
    bool no_perf;
    bool op_offload;
    bool kv_unified;
    bool kv_quantized;       // quantized K or V cache: the cache may rotate Q/K/V and the attention output
    bool pipeline_parallel;
    bool moe_random_routing; // benchmark only: random expert ids in the MoE GEMMs

    size_t moe_cache_size;
    float  moe_cache_cpu_share;

    uint32_t  n_lm_head_candidates; // two-pass LM head: candidates re-scored exactly per token, 0 = the exact head
    ggml_type lm_head_coarse_type;

    std::vector<bool> embeddings_layer_inp; // [n_layer()] extract input embeddings for layer
    bool embeddings_layer_inp_dev; // write enabled layer inputs to a device buffer instead of host
    bool embeddings_nextn_dev;     // write the unmasked h_nextn rows to a device buffer instead of host, see llama_set_embeddings_nextn_dev()

    enum llama_context_type ctx_type;
    enum llama_rope_scaling_type rope_scaling_type;
    enum llama_pooling_type pooling_type;

    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;

    llama_context * ctx_other;

    // context whose h_nextn device buffer holds the state rows of a batch, see llama_set_ctx_state_src()
    llama_context * ctx_state_src;
};
