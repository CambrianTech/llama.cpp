#ifndef LLAMA_H
#define LLAMA_H

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "ggml-opt.h"
#include "gguf.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdbool.h>

#ifdef LLAMA_SHARED
#    if defined(_WIN32) && !defined(__MINGW32__)
#        ifdef LLAMA_BUILD
#            define LLAMA_API __declspec(dllexport)
#        else
#            define LLAMA_API __declspec(dllimport)
#        endif
#    else
#        define LLAMA_API __attribute__ ((visibility ("default")))
#    endif
#else
#    define LLAMA_API
#endif

#ifdef __GNUC__
#    define DEPRECATED(func, hint) func __attribute__((deprecated(hint)))
#elif defined(_MSC_VER)
#    define DEPRECATED(func, hint) __declspec(deprecated(hint)) func
#else
#    define DEPRECATED(func, hint) func
#endif

#define LLAMA_DEFAULT_SEED 0xFFFFFFFF

#define LLAMA_TOKEN_NULL -1

#define LLAMA_FILE_MAGIC_GGLA 0x67676c61u // 'ggla'
#define LLAMA_FILE_MAGIC_GGSN 0x6767736eu // 'ggsn'
#define LLAMA_FILE_MAGIC_GGSQ 0x67677371u // 'ggsq'

#define LLAMA_SESSION_MAGIC   LLAMA_FILE_MAGIC_GGSN
// Continuum: the merged formats carry both our fields and upstream's, so neither older version
// is read as this one (ours were 10/3, upstream's 11/4).
#define LLAMA_SESSION_VERSION 12

#define LLAMA_STATE_SEQ_MAGIC   LLAMA_FILE_MAGIC_GGSQ
#define LLAMA_STATE_SEQ_VERSION 5

#ifdef __cplusplus
extern "C" {
#endif

    //
    // C interface
    //
    // TODO: show sample usage
    //

    struct llama_vocab;
    struct llama_model;
    struct llama_context;
    struct llama_sampler;

    typedef struct llama_memory_i * llama_memory_t;

    typedef int32_t llama_pos;
    typedef int32_t llama_token;
    typedef int32_t llama_seq_id;

    enum llama_vocab_type {
        LLAMA_VOCAB_TYPE_NONE   = 0, // For models without vocab
        LLAMA_VOCAB_TYPE_SPM    = 1, // LLaMA tokenizer based on byte-level BPE with byte fallback
        LLAMA_VOCAB_TYPE_BPE    = 2, // GPT-2 tokenizer based on byte-level BPE
        LLAMA_VOCAB_TYPE_WPM    = 3, // BERT tokenizer based on WordPiece
        LLAMA_VOCAB_TYPE_UGM    = 4, // T5 tokenizer based on Unigram
        LLAMA_VOCAB_TYPE_RWKV   = 5, // RWKV tokenizer based on greedy tokenization
        LLAMA_VOCAB_TYPE_PLAMO2 = 6, // PLaMo-2 tokenizer based on Aho-Corasick with dynamic programming
        LLAMA_VOCAB_TYPE_TEST   = 7, // Dummy tokenizer for testing: rolling hash of fixed-size chunks -> tokens, tokens -> hex
        LLAMA_VOCAB_TYPE_PLAMO3 = 8, // PLaMo-3 tokenizer with pre-segmentation and dynamic programming
    };

    enum llama_rope_type {
        LLAMA_ROPE_TYPE_NONE   = -1,
        LLAMA_ROPE_TYPE_NORM   = 0,
        LLAMA_ROPE_TYPE_NEOX   = GGML_ROPE_TYPE_NEOX,
        LLAMA_ROPE_TYPE_MROPE  = GGML_ROPE_TYPE_MROPE,
        LLAMA_ROPE_TYPE_IMROPE = GGML_ROPE_TYPE_IMROPE,
        LLAMA_ROPE_TYPE_VISION = GGML_ROPE_TYPE_VISION,
    };

    enum llama_token_type { //TODO: remove, required until per token attributes are available from GGUF file
        LLAMA_TOKEN_TYPE_UNDEFINED    = 0,
        LLAMA_TOKEN_TYPE_NORMAL       = 1,
        LLAMA_TOKEN_TYPE_UNKNOWN      = 2,
        LLAMA_TOKEN_TYPE_CONTROL      = 3,
        LLAMA_TOKEN_TYPE_USER_DEFINED = 4,
        LLAMA_TOKEN_TYPE_UNUSED       = 5,
        LLAMA_TOKEN_TYPE_BYTE         = 6,
    };

    enum llama_token_attr {
        LLAMA_TOKEN_ATTR_UNDEFINED    = 0,
        LLAMA_TOKEN_ATTR_UNKNOWN      = 1 << 0,
        LLAMA_TOKEN_ATTR_UNUSED       = 1 << 1,
        LLAMA_TOKEN_ATTR_NORMAL       = 1 << 2,
        LLAMA_TOKEN_ATTR_CONTROL      = 1 << 3,  // SPECIAL?
        LLAMA_TOKEN_ATTR_USER_DEFINED = 1 << 4,
        LLAMA_TOKEN_ATTR_BYTE         = 1 << 5,
        LLAMA_TOKEN_ATTR_NORMALIZED   = 1 << 6,
        LLAMA_TOKEN_ATTR_LSTRIP       = 1 << 7,
        LLAMA_TOKEN_ATTR_RSTRIP       = 1 << 8,
        LLAMA_TOKEN_ATTR_SINGLE_WORD  = 1 << 9,
    };

    // model file types
    enum llama_ftype {
        LLAMA_FTYPE_ALL_F32              = 0,
        LLAMA_FTYPE_MOSTLY_F16           = 1,  // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q4_0          = 2,  // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q4_1          = 3,  // except 1d tensors
        // LLAMA_FTYPE_MOSTLY_Q4_1_SOME_F16 = 4,  // tok_embeddings.weight and output.weight are F16
        // LLAMA_FTYPE_MOSTLY_Q4_2       = 5,  // support has been removed
        // LLAMA_FTYPE_MOSTLY_Q4_3       = 6,  // support has been removed
        LLAMA_FTYPE_MOSTLY_Q8_0          = 7,  // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q5_0          = 8,  // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q5_1          = 9,  // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q2_K          = 10, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q3_K_S        = 11, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q3_K_M        = 12, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q3_K_L        = 13, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q4_K_S        = 14, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q4_K_M        = 15, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q5_K_S        = 16, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q5_K_M        = 17, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q6_K          = 18, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ2_XXS       = 19, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ2_XS        = 20, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q2_K_S        = 21, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ3_XS        = 22, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ3_XXS       = 23, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ1_S         = 24, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ4_NL        = 25, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ3_S         = 26, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ3_M         = 27, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ2_S         = 28, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ2_M         = 29, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ4_XS        = 30, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ1_M         = 31, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_BF16          = 32, // except 1d tensors
        //LLAMA_FTYPE_MOSTLY_Q4_0_4_4      = 33, // removed from gguf files, use Q4_0 and runtime repack
        //LLAMA_FTYPE_MOSTLY_Q4_0_4_8      = 34, // removed from gguf files, use Q4_0 and runtime repack
        //LLAMA_FTYPE_MOSTLY_Q4_0_8_8      = 35, // removed from gguf files, use Q4_0 and runtime repack
        LLAMA_FTYPE_MOSTLY_TQ1_0         = 36, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_TQ2_0         = 37, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_MXFP4_MOE     = 38, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_NVFP4         = 39, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q1_0          = 40, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q2_0          = 41, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_F8_E4M3       = 42, // except 1d tensors

        LLAMA_FTYPE_GUESSED = 1024, // not specified in the model file
    };

    // Get the model file type (quantization) as a string, e.g. "Q8_0" or "Q4_K - Medium"
    LLAMA_API const char * llama_ftype_name(enum llama_ftype ftype);

    enum llama_rope_scaling_type {
        LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED = -1,
        LLAMA_ROPE_SCALING_TYPE_NONE        = 0,
        LLAMA_ROPE_SCALING_TYPE_LINEAR      = 1,
        LLAMA_ROPE_SCALING_TYPE_YARN        = 2,
        LLAMA_ROPE_SCALING_TYPE_LONGROPE    = 3,
        LLAMA_ROPE_SCALING_TYPE_MAX_VALUE   = LLAMA_ROPE_SCALING_TYPE_LONGROPE,
    };

    enum llama_pooling_type {
        LLAMA_POOLING_TYPE_UNSPECIFIED = -1,
        LLAMA_POOLING_TYPE_NONE = 0,
        LLAMA_POOLING_TYPE_MEAN = 1,
        LLAMA_POOLING_TYPE_CLS  = 2,
        LLAMA_POOLING_TYPE_LAST = 3,
        LLAMA_POOLING_TYPE_RANK = 4, // used by reranking models to attach the classification head to the graph
    };

    enum llama_attention_type {
        LLAMA_ATTENTION_TYPE_UNSPECIFIED = -1,
        LLAMA_ATTENTION_TYPE_CAUSAL      = 0,
        LLAMA_ATTENTION_TYPE_NON_CAUSAL  = 1,
    };

    enum llama_flash_attn_type {
        LLAMA_FLASH_ATTN_TYPE_AUTO     = -1,
        LLAMA_FLASH_ATTN_TYPE_DISABLED = 0,
        LLAMA_FLASH_ATTN_TYPE_ENABLED  = 1,
    };

    LLAMA_API const char * llama_flash_attn_type_name(enum llama_flash_attn_type flash_attn_type);

    enum llama_split_mode {
        LLAMA_SPLIT_MODE_NONE   = 0, // single GPU
        LLAMA_SPLIT_MODE_LAYER  = 1, // split layers and KV across GPUs
        LLAMA_SPLIT_MODE_ROW    = 2, // split layers and KV across GPUs, use tensor parallelism if supported
        LLAMA_SPLIT_MODE_TENSOR = 3,
    };

    enum llama_load_mode {
        LLAMA_LOAD_MODE_AUTO       = -1, // auto-detect based on device capabilities
        LLAMA_LOAD_MODE_NONE       =  0, // no special loading mode
        LLAMA_LOAD_MODE_MMAP       =  1, // memory map the model
        LLAMA_LOAD_MODE_MLOCK      =  2, // force system to keep model in RAM rather than swapping or compressing
        LLAMA_LOAD_MODE_MMAP_MLOCK =  3, // mmap + force system to keep model in RAM rather than swapping or compressing
        LLAMA_LOAD_MODE_DIRECT_IO  =  4, // use direct I/O if available
    };

    LLAMA_API const char * llama_load_mode_name(enum llama_load_mode load_mode);
    LLAMA_API enum llama_load_mode llama_load_mode_from_str(const char * str);

    enum llama_lazy_mode {
        LLAMA_LAZY_MODE_OFF  = 0, // always read the whole tensor up front
        LLAMA_LAZY_MODE_AUTO = 1, // lazy only for marked tensors larger than 4 GiB (requires mmap)
        LLAMA_LAZY_MODE_ON   = 2, // read the rows of tensors marked by the arch on demand (requires mmap)
    };

    enum llama_context_type {
        LLAMA_CONTEXT_TYPE_DEFAULT = 0,
        LLAMA_CONTEXT_TYPE_MTP     = 1,
    };

    // the head on the block of a DFlash draft model
    enum llama_dflash_variant {
        LLAMA_DFLASH_VARIANT_NONE     = -1, // not a DFlash draft model
        LLAMA_DFLASH_VARIANT_DFLASH   = 0,
        LLAMA_DFLASH_VARIANT_DFLASH2  = 1,
        LLAMA_DFLASH_VARIANT_DSPARK   = 2,
        LLAMA_DFLASH_VARIANT_LILICORR = 3,
    };

    // TODO: simplify (https://github.com/ggml-org/llama.cpp/pull/9294#pullrequestreview-2286561979)
    typedef struct llama_token_data {
        llama_token id; // token id
        float logit;    // log-odds of the token
        float p;        // probability of the token
    } llama_token_data;

    typedef struct llama_token_data_array {
        // TODO: consider SoA
        // NOTE: this pointer can be modified by the samplers
        llama_token_data * data;
        size_t size;
        int64_t selected; // this is the index in the data array (i.e. not the token id)
        bool sorted;      // note: do not assume the data is sorted - always check this flag
    } llama_token_data_array;

    typedef bool (*llama_progress_callback)(float progress, void * user_data);

    // Input data for llama_encode/llama_decode
    // A llama_batch object can contain input about one or many sequences
    // The provided arrays (i.e. token, embd, pos, etc.) must have size of n_tokens
    //
    // - token  : the token ids of the input (used when embd is NULL)
    // - embd   : token embeddings (i.e. float vector of size n_embd) (used when token is NULL)
    // - pos    : the positions of the respective token in the sequence
    //            (if set to NULL, the token position will be tracked automatically by llama_encode/llama_decode)
    // - seq_id : the sequence to which the respective token belongs
    //            (if set to NULL, the sequence ID will be assumed to be 0)
    // - logits : if zero, the logits (and/or the embeddings) for the respective token will not be output
    //            (if set to NULL:
    //               - if embeddings: all tokens are output
    //               - if not:        only the last token is output
    //            )
    // - label  : the token the model should have predicted at this position, which makes the
    //            position a training row: llama_decode then also runs the loss, the backward and
    //            the optimizer write of the context's trainable adapter (llama_opt_init), in the
    //            same graph as the batch's other rows. -1 marks a position with no label.
    //            (if set to NULL, the batch is inference only, unchanged)
    // - label_weight : how much a labelled position counts in the loss (>= 0, finite; 0 counts
    //            nothing): a mind's relevance on what it perceived, not only whether. Read for
    //            labelled positions only. (if set to NULL, every labelled position counts 1)
    //
    // [DEPRECATED] use llama_batch_ext instead
    typedef struct llama_batch {
        int32_t n_tokens;

        llama_token  *  token;
        float        *  embd;
        llama_pos    *  pos;
        int32_t      *  n_seq_id;
        llama_seq_id ** seq_id;
        int8_t       *  logits;
        llama_token  *  label;
        float        *  label_weight;
    } llama_batch;

    enum llama_model_kv_override_type {
        LLAMA_KV_OVERRIDE_TYPE_INT,
        LLAMA_KV_OVERRIDE_TYPE_FLOAT,
        LLAMA_KV_OVERRIDE_TYPE_BOOL,
        LLAMA_KV_OVERRIDE_TYPE_STR,
    };

    enum llama_model_meta_key {
        LLAMA_MODEL_META_KEY_SAMPLING_SEQUENCE,
        LLAMA_MODEL_META_KEY_SAMPLING_TOP_K,
        LLAMA_MODEL_META_KEY_SAMPLING_TOP_P,
        LLAMA_MODEL_META_KEY_SAMPLING_MIN_P,
        LLAMA_MODEL_META_KEY_SAMPLING_XTC_PROBABILITY,
        LLAMA_MODEL_META_KEY_SAMPLING_XTC_THRESHOLD,
        LLAMA_MODEL_META_KEY_SAMPLING_TEMP,
        LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_LAST_N,
        LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_REPEAT,
        LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT,
        LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_TAU,
        LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_ETA,
    };

    enum llama_process_type {
        LLAMA_PROCESS_TYPE_ENCODE,
        LLAMA_PROCESS_TYPE_DECODE,
    };

    struct llama_model_kv_override {
        enum llama_model_kv_override_type tag;

        char key[128];

        union {
            int64_t val_i64;
            double  val_f64;
            bool    val_bool;
            char    val_str[128];
        };
    };

    struct llama_model_tensor_buft_override {
        const char * pattern;
        ggml_backend_buffer_type_t buft;
    };

    struct llama_model_params {
        // NULL-terminated list of devices to use for offloading (if NULL, all available devices are used)
        ggml_backend_dev_t * devices;

        // NULL-terminated list of buffer types to use for tensors that match a pattern
        const struct llama_model_tensor_buft_override * tensor_buft_overrides;

        int32_t n_gpu_layers; // number of layers to store in VRAM, a negative value means all layers
        enum llama_split_mode split_mode; // how to split the model across multiple GPUs
        enum llama_load_mode  load_mode;  // how to load the model

        enum llama_lazy_mode lazy_mode; // on-demand reading of tensors marked by the arch

        // the GPU that is used for the entire model when split_mode is LLAMA_SPLIT_MODE_NONE
        int32_t main_gpu;

        // proportion of the model (layers or rows) to offload to each GPU, size: llama_max_devices()
        const float * tensor_split;

        // Called with a progress value between 0.0 and 1.0. Pass NULL to disable.
        // If the provided progress_callback returns true, model loading continues.
        // If it returns false, model loading is immediately aborted.
        llama_progress_callback progress_callback;

        // context pointer passed to the progress callback
        void * progress_callback_user_data;

        // override key-value pairs of the model meta data
        const struct llama_model_kv_override * kv_overrides;

        // Keep the booleans together to avoid misalignment during copy-by-value.
        bool vocab_only;      // only load the vocabulary, no weights
        bool check_tensors;   // validate model tensor data
        bool use_extra_bufts; // use extra buffer types (used for weight repacking)
        bool no_host;         // bypass host buffer allowing extra buffers to be used
        bool no_alloc;        // only load metadata and simulate memory allocations
        bool load_mtp;        // whether to load MTP layers
    };

    struct llama_sampler_seq_config {
        llama_seq_id           seq_id;
        struct llama_sampler * sampler;
    };

    // NOTE: changing the default values of parameters marked as [EXPERIMENTAL] may cause crashes or incorrect results in certain configurations
    //       https://github.com/ggml-org/llama.cpp/pull/7544
    struct llama_context_params {
        uint32_t n_ctx;                 // text context, 0 = from model
        uint32_t n_batch;               // logical maximum batch size that can be submitted to llama_decode
        uint32_t n_ubatch;              // physical maximum batch size
        uint32_t n_seq_max;             // max number of sequences (i.e. distinct states for recurrent models)
        uint32_t n_rs_seq;              // number of recurrent-state snapshots per seq for rollback (0 = no rollback) [EXPERIMENTAL]
        uint32_t n_outputs_max;         // max outputs in a ubatch (0 = n_batch)
        uint32_t n_outputs_max_per_seq; // max outputs per sequence (0 = n_outputs_max)
        int32_t  n_threads;             // number of threads to use for generation
        int32_t  n_threads_batch;       // number of threads to use for batch processing

        enum llama_context_type      ctx_type;          // set the context type (e.g. MTP)
        enum llama_rope_scaling_type rope_scaling_type; // RoPE scaling type, from `enum llama_rope_scaling_type`
        enum llama_pooling_type      pooling_type;      // whether to pool (sum) embedding results by sequence id
        enum llama_attention_type    attention_type;    // attention type to use for embeddings
        enum llama_flash_attn_type   flash_attn_type;   // when to enable Flash Attention

        // ref: https://github.com/ggml-org/llama.cpp/pull/2054
        float    rope_freq_base;   // RoPE base frequency, 0 = from model
        float    rope_freq_scale;  // RoPE frequency scaling factor, 0 = from model
        float    yarn_ext_factor;  // YaRN extrapolation mix factor, negative = from model
        float    yarn_attn_factor; // YaRN magnitude scaling factor
        float    yarn_beta_fast;   // YaRN low correction dim
        float    yarn_beta_slow;   // YaRN high correction dim
        uint32_t yarn_orig_ctx;    // YaRN original context size

        ggml_backend_sched_eval_callback cb_eval;
        void * cb_eval_user_data;

        enum ggml_type type_k; // data type for K cache [EXPERIMENTAL]
        enum ggml_type type_v; // data type for V cache [EXPERIMENTAL]

        size_t moe_cache_size;      // device cache in bytes for the experts kept in host memory, split among the devices like the layers, 0 = disabled [EXPERIMENTAL]
        float  moe_cache_cpu_share; // share of the MoE cache misses computed on the CPU instead of uploaded, 0 = all uploaded [EXPERIMENTAL]

        // the two-pass LM head: a coarse copy of the output head ranks the whole vocabulary and the exact head
        // re-scores this many candidates per token; 0 = the exact head. The coarse copy is quantized at context
        // creation to lm_head_coarse_type (a type that quantizes without an imatrix). A LoRA on the output head is
        // refused while this is set: the coarse copy carries no delta.
        uint32_t       n_lm_head_candidates;
        enum ggml_type lm_head_coarse_type;

        // Abort callback
        // if it returns true, execution of llama_decode() will be aborted
        // currently works only with CPU execution
        ggml_abort_callback abort_callback;
        void *              abort_callback_data;

        // Keep the booleans together and at the end of the struct to avoid misalignment during copy-by-value.
        bool embeddings;  // if true, extract embeddings (together with logits, except for a pooling type other than NONE)
        bool embeddings_only; // pooled embeddings without vocabulary logits or sampling
        bool offload_kqv; // offload the KQV ops (including the KV cache) to GPU
        bool no_perf;     // measure performance timings
        bool op_offload;  // offload host tensor operations to device
        bool swa_full;    // use full-size SWA cache (https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055)
                          // NOTE: setting to false when n_seq_max > 1 can cause bad performance in some cases
                          //       ref: https://github.com/ggml-org/llama.cpp/pull/13845#issuecomment-2924800573
        bool kv_unified;  // use a unified buffer across the input sequences when computing the attention
                          // try to disable when n_seq_max > 1 for improved performance when the sequences do not share a large prefix
                          // ref: https://github.com/ggml-org/llama.cpp/pull/14363

        // [EXPERIMENTAL]
        // backend sampler chain configuration (make sure the caller keeps the sampler chains alive)
        // note: the samplers must be sampler chains (i.e. use llama_sampler_chain_init)
        struct llama_sampler_seq_config * samplers;
        size_t                            n_samplers;

        // a source/target/parent context
        // can be utilized in various ways, for example by sharing results or llama_memory between 2 contexts
        struct llama_context * ctx_other;
    };

    struct llama_model_tensor_override {
        const char * pattern;
        enum ggml_type type;
    };

    struct llama_model_imatrix_data {
        const char * name;
        const float * data;
        size_t size;
    };

    // model quantization parameters
    typedef struct llama_model_quantize_params {
        int32_t nthread;                                            // number of threads to use for quantizing, if <=0 will use std::thread::hardware_concurrency()
        enum llama_ftype ftype;                                     // quantize to this llama_ftype
        enum ggml_type output_tensor_type;                          // output tensor type
        enum ggml_type token_embedding_type;                        // token embeddings tensor type
        bool allow_requantize;                                      // allow quantizing non-f32/f16 tensors
        bool quantize_output_tensor;                                // quantize output.weight
        bool only_copy;                                             // only copy tensors - ftype, allow_requantize and quantize_output_tensor are ignored
        bool pure;                                                  // quantize all tensors to the default type
        bool keep_split;                                            // quantize to the same number of shards
        bool dry_run;                                               // calculate and show the final quantization size without performing quantization
        bool resident_only;                                         // emit ONLY non-expert (resident) tensors; skip *_exps.* (device-fit override, #40)
        const struct llama_model_imatrix_data * imatrix;            // pointer to importance matrix data
        const struct llama_model_kv_override * kv_overrides;        // pointer to kv overrides
        const struct llama_model_tensor_override * tt_overrides;    // pointer to tensor overrides
        const int32_t * prune_layers;                               // pointer to layer indices to prune
        size_t max_buf_size;                                        // max bytes of tensor rows kept in memory at once, 0 = default (8 GiB)
        const struct llama_model_imatrix_data * activations;        // pointer to activations data
        const struct llama_model_imatrix_data * statistics;         // pointer to statistics data
        const char * const * stats_schema;                          // pointer to statistics schema names
        float target_bpw;                                           // target bits per weight (bpw)
        int64_t target_size;                                        // target file size in bytes
        const char * state_file;                                    // pointer to bpw state file
        const enum ggml_type * target_exclude;                      // pointer to excluded GGML_TYPEs
        ggml_abort_callback abort_callback;                         // callback to abort quantization
        void * abort_callback_data;                                 // pointer to user data for abort_callback
    } llama_model_quantize_params;

    typedef struct llama_logit_bias {
        llama_token token;
        float bias;
    } llama_logit_bias;

    typedef struct llama_sampler_chain_params {
        bool no_perf; // whether to measure performance timings
    } llama_sampler_chain_params;

    // used in chat template
    typedef struct llama_chat_message {
        const char * role;
        const char * content;
    } llama_chat_message;

    // lora adapter
    struct llama_adapter_lora;

    LLAMA_API const char * llama_version(void);

    // Helpers for getting default parameters
    // TODO: update API to start accepting pointers to params structs (https://github.com/ggml-org/llama.cpp/discussions/9172)
    LLAMA_API struct llama_model_params          llama_model_default_params(void);
    LLAMA_API struct llama_context_params        llama_context_default_params(void);
    LLAMA_API struct llama_sampler_chain_params  llama_sampler_chain_default_params(void);
    LLAMA_API struct llama_model_quantize_params llama_model_quantize_default_params(void);

    // Initialize the llama + ggml backend
    // Call once at the start of the program
    LLAMA_API void llama_backend_init(void);

    // Call once at the end of the program - currently only used for MPI
    LLAMA_API void llama_backend_free(void);

    // Optional: enable numa optimizations
    // TODO: deprecate and make part of llama_backend_init()
    LLAMA_API void llama_numa_init(enum ggml_numa_strategy numa);

    // Optional: an auto threadpool gets created in ggml if not passed explicitly
    LLAMA_API void llama_attach_threadpool(
            struct llama_context * ctx,
               ggml_threadpool_t   threadpool,
               ggml_threadpool_t   threadpool_batch);

    LLAMA_API void llama_detach_threadpool(struct llama_context * ctx);

    typedef void (*llama_model_set_tensor_data_t)(struct ggml_tensor * tensor, void * userdata);

    // Create a new model from GGUF metadata as well as a function to set the tensor data
    //   - tensors are created as GGML_TYPE_F32 by default,
    //     override by adding a tensor with the same name but a different name to the context
    LLAMA_API struct llama_model * llama_model_init_from_user(
                    struct gguf_context * metadata,
          llama_model_set_tensor_data_t   set_tensor_data,    // function to initialize tensor data with
                                   void * set_tensor_data_ud, // userdata for function
              struct llama_model_params   params);

    // Load a model from a file
    // If the file is split into multiple parts, the file name must follow this pattern: <name>-%05d-of-%05d.gguf
    // If the split file name does not follow this pattern, use llama_model_load_from_splits
    LLAMA_API struct llama_model * llama_model_load_from_file(
                             const char * path_model,
              struct llama_model_params   params);

    // Load a model from an open FILE pointer
    // The GGUF is read from the current position, so it can be embedded in a larger file
    // mmap needs the GGUF data section at a file offset to be aligned to the CPU tensor alignment (32 bytes)
    LLAMA_API struct llama_model * llama_model_load_from_file_ptr(
                                   FILE * file,
              struct llama_model_params   params);

    // Load a model from multiple splits (support custom naming scheme)
    // The paths must be in the correct order
    LLAMA_API struct llama_model * llama_model_load_from_splits(
                             const char ** paths,
                                 size_t    n_paths,
              struct llama_model_params    params);

    LLAMA_API void llama_model_save_to_file(
            const struct llama_model * model,
                        const char * path_model);

    LLAMA_API void llama_model_free(struct llama_model * model);

    LLAMA_API struct llama_context * llama_init_from_model(
                     struct llama_model * model,
            struct llama_context_params   params);

    // Frees all allocated memory
    LLAMA_API void llama_free(struct llama_context * ctx);

    LLAMA_API int64_t llama_time_us(void);

    LLAMA_API size_t llama_max_devices(void);
    LLAMA_API size_t llama_max_parallel_sequences(void);
    LLAMA_API size_t llama_max_tensor_buft_overrides(void);

    LLAMA_API bool llama_supports_mmap       (void);
    LLAMA_API bool llama_supports_mlock      (void);
    LLAMA_API bool llama_supports_gpu_offload(void);
    LLAMA_API bool llama_supports_rpc        (void);

    // NOTE: After creating a llama_context, it is recommended to query the actual values using these functions
    //       In some cases the requested values via llama_context_params may differ from the actual values used by the context
    //       ref: https://github.com/ggml-org/llama.cpp/pull/17046#discussion_r2503085732
    // Native buffer footprint of this context, excluding shared model weights.
    // On a no_alloc model, compute and KV are the backend's planned sizes.
    // Includes the context's output buffer in the pool where it resides.
    struct llama_context_buffer_bytes {
        uint64_t host;
        uint64_t device;
    };
    LLAMA_API bool llama_context_get_buffer_bytes(
            const struct llama_context * ctx, struct llama_context_buffer_bytes * out);

    // Continuum (UNIFIED-PAGING.md, slice 3b): every byte this context holds, per allocator buffer type, by
    // what it is: the model's weights, the context's memory (KV, recurrent state, the expert cache), the
    // scheduler's compute workspace (serving's and a reply's), and the output buffer. The buffer type is the
    // identity (a handle, never its name), so a caller places each row on the memory it lives in.
    struct llama_context_memory_row {
        ggml_backend_buffer_type_t buffer_type;
        uint64_t model;
        uint64_t context;
        uint64_t compute;
        uint64_t output;
    };
    // Writes at most `n_max` rows to `out` and returns how many there are (more than `n_max`: call again
    // with room for all). -1 when the context could not account for its buffers.
    LLAMA_API int32_t llama_context_memory_rows(
            const struct llama_context * ctx, struct llama_context_memory_row * out, int32_t n_max);

    LLAMA_API uint32_t llama_n_ctx      (const struct llama_context * ctx);
    LLAMA_API uint32_t llama_n_ctx_seq  (const struct llama_context * ctx);
    LLAMA_API uint32_t llama_n_batch    (const struct llama_context * ctx);
    LLAMA_API uint32_t llama_n_ubatch   (const struct llama_context * ctx);
    LLAMA_API uint32_t llama_n_seq_max  (const struct llama_context * ctx);
    LLAMA_API uint32_t llama_n_rs_seq   (const struct llama_context * ctx);

    LLAMA_API const struct llama_model * llama_get_model   (const struct llama_context * ctx);
    LLAMA_API           llama_memory_t   llama_get_memory  (const struct llama_context * ctx);
    LLAMA_API  enum llama_pooling_type   llama_pooling_type(const struct llama_context * ctx); // TODO: rename to llama_get_pooling_type

    LLAMA_API const struct llama_vocab * llama_model_get_vocab(const struct llama_model * model);
    LLAMA_API enum llama_rope_type       llama_model_rope_type(const struct llama_model * model);

    LLAMA_API int32_t llama_model_n_ctx_train  (const struct llama_model * model);
    LLAMA_API int32_t llama_model_n_embd       (const struct llama_model * model);
    LLAMA_API int32_t llama_model_n_embd_inp   (const struct llama_model * model);
    LLAMA_API int32_t llama_model_n_embd_out   (const struct llama_model * model);
    LLAMA_API int32_t llama_model_n_layer      (const struct llama_model * model);
    LLAMA_API int32_t llama_model_n_layer_nextn(const struct llama_model * model);
    LLAMA_API int32_t llama_model_n_head       (const struct llama_model * model);
    LLAMA_API int32_t llama_model_n_head_kv    (const struct llama_model * model);
    // continuum (private fork): per-layer KV head count. 0 marks a recurrent
    // (SSM/KDA) layer that holds NO per-token KV cache; hybrid models
    // (kimi-linear, kimi-k3, jamba) vary this per layer, so sizing KV from the
    // scalar accessor above times n_layer overestimates their cache ~4-20x and
    // strangles the derived context window. Callers sum per-layer instead.
    LLAMA_API int32_t llama_model_n_head_kv_il (const struct llama_model * model, int32_t il);
    // continuum (private fork): per-layer K/V head widths (elements per head per
    // token). For MLA models these are the COMPRESSED cache widths (e.g. kimi-k3
    // stores kv_lora+rope = 576-wide K), which is why sizing from n_embd/n_head
    // misprices them. Together with n_head_kv_il these three give a caller the
    // exact per-layer KV cost: n_head_kv(il) * (k_width + v_width) * elem_bytes.
    LLAMA_API int32_t llama_model_n_embd_head_k_il(const struct llama_model * model, int32_t il);
    LLAMA_API int32_t llama_model_n_embd_head_v_il(const struct llama_model * model, int32_t il);
    LLAMA_API int32_t llama_model_n_swa        (const struct llama_model * model);

    // continuum (private fork; K3 slice-2 per-expert paging): fetch a named model weight
    // tensor for RUNTIME modification. Returns a MUTABLE ggml_tensor* so a caller can
    // ggml_backend_tensor_set a fresh expert's bytes into a sub-range of its buffer WITHOUT
    // reloading the model; NULL if no tensor has that name. Reuses tensors_by_name (the same
    // map llama_internal_get_tensor_map exposes). AI-assisted edit, human-designed.
    LLAMA_API struct ggml_tensor * llama_model_get_tensor(const struct llama_model * model, const char * name);

    // Get the model's RoPE frequency scaling factor
    LLAMA_API float llama_model_rope_freq_scale_train(const struct llama_model * model);

    // Returns the number of classifier outputs (only valid for classifier models)
    // Undefined behavior for non-classifier models
    LLAMA_API uint32_t llama_model_n_cls_out(const struct llama_model * model);

    // Returns label of classifier output by index (<n_cls_out). Returns nullptr if no label provided
    LLAMA_API const char * llama_model_cls_label(const struct llama_model * model, uint32_t i);

    LLAMA_API enum llama_vocab_type llama_vocab_type(const struct llama_vocab * vocab);

    LLAMA_API int32_t llama_vocab_n_tokens(const struct llama_vocab * vocab);

    // Functions to access the model's GGUF metadata scalar values
    // - The functions return the length of the string on success, or -1 on failure
    // - The output string is always null-terminated and cleared on failure
    // - When retrieving a string, an extra byte must be allocated to account for the null terminator
    // - GGUF array values are not supported by these functions

    // Get metadata value as a string by key name
    LLAMA_API int32_t llama_model_meta_val_str(const struct llama_model * model, const char * key, char * buf, size_t buf_size);

    // Get the number of metadata key/value pairs
    LLAMA_API int32_t llama_model_meta_count(const struct llama_model * model);

    // Get sampling metadata key name. Returns nullptr if the key is invalid
    LLAMA_API const char * llama_model_meta_key_str(enum llama_model_meta_key key);

    // Get metadata key name by index
    LLAMA_API int32_t llama_model_meta_key_by_index(const struct llama_model * model, int32_t i, char * buf, size_t buf_size);

    // Get metadata value as a string by index
    LLAMA_API int32_t llama_model_meta_val_str_by_index(const struct llama_model * model, int32_t i, char * buf, size_t buf_size);

    // GGUF metadata arrays of strings
    // currently, only these keys are support:
    // - tokenizer.tts_dicts
    // - tokenizer.tts_dict.*

    // Get the number of elements, or -1 if there is no such array
    LLAMA_API int32_t llama_model_meta_arr_n(const struct llama_model * model, const char * key);

    // Get element i, owned by the model; nullptr if not found
    LLAMA_API const char * llama_model_meta_arr_str(const struct llama_model * model, const char * key, int32_t i);

    // Get a string describing the model type
    LLAMA_API int32_t llama_model_desc(const struct llama_model * model, char * buf, size_t buf_size);

    // Get the model file type (quantization), e.g. LLAMA_FTYPE_MOSTLY_Q8_0
    LLAMA_API enum llama_ftype llama_model_ftype(const struct llama_model * model);

    // Returns the total size of all the tensors in the model in bytes
    LLAMA_API uint64_t llama_model_size(const struct llama_model * model);

    // Where the model's weights ACTUALLY LIVE, aggregated per backend, AS
    // ALLOCATED. A thin C view over `llama_model::memory_breakdown()`.
    //
    // Deliberately NOT `n_gpu_layers`, and not the "offloaded N/M layers to GPU"
    // log line: both report what was REQUESTED (the log line is
    // `min(n_gpu_layers, n_layer + 1)` — the ask, clamped), so an engine that
    // asked for the GPU and silently ran on the CPU reports numbers identical to
    // one that succeeded. A caller that must VERIFY placement — a scheduler
    // deciding whether a host really is a GPU host — needs the allocation.
    //
    // CLASSIFYING THE BACKEND NAME — read this before writing the predicate.
    //
    // "Accelerator-resident bytes" = the sum over backends whose name does NOT
    // start with "CPU". It MUST be a PREFIX test, never an exact match: there is
    // more than one CPU backend name and which ones appear depends on the host.
    // Measured across three tiers:
    //
    //   Windows + CUDA : "CPU_Mapped", "CUDA0"
    //   Intel + no GPU : "CPU_Mapped", "CPU_REPACK"   <- SIMD-repacked weights,
    //                                                    materialises only where
    //                                                    the CPU does the work,
    //                                                    so it is INVISIBLE on
    //                                                    any GPU host
    //
    // An exact match on "CPU_Mapped" — the obvious reading if you have only ever
    // seen a GPU host — classifies CPU_REPACK as an accelerator and makes a
    // CPU-only machine report GPU residency. That is the exact false claim this
    // field exists to prevent. (Found by an Intel Mac; neither GPU box could
    // produce the case.)
    //
    // Also note the inverse is NOT equivalent: a healthy fully-offloaded lane
    // still reports CPU bytes (mapped metadata). Test for ANY accelerator bytes,
    // never for NO host bytes.
    //
    // LIFETIME: the returned pointer outlives the call — but NOT because it is a
    // string literal. That is the obvious answer and it is FALSE for the GPU
    // backends. Verified in-tree, all tiers:
    //
    //   CPU    ggml-backend.cpp:3036          return "CPU_Mapped";       literal
    //   CUDA   ggml-cuda.cu:875               return ctx->name.c_str();  OWNED std::string
    //   Metal  ggml-metal.cpp:259,335,410     return ctx->name.c_str();  OWNED std::string
    //
    // Only the CPU backend returns a literal. On BOTH GPU tiers the name is a
    // std::string living in the buffer-type CONTEXT, and each context is built
    // once behind an `initialized` guard into a static table that is never freed
    // (CUDA: `ggml_backend_cuda_buffer_types[]`, guard at :948; Metal: static
    // `bufts`/`ctxs`, guards at :296 and :372). So the real guarantee is: THE
    // NAME IS OWNED BY THE BACKEND'S BUFFER-TYPE REGISTRY, WHICH IS
    // PROCESS-LIFETIME. It is not owned by the vector this accessor builds;
    // destroying that frees nothing the caller reads.
    //
    // Two consequences. The pointer is safe to hold — but it is NOT a
    // compile-time constant and must not be treated as one. And the guarantee
    // rests on backend registries never being torn down, a property of the
    // CALLEES that this signature cannot express; a backend that freed its buffer
    // types would break this silently and at a distance.
    //
    // Name returns NULL and bytes returns 0 when `i` is out of range.
    LLAMA_API size_t       llama_model_n_weight_backends   (const struct llama_model * model);
    LLAMA_API const char * llama_model_weight_backend_name (const struct llama_model * model, size_t i);
    LLAMA_API size_t       llama_model_weight_backend_bytes(const struct llama_model * model, size_t i);

    // Account for the allocator's actual memory pool, including pinned host buffers.
    struct llama_weight_allocation {
        size_t host;
        size_t device;
    };
    LLAMA_API struct llama_weight_allocation llama_model_weight_allocation(const struct llama_model * model);

    // Get the default chat template. Returns nullptr if not available
    // If name is NULL, returns the default chat template
    LLAMA_API const char * llama_model_chat_template(const struct llama_model * model, const char * name);

    // Returns the total number of parameters in the model
    LLAMA_API uint64_t llama_model_n_params(const struct llama_model * model);

    // Returns true if the model contains an encoder that requires llama_encode() call
    LLAMA_API bool llama_model_has_encoder(const struct llama_model * model);

    // Returns true if the model contains a decoder that requires llama_decode() call
    LLAMA_API bool llama_model_has_decoder(const struct llama_model * model);

    // For encoder-decoder models, this function returns id of the token that must be provided
    // to the decoder to start generating output sequence. For other models, it returns -1.
    LLAMA_API llama_token llama_model_decoder_start_token(const struct llama_model * model);

    // Returns true if the model is recurrent (like Mamba, RWKV, etc.)
    LLAMA_API bool llama_model_is_recurrent(const struct llama_model * model);

    // Returns true if the model is hybrid (like Jamba, Granite, etc.)
    LLAMA_API bool llama_model_is_hybrid(const struct llama_model * model);

    // Returns true if the model is diffusion-based (like LLaDA, Dream, etc.)
    LLAMA_API bool llama_model_is_diffusion(const struct llama_model * model);

    // Returns 0 on success
    LLAMA_API uint32_t llama_model_quantize(
            const char * fname_inp,
            const char * fname_out,
            const llama_model_quantize_params * params);

    //
    // NextN / speculative draft model queries
    //

    // the DFlash variant the model loader picked from the head of the draft
    LLAMA_API enum llama_dflash_variant llama_model_dflash_variant(const struct llama_model * model);

    // DFlash2 selector: number of candidate tokens the draft keeps per block position from its logits
    // (the packed lattice also holds the top_k x top_k pairwise transition scores); 0 if the model has no selector head
    LLAMA_API int32_t llama_model_dflash_selector_top_k(const struct llama_model * model);

    // returns pointer to the target-model layer indices
    LLAMA_API const int32_t * llama_model_target_layer_ids  (const struct llama_model * model);
    // returns the number of extracted layers from target model
    LLAMA_API uint32_t        llama_model_target_layer_ids_n(const struct llama_model * model);

    //
    // Adapters
    //

    // Load a LoRA adapter from file
    // The adapter is valid as long as the associated model is not freed
    LLAMA_API struct llama_adapter_lora * llama_adapter_lora_init(
            struct llama_model * model,
            const char * path_lora);

    // Load a LoRA adapter from an open FILE pointer, reading from its current position
    LLAMA_API struct llama_adapter_lora * llama_adapter_lora_init_from_file_ptr(
            struct llama_model * model,
            FILE * file);

    // Functions to access the adapter's GGUF metadata scalar values
    // - The functions return the length of the string on success, or -1 on failure
    // - The output string is always null-terminated and cleared on failure
    // - When retrieving a string, an extra byte must be allocated to account for the null terminator
    // - GGUF array values are not supported by these functions

    // Get metadata value as a string by key name
    LLAMA_API int32_t llama_adapter_meta_val_str(const struct llama_adapter_lora * adapter, const char * key, char * buf, size_t buf_size);

    // Get the number of metadata key/value pairs
    LLAMA_API int32_t llama_adapter_meta_count(const struct llama_adapter_lora * adapter);

    // Get metadata key name by index
    LLAMA_API int32_t llama_adapter_meta_key_by_index(const struct llama_adapter_lora * adapter, int32_t i, char * buf, size_t buf_size);

    // Get metadata value as a string by index
    LLAMA_API int32_t llama_adapter_meta_val_str_by_index(const struct llama_adapter_lora * adapter, int32_t i, char * buf, size_t buf_size);

    // Write the adapter's CURRENT A/B tensors (and its alpha and the model's architecture)
    // as a GGUF LoRA that llama_adapter_lora_init loads back: the output of LoRA-only
    // training (llama_opt_params.adapter). Returns 0 on success.
    LLAMA_API int32_t llama_adapter_lora_save(
            const struct llama_adapter_lora * adapter,
            const char * path_lora);

    // Manually free a LoRA adapter
    // NOTE: loaded adapters that are not manually freed will be freed when the associated model is deleted
    LLAMA_API void llama_adapter_lora_free(struct llama_adapter_lora * adapter);

    // Measure aligned residency through the loader's metadata/placement owner, without buffers.
    typedef void (*llama_adapter_memory_callback)(const char * device, const char * buffer_type,
                                                  size_t bytes, bool host, void * user_data);
    typedef bool (*llama_adapter_admission_callback)(const char * device, const char * buffer_type,
                                                     size_t bytes, bool host, void * user_data);
    LLAMA_API struct llama_adapter_lora * llama_adapter_lora_init_admitted(struct llama_model * model,
            const char * path, llama_adapter_admission_callback callback, void * user_data);
    LLAMA_API bool llama_adapter_lora_measure(struct llama_model * model, const char * path,
            llama_adapter_memory_callback callback, void * user_data);
    LLAMA_API bool llama_adapter_lora_measure_metadata(const struct llama_model * model,
            struct gguf_context * metadata, struct ggml_context * tensors,
            llama_adapter_memory_callback callback, void * user_data);
    LLAMA_API void llama_adapter_lora_visit_memory(const struct llama_adapter_lora * adapter,
            llama_adapter_memory_callback callback, void * user_data);

    // Get the invocation tokens if the current lora is an alora
    LLAMA_API uint64_t            llama_adapter_get_alora_n_invocation_tokens(const struct llama_adapter_lora * adapter);
    LLAMA_API const llama_token * llama_adapter_get_alora_invocation_tokens  (const struct llama_adapter_lora * adapter);

    // The following functions operate on a llama_context, hence the naming: llama_verb_...

    // Set LoRa adapters on the context. Will only modify if the adapters currently in context are different.
    LLAMA_API int32_t llama_set_adapters_lora(
            struct llama_context * ctx,
            struct llama_adapter_lora ** adapters,
            size_t n_adapters,
            float * scales);

    // Apply a loaded control vector to a llama_context, or if data is NULL, clear
    // the currently loaded vector.
    // n_embd should be the size of a single layer's control, and data should point
    // to an n_embd x n_layers buffer starting from layer 1.
    // il_start and il_end are the layer range the vector should apply to (both inclusive)
    // See llama_control_vector_load in common to load a control vector.
    LLAMA_API int32_t llama_set_adapter_cvec(
            struct llama_context * ctx,
                     const float * data,
                          size_t   len,
                         int32_t   n_embd,
                         int32_t   il_start,
                         int32_t   il_end);

    //
    // Memory
    //

    // Clear the memory contents
    // If data == true, the data buffers will also be cleared together with the metadata
    LLAMA_API void llama_memory_clear(
            llama_memory_t mem,
                      bool data);

    // Removes all tokens that belong to the specified sequence and have positions in [p0, p1)
    // Returns false if a partial sequence cannot be removed. Removing a whole sequence never fails
    // seq_id < 0 : match any sequence [TAG_LLAMA_SEQ_ID_NEG]
    // p0 < 0     : [0,  p1]
    // p1 < 0     : [p0, inf)
    LLAMA_API bool llama_memory_seq_rm(
            llama_memory_t mem,
              llama_seq_id seq_id,
                 llama_pos p0,
                 llama_pos p1);

    // Copy all tokens that belong to the specified sequence to another sequence
    // p0 < 0 : [0,  p1]
    // p1 < 0 : [p0, inf)
    LLAMA_API void llama_memory_seq_cp(
            llama_memory_t mem,
              llama_seq_id seq_id_src,
              llama_seq_id seq_id_dst,
                 llama_pos p0,
                 llama_pos p1);

    // Removes all tokens that do not belong to the specified sequence
    LLAMA_API void llama_memory_seq_keep(
            llama_memory_t mem,
              llama_seq_id seq_id);

    // Adds relative position "delta" to all tokens that belong to the specified sequence and have positions in [p0, p1)
    // p0 < 0 : [0,  p1]
    // p1 < 0 : [p0, inf)
    LLAMA_API void llama_memory_seq_add(
            llama_memory_t mem,
              llama_seq_id seq_id,
                 llama_pos p0,
                 llama_pos p1,
                 llama_pos delta);

    // Integer division of the positions by factor of `d > 1`
    // p0 < 0 : [0,  p1]
    // p1 < 0 : [p0, inf)
    LLAMA_API void llama_memory_seq_div(
            llama_memory_t mem,
              llama_seq_id seq_id,
                 llama_pos p0,
                 llama_pos p1,
                       int d);

    // Returns the smallest position present in the memory for the specified sequence
    // This is typically non-zero only for SWA caches
    // Note that all positions in the range [pos_min, pos_max] are guaranteed to be present in the memory
    // Return -1 if the sequence is empty
    LLAMA_API llama_pos llama_memory_seq_pos_min(
            llama_memory_t mem,
              llama_seq_id seq_id);

    // Returns the largest position present in the memory for the specified sequence
    // Note that all positions in the range [pos_min, pos_max] are guaranteed to be present in the memory
    // Return -1 if the sequence is empty
    LLAMA_API llama_pos llama_memory_seq_pos_max(
            llama_memory_t mem,
              llama_seq_id seq_id);

    // Check if the memory supports shifting
    LLAMA_API bool llama_memory_can_shift(llama_memory_t mem);

    // One cell holder's occupancy (Continuum fork): cells holding at least one sequence, of the cells
    // it has. A composite memory reports each holder it owns by name ("attn.base", "recr").
    struct llama_memory_cells_report {
        char     holder[32];
        uint32_t used;
        uint32_t size;
    };

    // Write up to n_max holders' occupancy into out and return how many holders the memory has (a
    // return above n_max means out was too small). Read it on the thread that decodes.
    LLAMA_API int32_t llama_memory_cell_usage(
            llama_memory_t mem,
            struct llama_memory_cells_report * out,
            int32_t n_max);

    // A persona's execution state as native blocks in host memory (Continuum fork, CONTINUUM-ENGINE 4.14). A switch
    // between personas is raw row copies and a swap of her cell records: nothing tokenized, serialized, walked or
    // recomputed. Her blocks stay tagged with the sequence they were saved from and load back under it, into any empty
    // stream; the memory must hold one stream per sequence (not unified) with V not transposed (flash attention on).
    struct llama_persona;

    // One persona: her blocks prepared for this context's memory and her token history, owned by persona_id at epoch
    // from the start (nothing is reserved or sized here; her history grows and shrinks with her). NULL when the memory
    // has no persona move.
    LLAMA_API struct llama_persona * llama_persona_init(struct llama_context * ctx, uint64_t persona_id, uint64_t epoch);
    LLAMA_API void llama_persona_free(struct llama_persona * persona);

    // Move sequence seq_id's state out of the memory into persona's blocks; her stream is left empty. Two-phase: a
    // refusal leaves both sides as they were. 0 when done, else a status for llama_persona_status_name.
    LLAMA_API int32_t llama_persona_save(struct llama_context * ctx, llama_seq_id seq_id, struct llama_persona * persona);

    // Bind persona's blocks into the empty stream as sequence seq_id (the sequence they were saved from). 0 when done.
    LLAMA_API int32_t llama_persona_load(struct llama_context * ctx, llama_seq_id seq_id, uint32_t stream, struct llama_persona * persona);

    // Bind her blocks as sequence seq_id into an empty stream the memory chooses: the caller never numbers streams.
    // no_empty_stream when none is empty; otherwise exactly llama_persona_load's checks and statuses.
    LLAMA_API int32_t llama_persona_bind(struct llama_context * ctx, llama_seq_id seq_id, struct llama_persona * persona);

    // Continuum fork (UNIFIED-PAGING.md, slice 2): her KV in storage the caller owns (a block of the block layer: her
    // mapped file), for life. storage_bytes is how much one mind's storage takes on this context (0: the memory has no
    // storage a stream can view). attach builds her storage over base..base+bytes, once, before her first bind; from
    // then on binding her points the stream at it and saving her points it away, and no byte is copied. The memory
    // must outlive her. unsupported where a KV device cannot wrap host memory; layout_mismatch when bytes is short.
    LLAMA_API size_t  llama_persona_storage_bytes(const struct llama_context * ctx);
    LLAMA_API int32_t llama_persona_storage_attach(struct llama_context * ctx, struct llama_persona * persona, void * base, size_t bytes);
    // Whether her storage can be caller memory (the KV device wraps host memory). Where it cannot, storage_reserve
    // gives her storage in the fork's own device memory (VRAM), hers for life and viewed the same way; out_of_memory
    // when it does not fit, and she moves by row copy until room is made.
    LLAMA_API bool    llama_persona_storage_viewable(const struct llama_context * ctx);
    LLAMA_API int32_t llama_persona_storage_reserve(struct llama_context * ctx, struct llama_persona * persona);

    // Continuum fork (CONTINUUM-ENGINE 4.16; UNIFIED-PAGING slice 2): her record on disk and back, so a restart demotes
    // her instead of dropping her. write_file writes what a completed save holds (file_mismatch when none) to `path`
    // through `<path>.tmp` and a rename, stamped with the stop's `generation`. Where her storage is attached (caller
    // memory: her mapped file) her attention rows are already there, so the record names the storage's bytes and holds
    // none of them; otherwise it holds her rows. read_file fills a persona made by llama_persona_init on a context of the
    // same memory layout, for the owner, epoch and generation her record names; a record whose rows are in storage
    // binds only to attached storage of exactly its bytes (attach her file first). A format-1 record (rows inside, no
    // generation) is read as one holding her rows: the migration of minds a format-1 stop preserved. file_mismatch and
    // io_error leave her as she was. Bind her afterwards as after a save.
    LLAMA_API int32_t llama_persona_write_file(const struct llama_persona * persona, const char * path, uint64_t generation);
    LLAMA_API int32_t llama_persona_read_file(struct llama_persona * persona, const char * path, uint64_t generation);

    LLAMA_API const char * llama_persona_status_name(int32_t status);

    // A checkpoint of a BOUND sequence at its current position, taken without moving her: her recurrent rows (every
    // snapshot group) are copied out, her attention KV stays where it is. A rewind writes the rows back and cuts what she
    // holds past the checkpoint's position, so the next decode continues from there. Both are two-phase: a refused
    // rewind leaves her exactly as she was; a refused take leaves no checkpoint (a later rewind refuses no_checkpoint).
    // A rewind never moves forward (checkpoint_ahead). The caller owns WHEN to take one (a stable prompt boundary).
    // A checkpoint is stamped with the persona and epoch it was taken for, and with the lineage of the cells it was
    // taken from, which travels with her between streams: a rewind for another owner is wrong_owner, and onto cells
    // that are not that lineage, or were cut at or below its position since (a slot reused by another mind, a restart,
    // an eviction), is checkpoint_stale. Her rows never reach anyone else's KV.
    // What her last save or load copied, counted as queued: attention bytes, recurrent bytes, the attention rows a
    // save did not copy because the stream still held them unchanged since she was loaded (0 for a pointer move), and
    // the device queues it waited on because her previous move's copies had not landed (0: they had, so the copies
    // cost the CPU nothing).
    struct llama_persona_traffic_receipt {
        uint64_t kv_bytes;
        uint64_t rs_bytes;
        uint64_t kept_rows;
        uint64_t waited;
        uint64_t move; // which of her moves (counted from 1): what a later device-time receipt names
    };
    LLAMA_API struct llama_persona_traffic_receipt llama_persona_last_move(const struct llama_persona * persona);
    // Why her last file write or read returned io_error: the step that failed and the OS's own error for it (errno, or
    // GetLastError for a Windows replace; 0 when the OS gave none, e.g. a read that met the end of a short file). Kept
    // until her next file write or read, which clears it. The caller holds the path.
    enum llama_persona_io_step {
        LLAMA_PERSONA_IO_NONE    = 0,
        LLAMA_PERSONA_IO_OPEN    = 1, // fopen of <path>.tmp (write) or <path> (read)
        LLAMA_PERSONA_IO_WRITE   = 2, // a short fwrite
        LLAMA_PERSONA_IO_FLUSH   = 3,
        LLAMA_PERSONA_IO_CLOSE   = 4,
        LLAMA_PERSONA_IO_REPLACE = 5, // <path>.tmp over <path> (rename, MoveFileEx)
        LLAMA_PERSONA_IO_READ    = 6, // a short fread
    };
    struct llama_persona_io_receipt {
        int32_t step; // llama_persona_io_step
        int32_t os_error;
    };
    LLAMA_API struct llama_persona_io_receipt llama_persona_last_io_failure(const struct llama_persona * persona);
    // Wait until her last move's queued copies have landed (nothing when they have, or when it queued none): the
    // completion a receipt's time is measured to, apart from the enqueue. Returns whether it had to wait.
    LLAMA_API bool llama_persona_settle(const struct llama_persona * persona);
    // Device time of her moves whose copies have landed, oldest first, read without waiting and removed (up to `cap`);
    // returns how many. Each names its move and direction; `device_us` is the longest of its backends' copy time
    // (backends overlap, so never a sum); `timed` is false where a backend queued her copies but cannot time them. A move
    // that queued no copy (by pointer, or synchronous copies, whose own wall time is their cost) has no receipt here.
    // A move still in flight is reported by a later call, or never if she is
    // freed first: the caller counts the moves it never heard about.
    struct llama_persona_move_time_receipt {
        uint64_t move;
        bool     out;
        uint64_t device_us;
        uint32_t legs;
        bool     timed;
    };
    LLAMA_API size_t llama_persona_take_move_times(const struct llama_persona * persona, struct llama_persona_move_time_receipt * out, size_t cap);

    struct llama_persona_checkpoint;
    LLAMA_API struct llama_persona_checkpoint * llama_persona_checkpoint_init(void);
    LLAMA_API void    llama_persona_checkpoint_free(struct llama_persona_checkpoint * checkpoint);
    LLAMA_API int32_t llama_persona_checkpoint_take(struct llama_context * ctx, llama_seq_id seq_id, uint64_t persona_id, uint64_t epoch, struct llama_persona_checkpoint * out);
    LLAMA_API int32_t llama_persona_checkpoint_rewind(struct llama_context * ctx, llama_seq_id seq_id, uint64_t persona_id, uint64_t epoch, const struct llama_persona_checkpoint * in);
    // The position a taken checkpoint holds through (-1 when none is taken), and the bytes its buffers hold allocated.
    LLAMA_API llama_pos llama_persona_checkpoint_pos(const struct llama_persona_checkpoint * checkpoint);
    LLAMA_API size_t    llama_persona_checkpoint_bytes(const struct llama_persona_checkpoint * checkpoint);
    // Her checkpoint across a restart, beside her record of the same stop's generation. A write takes only a checkpoint
    // still valid against the parked blocks it is written with (her owner, her cells' lineage, uncut at or below its
    // position since it was taken); a read fills `out` for blocks already read back from her record of that generation,
    // checked against them (owner, epoch, sequence, recurrent layout, every row length from their geometry, a position
    // they hold), and binds it to their restored cells, so it rewinds exactly as one taken before the stop. A refused
    // read leaves `out` holding nothing taken. 0 when done, else a status for llama_persona_status_name.
    LLAMA_API int32_t llama_persona_checkpoint_write_file(const struct llama_persona * persona, const struct llama_persona_checkpoint * checkpoint, const char * path, uint64_t generation);
    LLAMA_API int32_t llama_persona_checkpoint_read_file(struct llama_persona * persona, const char * path, uint64_t generation, struct llama_persona_checkpoint * out);

    // Her blocks move only under her owner (the persona and epoch she was made for): a completed save stamps them; a
    // load of blocks stamped by another persona or another epoch of her returns wrong_owner before anything is
    // written. llama_persona_owner reads the stamp (false before a completed save).
    LLAMA_API bool llama_persona_owner(const struct llama_persona * persona, uint64_t * persona_id, uint64_t * epoch);

    // Her token history, held in the persona beside her blocks (so it moves with them by reference, never copied):
    // one buffer of her token ids and one of her append receipts, grown by her owner. A request appends only its new ids, in
    // one validated transaction (see llama_persona_append). Owned once by her admitted owner; 0 when done.
    // Her history grows and shrinks with her, never inside an act: grow adds room for more_tokens ids and more_receipts
    // appends ahead of need; shrink gives back the room she does not hold as she cools. Neither drops anything she
    // holds; out_of_memory on allocation failure, with her history unchanged.
    LLAMA_API int32_t llama_persona_grow_tokens(struct llama_persona * persona, size_t more_tokens, size_t more_receipts);
    LLAMA_API int32_t llama_persona_shrink_tokens(struct llama_persona * persona);

    // What an append asserts about her history: her persona, her epoch, her request sequence (1, 2, 3, ...), the
    // frontier it expects her history to end at, and the request's own 128-bit identity.
    struct llama_persona_append_header {
        uint64_t persona;
        uint64_t epoch;
        uint64_t seq;
        uint64_t frontier;
        uint64_t request_hi;
        uint64_t request_lo;
    };

    struct llama_persona_append_receipt {
        int32_t  status; // llama_persona_append_status_name; 0 = appended, 1 = replayed (its original receipt)
        uint64_t seq;
        uint64_t from;   // where the delta starts in her history
        uint64_t to;     // her frontier after it
    };

    // Append `delta` (n ids, read in place; null only when n is 0) to her history after validating `header`. A retry
    // of a committed sequence returns its original receipt and writes nothing; nothing allocates.
    LLAMA_API struct llama_persona_append_receipt llama_persona_append(struct llama_persona * persona,
                                                                       const struct llama_persona_append_header * header,
                                                                       const llama_token * delta, size_t n);

    // Her history as held: the ids and their count (her frontier). Empty until her first append.
    LLAMA_API const llama_token * llama_persona_token_ids(const struct llama_persona * persona, uint64_t * n);

    LLAMA_API const char * llama_persona_append_status_name(int32_t status);

    //
    // State / sessions
    //

    // Returns the *actual* size in bytes of the state
    // (logits, embedding and memory)
    // Only use when saving the state, not when restoring it, otherwise the size may be too small.
    LLAMA_API size_t llama_state_get_size(struct llama_context * ctx);

    // Copies the state to the specified destination address.
    // Destination needs to have allocated enough memory.
    // Returns the number of bytes copied
    LLAMA_API size_t llama_state_get_data(
            struct llama_context * ctx,
                         uint8_t * dst,
                          size_t   size);

    // Set the state reading from the specified address
    // Returns the number of bytes read
    LLAMA_API size_t llama_state_set_data(
            struct llama_context * ctx,
                   const uint8_t * src,
                          size_t   size);

    // Save/load session file
    LLAMA_API bool llama_state_load_file(
            struct llama_context * ctx,
                      const char * path_session,
                     llama_token * tokens_out,
                          size_t   n_token_capacity,
                          size_t * n_token_count_out);

    LLAMA_API bool llama_state_save_file(
            struct llama_context * ctx,
                      const char * path_session,
               const llama_token * tokens,
                          size_t   n_token_count);

    // Get the exact size needed to copy the state of a single sequence
    LLAMA_API size_t llama_state_seq_get_size(
            struct llama_context * ctx,
                    llama_seq_id   seq_id);

    // Copy the state of a single sequence into the specified buffer
    LLAMA_API size_t llama_state_seq_get_data(
            struct llama_context * ctx,
                         uint8_t * dst,
                          size_t   size,
                    llama_seq_id   seq_id);

    // Copy the sequence data (originally copied with `llama_state_seq_get_data`) into the specified sequence
    // Returns:
    //  - Positive: Ok
    //  - Zero: Failed to load
    LLAMA_API size_t llama_state_seq_set_data(
            struct llama_context * ctx,
                   const uint8_t * src,
                          size_t   size,
                    llama_seq_id   dest_seq_id);

    // Exact serialized file bytes, including file framing and prompt tokens. Does not write.
    LLAMA_API size_t llama_state_seq_file_size(
            struct llama_context * ctx,
                    llama_seq_id   seq_id,
               const llama_token * tokens,
                          size_t   n_token_count);

    LLAMA_API size_t llama_state_seq_save_file(
            struct llama_context * ctx,
                      const char * filepath,
                    llama_seq_id   seq_id,
               const llama_token * tokens,
                          size_t   n_token_count);

    // If tokens_out is NULL, only the token count is reported through n_token_count_out and no state is loaded
    LLAMA_API size_t llama_state_seq_load_file(
            struct llama_context * ctx,
                      const char * filepath,
                    llama_seq_id   dest_seq_id,
                     llama_token * tokens_out,
                          size_t   n_token_capacity,
                          size_t * n_token_count_out);

    // Continuum fork: a sequence state file's BODY (the bytes llama_state_seq_save_file writes after
    // its framing and tokens) moved between the context and host memory, so the caller can write or
    // read the file on another thread while this context keeps decoding. get copies the sequence's
    // state out into `dst` (size from file_body_size); set loads a body read from such a file into
    // `dest_seq_id`. Each returns the bytes copied, 0 on failure (a failed set leaves the sequence empty).
    LLAMA_API size_t llama_state_seq_file_body_size(struct llama_context * ctx, llama_seq_id seq_id);
    LLAMA_API size_t llama_state_seq_get_file_body(
            struct llama_context * ctx, llama_seq_id seq_id, uint8_t * dst, size_t size);
    LLAMA_API size_t llama_state_seq_set_file_body(
            struct llama_context * ctx, llama_seq_id dest_seq_id, const uint8_t * src, size_t size);

#define LLAMA_STATE_SEQ_FLAGS_NONE 0

// for backwards-compat
#define LLAMA_STATE_SEQ_FLAGS_SWA_ONLY 1

// work only with partial states, such as SWA KV cache or recurrent cache (e.g. Mamba)
#define LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY 1

// Keeps the tensor data on device buffers (i.e. not accessible in host memory, but faster save/load).
// Getting the state for a seq_id with this flag invalidates all prior states gotten for that seq_id with this flag.
#define LLAMA_STATE_SEQ_FLAGS_ON_DEVICE 2

    typedef uint32_t llama_state_seq_flags;

    LLAMA_API size_t llama_state_seq_get_size_ext(
            struct llama_context * ctx,
                    llama_seq_id   seq_id,
           llama_state_seq_flags   flags);

    LLAMA_API size_t llama_state_seq_get_data_ext(
            struct llama_context * ctx,
                         uint8_t * dst,
                          size_t   size,
                    llama_seq_id   seq_id,
           llama_state_seq_flags   flags);

    LLAMA_API size_t llama_state_seq_set_data_ext(
            struct llama_context * ctx,
                   const uint8_t * src,
                          size_t   size,
                    llama_seq_id   dest_seq_id,
           llama_state_seq_flags   flags);

    //
    // Decoding
    //

    // Return batch for single sequence of tokens
    // The sequence ID will be fixed to 0
    // The position of the tokens will be tracked automatically by llama_decode
    //
    // NOTE: this is a helper function to facilitate transition to the new batch API - avoid using it
    //
    DEPRECATED(LLAMA_API struct llama_batch llama_batch_get_one(
                  llama_token * tokens,
                      int32_t   n_tokens),
            "use llama_batch_ext_init and llama_batch_ext_add_token instead");

    // Allocates a batch of tokens on the heap that can hold a maximum of n_tokens
    // Each token can be assigned up to n_seq_max sequence ids
    // The batch has to be freed with llama_batch_free()
    // If embd != 0, llama_batch.embd will be allocated with size of n_tokens * embd * sizeof(float)
    // Otherwise, llama_batch.token will be allocated to store n_tokens llama_token
    // The rest of the llama_batch members are allocated with size n_tokens
    // All members are left uninitialized
    DEPRECATED(LLAMA_API struct llama_batch llama_batch_init(
            int32_t n_tokens,
            int32_t embd,
            int32_t n_seq_max),
            "use llama_batch_ext_init instead");

    // Frees a batch of tokens allocated with llama_batch_init()
    DEPRECATED(LLAMA_API void llama_batch_free(struct llama_batch batch),
            "use llama_batch_ext_free instead");

    // Process a batch of tokens.
    // In contrast to llama_decode() - this call does not use KV cache.
    // For encode-decoder contexts, processes the batch using the encoder.
    // Can store the encoder output internally for later use by the decoder's cross-attention layers.
    //   0 - success
    // < 0 - error. the memory state is restored to the state before this call
    DEPRECATED(LLAMA_API int32_t llama_encode(
            struct llama_context * ctx,
              struct llama_batch   batch),
            "use llama_process with LLAMA_PROCESS_TYPE_ENCODE instead");

    // Process a batch of tokens.
    // Requires the context to have a memory.
    // For encode-decoder contexts, processes the batch using the decoder.
    // Positive return values does not mean a fatal error, but rather a warning.
    // Upon fatal-error or abort, the ubatches that managed to be been processed will remain in the memory state of the context
    //   To handle this correctly, query the memory state using llama_memory_seq_pos_min() and llama_memory_seq_pos_max()
    // Upon other return values, the memory state is restored to the state before this call
    //    0 - success
    //    1 - could not find a KV slot for the batch (try reducing the size of the batch or increase the context)
    //    2 - aborted     (processed ubatches will remain in the context's memory)
    //   -1 - invalid input batch
    // < -1 - fatal error (processed ubatches will remain in the context's memory)
    DEPRECATED(LLAMA_API int32_t llama_decode(
            struct llama_context * ctx,
              struct llama_batch   batch),
            "use llama_process with LLAMA_PROCESS_TYPE_DECODE instead");

    //
    // Extended batch API
    //

    struct llama_batch_ext;

    struct llama_embd {
        const float * data;
        size_t n_rows; // number of embedding rows in data
        size_t n_embd; // size of one row
    };

    LLAMA_API struct llama_batch_ext * llama_batch_ext_init (struct llama_context * ctx);
    LLAMA_API void                     llama_batch_ext_free (struct llama_batch_ext * batch);
    LLAMA_API void                     llama_batch_ext_clear(struct llama_batch_ext * batch);

    // Add an input token to the batch, with default values:
    //     id = LLAMA_TOKEN_NULL
    //     embd = nullptr
    //     pos = not set, the caller must set it with llama_batch_ext_set_pos()
    // Returns the batch index (>= 0)
    // On error:
    //     -1: batch is full
    //     -2: token is invalid (id == LLAMA_TOKEN_NULL or invalid embd)
    //     -3: invalid sequence id
    LLAMA_API int32_t llama_batch_ext_add      (struct llama_batch_ext * batch, llama_seq_id seq_id);

    // Add an input token to the batch, with a specified token ID or token embedding
    LLAMA_API int32_t llama_batch_ext_add_token(struct llama_batch_ext * batch, llama_seq_id seq_id, llama_token id);
    LLAMA_API int32_t llama_batch_ext_add_embd (struct llama_batch_ext * batch, llama_seq_id seq_id, struct llama_embd embd);

    // Add the token at index idx in the batch to another sequence id. The position will stays the same.
    // Note: this should be called before other _set() functions
    LLAMA_API bool llama_batch_ext_add_seq(
                                struct llama_batch_ext * batch,
                                               int32_t   idx,
                                          llama_seq_id   seq_id);

    // Set the token embedding for the token at index idx in the batch
    // use it after llama_batch_ext_add_token() to have an entry with both a token id and an embedding
    LLAMA_API bool llama_batch_ext_set_embd_token(
                                struct llama_batch_ext * batch,
                                               int32_t   idx,
                                     struct llama_embd   embd);

    // Set the "state" embedding for the token at index idx in the batch
    // "state" here means extra hidden state carried over from a previous stage, e.g.:
    //   - MTP: state from N layers of the target model
    //   - Qwen3 VL (deepstack): state from N layers of the vision encoder
    //   - LiliCorr: context embeddings for the transformers
    // Returns false if the context does not take a state embedding (MTP and LiliCorr contexts do)
    LLAMA_API bool llama_batch_ext_set_embd_state(
                                struct llama_batch_ext * batch,
                                               int32_t   idx,
                                     struct llama_embd   embd);

    // Add an entry whose embedding is row `row` of the layer input device buffer of ctx_other.
    // All entries of the batch must be of this kind. Positions are set with llama_batch_ext_set_pos(), n_pos_per_embd of them.
    // Returns the batch index (>= 0), or the llama_batch_ext_add() error codes.
    LLAMA_API int32_t llama_batch_ext_add_embd_row(struct llama_batch_ext * batch, llama_seq_id seq_id, int32_t row);

    // The state of entry idx is row `row` of the h_nextn device buffer of the context set with llama_set_ctx_state_src().
    // All entries of a batch have a state row, or none.
    LLAMA_API bool llama_batch_ext_set_embd_state_row(struct llama_batch_ext * batch, int32_t idx, int32_t row);

    // Set if output embeddings should be available for the token at index idx in the batch
    // Note: for now, this is equivalent to setting the output logits
    LLAMA_API bool llama_batch_ext_set_output_embd(
                                struct llama_batch_ext * batch,
                                               int32_t  idx,
                                                  bool  value);

    // Set output logits for the token at index idx in the batch
    // Note: for now, this is equivalent to setting the output embd
    LLAMA_API bool llama_batch_ext_set_output_logits(
                                struct llama_batch_ext * batch,
                                               int32_t  idx,
                                                  bool  value);

    // Set custom position for the token at index idx in the batch
    // For M-RoPE models:
    //     - Embedding tokens must have n_pos_per_embd positions per token, in order [t, y, x, z]; t is also the KV cache position
    //     - Text token only requires one single position per token
    LLAMA_API bool llama_batch_ext_set_pos(
                                struct llama_batch_ext * batch,
                                               int32_t   idx,
                                       const llama_pos * pos);

    // TODO: implement get_embeddings() and get_logits() for llama_batch_ext

    // Return values are the same as llama_decode()
    LLAMA_API int32_t llama_process(
                                struct llama_context * ctx,
                             enum llama_process_type   type,
                              struct llama_batch_ext * batch);

    // Set the number of threads used for decoding
    // n_threads is the number of threads used for generation (single token)
    // n_threads_batch is the number of threads used for prompt and batch processing (multiple tokens)
    LLAMA_API void llama_set_n_threads(struct llama_context * ctx, int32_t n_threads, int32_t n_threads_batch);

    // Get the number of threads used for generation of a single token.
    LLAMA_API int32_t llama_n_threads(struct llama_context * ctx);

    // Get the number of threads used for prompt and batch processing (multiple token).
    LLAMA_API int32_t llama_n_threads_batch(struct llama_context * ctx);

    // Set whether the context outputs embeddings or not
    // TODO: rename to avoid confusion with llama_get_embeddings()
    LLAMA_API void llama_set_embeddings(struct llama_context * ctx, bool embeddings);

    // Set whether to use causal attention or not
    // If set to true, the model will only attend to the past tokens
    LLAMA_API void llama_set_causal_attn(struct llama_context * ctx, bool causal_attn);

    // Returns whether the context is currently using causal attention
    LLAMA_API bool llama_get_causal_attn(const struct llama_context * ctx);

    // Set abort callback
    LLAMA_API void llama_set_abort_callback(struct llama_context * ctx, ggml_abort_callback abort_callback, void * abort_callback_data);

    // Wait until all computations are finished
    // This is automatically done when using one of the functions below to obtain the computation results
    // and is not necessary to call it explicitly in most cases
    LLAMA_API void llama_synchronize(struct llama_context * ctx);

    // Token logits obtained from the last call to llama_decode()
    // The logits for which llama_batch.logits[i] != 0 are stored contiguously
    // in the order they have appeared in the batch.
    // Rows: number of tokens for which llama_batch.logits[i] != 0
    // Cols: n_vocab
    // TODO: deprecate in favor of llama_get_logits_ith() (ref: https://github.com/ggml-org/llama.cpp/pull/14853#issuecomment-3113143522)
    LLAMA_API float * llama_get_logits(struct llama_context * ctx);

    // Logits for the ith token. For positive indices, Equivalent to:
    // llama_get_logits(ctx) + ctx->output_ids[i]*n_vocab
    // Negative indices can be used to access logits in reverse order, -1 is the last logit.
    // returns NULL for invalid ids.
    LLAMA_API float * llama_get_logits_ith(struct llama_context * ctx, int32_t i);

    // Get all output token embeddings.
    // when pooling_type == LLAMA_POOLING_TYPE_NONE or when using a generative model,
    // the embeddings for which llama_batch.logits[i] != 0 are stored contiguously
    // in the order they have appeared in the batch.
    // shape: [n_outputs*n_embd]
    // Otherwise, returns NULL.
    // TODO: deprecate in favor of llama_get_embeddings_ith() (ref: https://github.com/ggml-org/llama.cpp/pull/14853#issuecomment-3113143522)
    LLAMA_API float * llama_get_embeddings(struct llama_context * ctx);

    // Get the embeddings for the ith token. For positive indices, Equivalent to:
    // llama_get_embeddings(ctx) + ctx->output_ids[i]*n_embd
    // Negative indices can be used to access embeddings in reverse order, -1 is the last embedding.
    // shape: [n_embd] (1-dimensional)
    // returns NULL for invalid ids.
    LLAMA_API float * llama_get_embeddings_ith(struct llama_context * ctx, int32_t i);

    // Get the embeddings for a sequence id
    // Returns NULL if pooling_type is LLAMA_POOLING_TYPE_NONE
    // when pooling_type == LLAMA_POOLING_TYPE_RANK, returns float[n_cls_out] with the rank(s) of the sequence
    // otherwise: float[n_embd] (1-dimensional)
    LLAMA_API float * llama_get_embeddings_seq(struct llama_context * ctx, llama_seq_id seq_id);

    //
    // NextN / speculative decoding API
    //

    // Set whether the context outputs nextn embeddings or not
    // If masked == true,  output the embeddings only for the tokens with batch.logits != 0
    // If masked == false, output the embeddings for all tokens in the batch regardless of batch.logits
    LLAMA_API void llama_set_embeddings_nextn(struct llama_context * ctx, bool value, bool masked);

    // Select which appended NextN block the DECODER_MTP graph runs (offset past
    // the trunk: il = n_layer() + offset). Used by the speculative NextN driver to
    // chain multiple trained NextN heads. Default 0 (first head).
    LLAMA_API void llama_set_nextn_layer_offset(struct llama_context * ctx, int32_t offset);

    // Get all nextn embeddings, mirroring llama_get_embeddings()
    LLAMA_API float * llama_get_embeddings_nextn(struct llama_context * ctx);

    // Get the nextn embeddings for the ith token, mirroring llama_get_embeddings_ith()
    LLAMA_API float * llama_get_embeddings_nextn_ith(struct llama_context * ctx, int32_t i);

    // Set whether the context outputs the input embeddings of a specific layer
    LLAMA_API void llama_set_embeddings_layer_inp(struct llama_context * ctx, uint32_t lid, bool value);

    // Get the input embeddings of a specific layer, mirroring llama_get_embeddings()
    LLAMA_API float * llama_get_embeddings_layer_inp(struct llama_context * ctx, uint32_t lid);

    // Write the enabled layer inputs to a device buffer [n_layer_inp*n_embd, n_batch] instead of host memory.
    // Row r holds the token at batch index r, layers in ascending layer id order.
    LLAMA_API void llama_set_embeddings_layer_inp_dev(struct llama_context * ctx, bool value);

    // Whether decode accepts entries added with llama_batch_ext_add_embd_row()
    // (needs a DFlash/DSpark decoder context whose ctx_other has a layer input device buffer).
    LLAMA_API bool llama_supports_embd_row(const struct llama_context * ctx);

    // Write the unmasked h_nextn rows (see llama_set_embeddings_nextn) of each decode to a device buffer
    // [n_embd_out, n_batch + n_seq_max] instead of host memory: row r < n_batch is the token at batch index r of the last decode,
    // row n_batch + s is free for the caller, e.g. for seq s (see llama_set_embeddings_nextn_rows()).
    // Returns false if the buffer cannot be used, the rows are then extracted to host memory.
    LLAMA_API bool llama_set_embeddings_nextn_dev(struct llama_context * ctx, bool value);

    // Copy rows of the h_nextn device buffer to or from host memory, ordered after the last decode and its readers
    LLAMA_API bool llama_get_embeddings_nextn_rows(struct llama_context * ctx, int64_t row0, int64_t n_rows, float * out);
    LLAMA_API bool llama_set_embeddings_nextn_rows(struct llama_context * ctx, int64_t row0, int64_t n_rows, const float * data);

    // Read the state rows of batches (see llama_batch_ext_set_embd_state_row()) from the h_nextn device buffer of ctx_src.
    // Returns whether decode accepts batches with state rows.
    LLAMA_API bool llama_set_ctx_state_src(struct llama_context * ctx, struct llama_context * ctx_src);

    // The paired context (llama_context_params::ctx_other), e.g. the target context of a draft context; may be nullptr
    LLAMA_API struct llama_context * llama_get_ctx_other(struct llama_context * ctx);

    //
    // backend sampling API [EXPERIMENTAL]
    // note: use only if the llama_context was created with at least one llama_sampler_seq_config
    //

    // Get the backend sampled token for the ith token.
    // With multiple outputs, sampler state advances when the token is accepted,
    // not when it is read through this function.
    // When accepting multiple outputs, accept a contiguous prefix in output order.
    // Returns LLAMA_TOKEN_NULL if no token was sampled.
    LLAMA_API llama_token llama_get_sampled_token_ith(struct llama_context * ctx, int32_t i);

    // Get the backend sampled probabilities for the ith token
    // The index matches llama_get_sampled_token_ith().
    // Returns NULL if no probabilities were generated.
    LLAMA_API float *  llama_get_sampled_probs_ith      (struct llama_context * ctx, int32_t i);
    LLAMA_API uint32_t llama_get_sampled_probs_count_ith(struct llama_context * ctx, int32_t i);

    // Get the backend sampled logits for the ith token
    // Returns NULL if no logits were sampled.
    LLAMA_API float *  llama_get_sampled_logits_ith      (struct llama_context * ctx, int32_t i);
    LLAMA_API uint32_t llama_get_sampled_logits_count_ith(struct llama_context * ctx, int32_t i);

    // Get the backend sampled candidates (token ids) for the ith token
    // These are needed to map probability/logit indices to vocab token ids.
    // Returns NULL if no candidates were sampled.
    LLAMA_API llama_token * llama_get_sampled_candidates_ith      (struct llama_context * ctx, int32_t i);
    LLAMA_API uint32_t      llama_get_sampled_candidates_count_ith(struct llama_context * ctx, int32_t i);

    //
    // Vocab
    //

    LLAMA_API const char * llama_vocab_get_text(const struct llama_vocab * vocab, llama_token token);

    LLAMA_API float llama_vocab_get_score(const struct llama_vocab * vocab, llama_token token);

    LLAMA_API enum llama_token_attr llama_vocab_get_attr(const struct llama_vocab * vocab, llama_token token);

    // Check if the token is supposed to end generation (end-of-generation, eg. EOS, EOT, etc.)
    LLAMA_API bool llama_vocab_is_eog(const struct llama_vocab * vocab, llama_token token);

    // Identify if Token Id is a control token or a render-able token
    LLAMA_API bool llama_vocab_is_control(const struct llama_vocab * vocab, llama_token token);

    // Special tokens
    LLAMA_API llama_token llama_vocab_bos(const struct llama_vocab * vocab); // beginning-of-sentence
    LLAMA_API llama_token llama_vocab_eos(const struct llama_vocab * vocab); // end-of-sentence
    LLAMA_API llama_token llama_vocab_eot(const struct llama_vocab * vocab); // end-of-turn
    LLAMA_API llama_token llama_vocab_sep(const struct llama_vocab * vocab); // sentence separator
    LLAMA_API llama_token llama_vocab_nl (const struct llama_vocab * vocab); // next-line
    LLAMA_API llama_token llama_vocab_pad(const struct llama_vocab * vocab); // padding
    LLAMA_API llama_token llama_vocab_mask(const struct llama_vocab * vocab); // mask

    LLAMA_API bool llama_vocab_get_add_bos(const struct llama_vocab * vocab);
    LLAMA_API bool llama_vocab_get_add_eos(const struct llama_vocab * vocab);
    LLAMA_API bool llama_vocab_get_add_sep(const struct llama_vocab * vocab);

    // model-specific suppress tokens (gguf key: tokenizer.ggml.suppress_tokens)
    LLAMA_API const llama_token * llama_vocab_get_suppress_tokens(const struct llama_vocab * vocab, int32_t * n_suppress_tokens);

    LLAMA_API llama_token llama_vocab_fim_pre(const struct llama_vocab * vocab);
    LLAMA_API llama_token llama_vocab_fim_suf(const struct llama_vocab * vocab);
    LLAMA_API llama_token llama_vocab_fim_mid(const struct llama_vocab * vocab);
    LLAMA_API llama_token llama_vocab_fim_pad(const struct llama_vocab * vocab);
    LLAMA_API llama_token llama_vocab_fim_rep(const struct llama_vocab * vocab);
    LLAMA_API llama_token llama_vocab_fim_sep(const struct llama_vocab * vocab);

    //
    // Tokenization
    //
    // The API is thread-safe.
    //

    /// @details Convert the provided text into tokens.
    /// @param tokens The tokens pointer must be large enough to hold the resulting tokens.
    /// @return Returns the number of tokens on success, no more than n_tokens_max
    /// @return Returns a negative number on failure - the number of tokens that would have been returned
    /// @return Returns INT32_MIN on overflow (e.g., tokenization result size exceeds int32_t limit)
    /// @param add_special Allow to add BOS and EOS tokens if model is configured to do so.
    /// @param parse_special Allow tokenizing special and/or control tokens which otherwise are not exposed and treated
    ///                      as plaintext. Does not insert a leading space.
    LLAMA_API int32_t llama_tokenize(
        const struct llama_vocab * vocab,
                      const char * text,
                         int32_t   text_len,
                     llama_token * tokens,
                         int32_t   n_tokens_max,
                            bool   add_special,
                            bool   parse_special);

    // Token Id -> Piece.
    // Uses the vocabulary in the provided context.
    // Does not write null terminator to the buffer.
    // User can skip up to 'lstrip' leading spaces before copying (useful when encoding/decoding multiple tokens with 'add_space_prefix')
    // @param special If true, special tokens are rendered in the output.
    LLAMA_API int32_t llama_token_to_piece(
              const struct llama_vocab * vocab,
                           llama_token   token,
                                  char * buf,
                               int32_t   length,
                               int32_t   lstrip,
                                  bool   special);

    /// @details Convert the provided tokens into text (inverse of llama_tokenize()).
    /// @param text The char pointer must be large enough to hold the resulting text.
    /// @return Returns the number of chars/bytes on success, no more than text_len_max.
    /// @return Returns a negative number on failure - the number of chars/bytes that would have been returned.
    /// @param remove_special Allow to remove BOS and EOS tokens if model is configured to do so.
    /// @param unparse_special If true, special tokens are rendered in the output.
    LLAMA_API int32_t llama_detokenize(
        const struct llama_vocab * vocab,
               const llama_token * tokens,
                         int32_t   n_tokens,
                            char * text,
                         int32_t   text_len_max,
                            bool   remove_special,
                            bool   unparse_special);

    //
    // Chat templates
    //

    /// Apply chat template. Inspired by hf apply_chat_template() on python.
    ///
    /// NOTE: This function does not use a jinja parser. It only support a pre-defined list of template. See more: https://github.com/ggml-org/llama.cpp/wiki/Templates-supported-by-llama_chat_apply_template
    /// @param tmpl A Jinja template to use for this chat.
    /// @param chat Pointer to a list of multiple llama_chat_message
    /// @param n_msg Number of llama_chat_message in this chat
    /// @param add_ass Whether to end the prompt with the token(s) that indicate the start of an assistant message.
    /// @param buf A buffer to hold the output formatted prompt. The recommended alloc size is 2 * (total number of characters of all messages)
    /// @param length The size of the allocated buffer
    /// @return The total number of bytes of the formatted prompt. If is it larger than the size of buffer, you may need to re-alloc it and then re-apply the template.
    LLAMA_API int32_t llama_chat_apply_template(
                            const char * tmpl,
       const struct llama_chat_message * chat,
                                size_t   n_msg,
                                  bool   add_ass,
                                  char * buf,
                               int32_t   length);

    // Get list of built-in chat templates
    LLAMA_API int32_t llama_chat_builtin_templates(const char ** output, size_t len);

    //
    // Sampling API
    //
    // Sample usage:
    //
    //    // prepare the sampling chain at the start
    //    auto sparams = llama_sampler_chain_default_params();
    //
    //    llama_sampler * smpl = llama_sampler_chain_init(sparams);
    //
    //    llama_sampler_chain_add(smpl, llama_sampler_init_top_k(50));
    //    llama_sampler_chain_add(smpl, llama_sampler_init_top_p(0.9, 1));
    //    llama_sampler_chain_add(smpl, llama_sampler_init_temp (0.8));
    //
    //    // typically, the chain should end with a sampler such as "greedy", "dist" or "mirostat"
    //    // this sampler will be responsible to select the actual token
    //    llama_sampler_chain_add(smpl, llama_sampler_init_dist(seed));
    //
    //    ...
    //
    //    // decoding loop:
    //    while (...) {
    //        ...
    //
    //        llama_decode(ctx, batch);
    //
    //        // sample from the logits of the last token in the batch
    //        const llama_token id = llama_sampler_sample(smpl, ctx, -1);
    //
    //        ...
    //    }
    //
    //    llama_sampler_free(smpl);
    //

    typedef void * llama_sampler_context_t;

    struct llama_sampler_data {
        struct ggml_tensor * logits;
        struct ggml_tensor * probs;
        struct ggml_tensor * sampled;
        struct ggml_tensor * candidates;
    };

    // user code can implement the interface below in order to create custom llama_sampler
    struct llama_sampler_i {
        const char *           (*name)  (const struct llama_sampler * smpl);                                 // can be NULL
        void                   (*accept)(      struct llama_sampler * smpl, llama_token token);              // can be NULL
        void                   (*apply) (      struct llama_sampler * smpl, llama_token_data_array * cur_p); // required
        void                   (*reset) (      struct llama_sampler * smpl);                                 // can be NULL
        struct llama_sampler * (*clone) (const struct llama_sampler * smpl);                                 // can be NULL if ctx is NULL
        void                   (*free)  (      struct llama_sampler * smpl);                                 // can be NULL if ctx is NULL

        // [EXPERIMENTAL]
        // backend sampling interface:

        // return true if the backend supports all ops needed by the sampler and can handle up to n_outputs_max_per_seq outputs per sequence
        // note: call once per sampler
        bool (*backend_init)(
                struct llama_sampler       * smpl,
                ggml_backend_buffer_type_t   buft,
                uint32_t                     n_outputs_max_per_seq);

        // call after .backend_apply()
        void (*backend_accept)(
                struct llama_sampler * smpl,
                struct ggml_context  * ctx,
                struct ggml_cgraph   * gf,
                struct ggml_tensor   * selected_token);

        // call after .backend_init()
        void (*backend_apply)(
                struct llama_sampler      * smpl,
                struct ggml_context       * ctx,
                struct ggml_cgraph        * gf,
                struct llama_sampler_data * data);

        // called before graph execution to set inputs for the current ubatch
        void (*backend_set_input)(struct llama_sampler * smpl);

        // called before rebuilding a sampling graph to clear any internal sampler state
        void (*backend_reset)(struct llama_sampler * smpl);

        // copy mutable state from src into dst while keeping dst's references to the current sampling graph
        // src and dst must have the same type and configuration
        void (*copy_state)(const struct llama_sampler * src, struct llama_sampler * dst);
    };

    struct llama_sampler {
        struct llama_sampler_i * iface;

        llama_sampler_context_t ctx;
    };

    // [EXPERIMENTAL]
    // attach a sampler to the context
    // note: prefer initializing the context with llama_context_params.samplers when possible
    LLAMA_API bool llama_set_sampler(struct llama_context * ctx, llama_seq_id seq_id, struct llama_sampler * smpl);

    // mirror of llama_sampler_i:
    LLAMA_API struct llama_sampler * llama_sampler_init  (      struct llama_sampler_i * iface, llama_sampler_context_t ctx);
    LLAMA_API const char *           llama_sampler_name  (const struct llama_sampler * smpl);
    LLAMA_API void                   llama_sampler_accept(      struct llama_sampler * smpl, llama_token token);
    LLAMA_API void                   llama_sampler_apply (      struct llama_sampler * smpl, llama_token_data_array * cur_p);
    LLAMA_API void                   llama_sampler_reset (      struct llama_sampler * smpl);
    LLAMA_API struct llama_sampler * llama_sampler_clone (const struct llama_sampler * smpl);
    LLAMA_API void                   llama_sampler_copy  (const struct llama_sampler * src, struct llama_sampler * dst);
    // important: do not free if the sampler has been added to a llama_sampler_chain (via llama_sampler_chain_add)
    LLAMA_API void                   llama_sampler_free  (      struct llama_sampler * smpl);

    // llama_sampler_chain
    // a type of llama_sampler that can chain multiple samplers one after another

    LLAMA_API struct llama_sampler * llama_sampler_chain_init(struct llama_sampler_chain_params params);

    // important: takes ownership of the sampler object and will free it when llama_sampler_free is called
    LLAMA_API void                   llama_sampler_chain_add(      struct llama_sampler * chain, struct llama_sampler * smpl);

    // return NULL if:
    //   - the sampler is NULL
    //   - the sampler is not a llama_sampler_chain
    //   - the index is out of bounds, unless i == -1
    //   - if i == -1, returns the chain itself (can be used to check if the sampler is a chain)
    LLAMA_API struct llama_sampler * llama_sampler_chain_get(      struct llama_sampler * chain, int32_t i);

    // the total number of samplers in the chain
    LLAMA_API int32_t                llama_sampler_chain_n  (const struct llama_sampler * chain);

    // after removing a sampler, the chain will no longer own it, and it will not be freed when the chain is freed
    LLAMA_API struct llama_sampler * llama_sampler_chain_remove(   struct llama_sampler * chain, int32_t i);

    // available samplers:

    LLAMA_API struct llama_sampler * llama_sampler_init_greedy(void);

    /// seed == LLAMA_DEFAULT_SEED to use a random seed.
    LLAMA_API struct llama_sampler * llama_sampler_init_dist(uint32_t seed);

    /// @details Top-K sampling described in academic paper "The Curious Case of Neural Text Degeneration" https://arxiv.org/abs/1904.09751
    /// Setting k <= 0 makes this a noop
    LLAMA_API struct llama_sampler * llama_sampler_init_top_k      (int32_t k);

    /// @details Nucleus sampling described in academic paper "The Curious Case of Neural Text Degeneration" https://arxiv.org/abs/1904.09751
    LLAMA_API struct llama_sampler * llama_sampler_init_top_p      (float   p, size_t min_keep);

    /// @details Minimum P sampling as described in https://github.com/ggml-org/llama.cpp/pull/3841
    LLAMA_API struct llama_sampler * llama_sampler_init_min_p      (float   p, size_t min_keep);

    /// @details Locally Typical Sampling implementation described in the paper https://arxiv.org/abs/2202.00666.
    LLAMA_API struct llama_sampler * llama_sampler_init_typical    (float   p, size_t min_keep);

    /// #details Updates the logits l_i` = l_i/t. When t <= 0.0f, the maximum logit is kept at it's original value, the rest are set to -inf
    LLAMA_API struct llama_sampler * llama_sampler_init_temp       (float   t);

    /// @details Dynamic temperature implementation (a.k.a. entropy) described in the paper https://arxiv.org/abs/2309.02772.
    LLAMA_API struct llama_sampler * llama_sampler_init_temp_ext   (float   t, float   delta, float exponent);

    /// @details XTC sampler as described in https://github.com/oobabooga/text-generation-webui/pull/6335
    LLAMA_API struct llama_sampler * llama_sampler_init_xtc        (float   p, float   t,     size_t min_keep, uint32_t seed);

    /// @details Top n sigma sampling as described in academic paper "Top-nσ: Not All Logits Are You Need" https://arxiv.org/pdf/2411.07641
    LLAMA_API struct llama_sampler * llama_sampler_init_top_n_sigma(float   n);

    /// @details Mirostat 1.0 algorithm described in the paper https://arxiv.org/abs/2007.14966. Uses tokens instead of words.
    /// @param candidates A vector of `llama_token_data` containing the candidate tokens, their probabilities (p), and log-odds (logit) for the current position in the generated text.
    /// @param tau  The target cross-entropy (or surprise) value you want to achieve for the generated text. A higher value corresponds to more surprising or less predictable text, while a lower value corresponds to less surprising or more predictable text.
    /// @param eta The learning rate used to update `mu` based on the error between the target and observed surprisal of the sampled word. A larger learning rate will cause `mu` to be updated more quickly, while a smaller learning rate will result in slower updates.
    /// @param m The number of tokens considered in the estimation of `s_hat`. This is an arbitrary value that is used to calculate `s_hat`, which in turn helps to calculate the value of `k`. In the paper, they use `m = 100`, but you can experiment with different values to see how it affects the performance of the algorithm.
    /// @param mu Maximum cross-entropy. This value is initialized to be twice the target cross-entropy (`2 * tau`) and is updated in the algorithm based on the error between the target and observed surprisal.
    LLAMA_API struct llama_sampler * llama_sampler_init_mirostat(
                             int32_t   n_vocab,
                            uint32_t   seed,
                               float   tau,
                               float   eta,
                             int32_t   m);

    /// @details Mirostat 2.0 algorithm described in the paper https://arxiv.org/abs/2007.14966. Uses tokens instead of words.
    /// @param candidates A vector of `llama_token_data` containing the candidate tokens, their probabilities (p), and log-odds (logit) for the current position in the generated text.
    /// @param tau  The target cross-entropy (or surprise) value you want to achieve for the generated text. A higher value corresponds to more surprising or less predictable text, while a lower value corresponds to less surprising or more predictable text.
    /// @param eta The learning rate used to update `mu` based on the error between the target and observed surprisal of the sampled word. A larger learning rate will cause `mu` to be updated more quickly, while a smaller learning rate will result in slower updates.
    /// @param mu Maximum cross-entropy. This value is initialized to be twice the target cross-entropy (`2 * tau`) and is updated in the algorithm based on the error between the target and observed surprisal.
    LLAMA_API struct llama_sampler * llama_sampler_init_mirostat_v2(
                            uint32_t   seed,
                               float   tau,
                               float   eta);

    /// @details Initializes a GBNF grammar, see grammars/README.md for details.
    /// @param vocab The vocabulary that this grammar will be used with.
    /// @param grammar_str The production rules for the grammar, encoded as a string. Returns an empty grammar if empty. Returns NULL if parsing of grammar_str fails.
    /// @param grammar_root The name of the start symbol for the grammar.
    LLAMA_API struct llama_sampler * llama_sampler_init_grammar(
            const struct llama_vocab * vocab,
                          const char * grammar_str,
                          const char * grammar_root);

    /// @details Lazy grammar sampler, introduced in https://github.com/ggml-org/llama.cpp/pull/9639
    /// @param trigger_patterns A list of patterns that will trigger the grammar sampler. Pattern will be matched from the start of the generation output, and grammar sampler will be fed content starting from its first match group.
    /// @param trigger_tokens A list of tokens that will trigger the grammar sampler. Grammar sampler will be fed content starting from the trigger token included.
    LLAMA_API struct llama_sampler * llama_sampler_init_grammar_lazy_patterns(
        const struct llama_vocab * vocab,
                      const char * grammar_str,
                      const char * grammar_root,
                     const char ** trigger_patterns,
                            size_t num_trigger_patterns,
               const llama_token * trigger_tokens,
                            size_t num_trigger_tokens);


    /// NOTE: Avoid using on the full vocabulary as searching for repeated tokens can become slow. For example, apply top-k or top-p sampling first.
    LLAMA_API struct llama_sampler * llama_sampler_init_penalties(
                             int32_t   n_vocab,
                             int32_t   penalty_last_n,   // last n tokens to penalize (0 = disable penalty)
                               float   penalty_repeat,   // must be > 0.0, 1.0 = disabled
                               float   penalty_freq,     // must be finite, 0.0 = disabled
                               float   penalty_present); // must be finite, 0.0 = disabled

    /// maximum number of distinct DRY sequence breakers, duplicates not counted
    /// processing each breaker scans the entire vocabulary, so the init cost is O(num_breakers x n_vocab)
    #define LLAMA_DRY_MAX_SEQ_BREAKERS 64

    ///  @details DRY sampler, designed by p-e-w, as described in: https://github.com/oobabooga/text-generation-webui/pull/5677, porting Koboldcpp implementation authored by pi6am: https://github.com/LostRuins/koboldcpp/pull/982
    LLAMA_API struct llama_sampler * llama_sampler_init_dry(
            const struct llama_vocab *  vocab,
                               float    dry_multiplier,
                               float    dry_base,
                             int32_t    dry_allowed_length,
                             int32_t    dry_penalty_last_n, // last n tokens to penalize (0 = disable penalty)
                          const char ** seq_breakers,
                              size_t    num_breakers);

    /// adaptive-p: select tokens near a configurable target probability over time.
    ///
    /// the adaptive-p sampler transforms the token probability distribution to favor tokens
    /// that fall near a user-configurable probability target.
    ///
    /// internally, the sampler maintains an exponential moving average of the *ORIGINAL*
    /// probabilities of selected tokens at each sampling step. it uses this EMA to compute an
    /// adapted target probability at each sampling step, thus maintaining the desired target
    /// probability over time.
    ///
    /// adaptive-p selects a token ID rather than just mutating candidates, so it must be last
    /// in the sampler chain (like mirostat, dist, greedy).
    ///
    /// only mild truncation before this sampler is recommended. we suggest applying min-p
    /// before adaptive-p as the only other active sampler in the chain.
    ///
    /// @param target select tokens near this probability (valid range 0.0 to 1.0; negative = disabled)
    /// @param decay  EMA decay for adaptation; history ≈ 1/(1-decay) tokens (valid range 0.0 - 0.99)
    /// @param seed   RNG seed
    ///
    /// ref: https://github.com/ggml-org/llama.cpp/pull/17927
    ///
    LLAMA_API struct llama_sampler * llama_sampler_init_adaptive_p(
                               float   target,
                               float   decay,
                            uint32_t   seed);

    LLAMA_API struct llama_sampler * llama_sampler_init_logit_bias(
                             int32_t   n_vocab,
                             int32_t   n_logit_bias,
              const llama_logit_bias * logit_bias);

    // this sampler is meant to be used for fill-in-the-middle infilling
    // it's supposed to be used after top_k + top_p sampling
    //
    // 1. if the sum of the EOG probs times the number of candidates is higher than the sum of the other probs -> pick EOG
    // 2. combine probs of tokens that have the same prefix
    //
    // example:
    //
    // - before:
    //   "hel":   0.5
    //   "hell":  0.2
    //   "hello": 0.1
    //   "dummy": 0.1
    //
    // - after:
    //   "hel":   0.8
    //   "dummy": 0.1
    //
    // 3. discard non-EOG tokens with low prob
    // 4. if no tokens are left -> pick EOT
    //
    LLAMA_API struct llama_sampler * llama_sampler_init_infill(const struct llama_vocab * vocab);

    // Returns the seed used by the sampler if applicable, LLAMA_DEFAULT_SEED otherwise
    LLAMA_API uint32_t llama_sampler_get_seed(const struct llama_sampler * smpl);

    /// @details Sample and accept a token from the idx-th output of the last evaluation
    // For multiple outputs from one sampler, call this function in output order without gaps.
    //
    // Shorthand for:
    //    const auto * logits = llama_get_logits_ith(ctx, idx);
    //    llama_token_data_array cur_p = { ... init from logits ... };
    //    llama_sampler_apply(smpl, &cur_p);
    //    auto token = cur_p.data[cur_p.selected].id;
    //    llama_sampler_accept(smpl, token);
    //    return token;
    // Returns the sampled token
    LLAMA_API llama_token llama_sampler_sample(struct llama_sampler * smpl, struct llama_context * ctx, int32_t idx);

    // TODO: extend in the future
    //LLAMA_API void llama_decode_with_sampler(struct llama_context * ctx, struct llama_sampler * smpl, struct llama_batch batch, ...);

    //
    // Model split
    //

    /// @details Build a split GGUF final path for this chunk.
    ///          llama_split_path(split_path, sizeof(split_path), "/models/ggml-model-q4_0", 2, 4) => split_path = "/models/ggml-model-q4_0-00002-of-00004.gguf"
    //  Returns the split_path length.
    LLAMA_API int32_t llama_split_path(char * split_path, size_t maxlen, const char * path_prefix, int32_t split_no, int32_t split_count);

    /// @details Extract the path prefix from the split_path if and only if the split_no and split_count match.
    ///          llama_split_prefix(split_prefix, 64, "/models/ggml-model-q4_0-00002-of-00004.gguf", 2, 4) => split_prefix = "/models/ggml-model-q4_0"
    //  Returns the split_prefix length.
    LLAMA_API int32_t llama_split_prefix(char * split_prefix, size_t maxlen, const char * split_path, int32_t split_no, int32_t split_count);

    // Print system information
    LLAMA_API const char * llama_print_system_info(void);

    // Set callback for all future logging events.
    // If this is not called, or NULL is supplied, everything is output on stderr.
    // The logger state is global so these functions are NOT thread safe.
    LLAMA_API void llama_log_get(ggml_log_callback * log_callback, void ** user_data);
    LLAMA_API void llama_log_set(ggml_log_callback   log_callback, void *  user_data);

    //
    // Performance utils
    //
    // NOTE: Used by llama.cpp examples/tools, avoid using in third-party apps. Instead, do your own performance measurements.
    //

    struct llama_perf_context_data {
        // ms == milliseconds
        double t_start_ms;  // absolute start time
        double t_load_ms;   // time needed for loading the model
        double t_p_eval_ms; // time needed for processing the prompt
        double t_eval_ms;   // time needed for generating tokens

        int32_t n_p_eval;   // number of prompt tokens
        int32_t n_eval;     // number of generated tokens
        int32_t n_reused;   // number of times a ggml compute graph had been reused
        int32_t n_reallocs_same; // number of graph reallocations during inference with an unchanged graph size
        int32_t n_reallocs_diff; // number of graph reallocations during inference with a changed graph size
    };

    struct llama_perf_sampler_data {
        double t_sample_ms; // time needed for sampling in ms

        int32_t n_sample;   // number of sampled tokens
    };

    LLAMA_API struct llama_perf_context_data llama_perf_context      (const struct llama_context * ctx);
    LLAMA_API void                           llama_perf_context_print(const struct llama_context * ctx);
    LLAMA_API void                           llama_perf_context_reset(      struct llama_context * ctx);

    // NOTE: the following work only with samplers constructed via llama_sampler_chain_init
    LLAMA_API struct llama_perf_sampler_data llama_perf_sampler      (const struct llama_sampler * chain);
    LLAMA_API void                           llama_perf_sampler_print(const struct llama_sampler * chain);
    LLAMA_API void                           llama_perf_sampler_reset(      struct llama_sampler * chain);

    //
    // training
    //

    // function that returns whether or not a given tensor contains trainable parameters
    typedef bool (*llama_opt_param_filter)(const struct ggml_tensor * tensor, void * userdata);

    // always returns true
    LLAMA_API bool llama_opt_param_filter_all(const struct ggml_tensor * tensor, void * userdata);

    // Continuum (MIND-PARTS §8c point 3): memory the caller owns for a shadow's optimizer state (her gene's block, mapped
    // for the optimizer's life): `size` bytes at `data`, aligned as asked, `steps` the slot for its committed step count,
    // `restored` when it holds state saved before. The context wraps it for the device her adapter lives on.
    struct llama_opt_block {
        void    * data;
        size_t    size;
        int64_t * steps;
        bool      restored;
    };
    typedef bool (*llama_opt_static_storage)(size_t bytes, uint64_t layout, size_t alignment, struct llama_opt_block * block, void * user_data);

    struct llama_opt_params {
        uint32_t n_ctx_train; // assumed context size post training, use context size specified in llama_context if 0

        llama_opt_param_filter param_filter; // callback for determining which tensors contain trainable parameters
        void * param_filter_ud;              // userdata for determining which tensors contain trainable parameters

        ggml_opt_get_optimizer_params get_opt_pars; // callback for calculating optimizer parameters
        void * get_opt_pars_ud;                     // userdata for calculating optimizer parameters

        enum ggml_opt_optimizer_type optimizer_type;

        // LoRA-only training: when set, ONLY this adapter's A/B tensors are offered to
        // param_filter as trainable parameters and every base tensor stays frozen
        // (gradients still flow through the base, quantized or not, to the adapter).
        // The adapter must already be attached to the context (llama_set_adapters_lora)
        // with a non-zero scale, or its tensors are not in the graph; its A/B tensors
        // must be F32. NULL keeps the full-model walk.
        struct llama_adapter_lora * adapter;

        // Recompute each layer's intermediates in the backward pass from its input (the
        // per-layer residual, "l_out") instead of keeping every layer's alive: about one extra
        // forward, and one layer's attention scores in memory instead of all of them.
        bool recompute;

        // THE EXACT WALK (pure attention models): one optimizer step per training window, with
        // each chunk's loss carried backward through the cached K/V of every chunk before it, so
        // the step is the gradient of the whole window's loss, not of each chunk alone. false keeps
        // the walk's stop-gradient at each chunk boundary. walk_horizon: how many cached positions
        // before a chunk receive its gradient (0 = the whole window).
        bool     walk_exact;
        uint32_t walk_horizon;

        // Allocation authority belongs to the caller. These existing allocator callbacks
        // are refreshed on every shadow selection, including selecting the same shadow.
        // User data must outlive the reply and its stable restoration.
        ggml_opt_static_allocation_callback static_admission;
        void * static_admission_data;
        ggml_backend_sched_allocation_callback workspace_admission;
        void * workspace_admission_data;
        // Continuum (MIND-PARTS §8c point 3): where the shadow's optimizer state lives (llama_opt_block); NULL: ggml allocates it
        llama_opt_static_storage static_storage;
        void * static_storage_data;
    };

    // false, with nothing changed and llama_opt_failure saying why, when the adapter to train cannot
    // train: not attached at a non-zero scale, an A/B tensor that is not F32, or none of its tensors
    // selected by the filter. A serving context refuses the learn instead of aborting.
    LLAMA_API bool llama_opt_init(struct llama_context * lctx, struct llama_model * model, struct llama_opt_params lopt_params);
    // A serving context trains one shadow per mind: llama_opt_init with another adapter makes it the
    // trained shadow, creating its optimizer the first time and keeping every shadow's moments across
    // switches. llama_opt_release forgets one shadow's optimizer before its adapter is unloaded: true
    // when no optimizer references the adapter any more (released, or it never had one); false,
    // with llama_opt_failure saying why, when a live reply is training that shadow (unload must wait).
    LLAMA_API bool llama_opt_release(struct llama_context * lctx, const struct llama_adapter_lora * adapter);
    // Restore the serving scheduler only after every optimizer and reply releases it.
    // True proves training workspace was replaced; serving KV and window are unchanged.
    LLAMA_API bool llama_opt_release_workspace(struct llama_context * lctx);
    // Restore one shadow generation in place, preserving optimizer tensor identity. The caller
    // owns verified same-generation files/binding, stable adapter exclusion, and serialized queue
    // custody. Both payloads are prepared before mutation. An interrupted apply quarantines the
    // shadow from inference and learning until a complete known-good restore succeeds.
    // Backend tensor writes/synchronization expose no recoverable status: normal return is their
    // completion contract (CUDA failures abort). This API cannot detect silent backend corruption.
    // Optimizer component only: caller must save adapter weights and verified binding in the same generation.
    // Explicit zero-step optimizer artifact after prepare_restore; shadow must be detached.
    // Does not consume experience or enable learning. Caller commits same-generation weights,
    // policy and integrity, then state_restore releases the initial generation for its first update.
    LLAMA_API bool llama_opt_state_write_initial(struct llama_context * ctx, FILE * optimizer, const char * binding);
    LLAMA_API bool llama_opt_state_write(struct llama_context * ctx, FILE * optimizer, const char * binding);
    // Serialize the named mind without changing the selected optimizer or graph.
    // Refuses active replies, uninitialized and quarantined shadows.
    LLAMA_API bool llama_opt_shadow_state_write(struct llama_context * ctx, const struct llama_adapter_lora * shadow,
            FILE * optimizer, const char * binding);
    // Fresh-context allocation only, from the caller's retained native experience. The first
    // labelled ubatch supplies graph topology; no token, label or experience is evaluated or
    // acknowledged. Uses the existing worst-case memory planning view and allocation budget,
    // so capacity refusal is possible even when a smaller live sequence would fit. The initialized
    // shadow must remain attached for graph construction; detach it before state_restore below.
    // The caller owns serialized context/adapter custody and must exclude this fresh context from
    // ordinary learning until validated restoration or teardown, including after preparation
    // refusal. Failed allocation requires teardown; successful allocation requires restore.
    // The optimizer enforces both gates. Nonfresh rejection preserves existing graph ownership.
    // This is not a journal commit or adoption.
    LLAMA_API bool llama_opt_prepare_restore(struct llama_context * ctx, struct llama_batch retained);
    // The labelled batch llama_opt_prepare_restore takes (tokens, positions, one sequence, logits, labels), allocated for
    // n_tokens and freed by its pair: the opt path's own allocator, since the general llama_batch_init is deprecated.
    LLAMA_API struct llama_batch llama_opt_batch_init(int32_t n_tokens);
    LLAMA_API void               llama_opt_batch_free(struct llama_batch batch);
    LLAMA_API bool llama_opt_state_restore(struct llama_context * ctx, struct llama_adapter_lora * shadow,
            FILE * weights, FILE * optimizer, const char * binding);


    // Ask llama_opt_epoch to return at the next data item (one training window): thread-safe,
    // callable while an epoch runs on another thread. The flag stays set until cleared with
    // stop = false, so every later epoch on this context returns at once as well.
    LLAMA_API void llama_opt_stop(struct llama_context * lctx, bool stop);

    // Called before each training and evaluation window, including the first.
    // May wait to yield compute without releasing the context or optimizer state.
    // Return false to request a persistent stop (see llama_opt_stop). A blocking callback
    // must arrange its own wakeup on cancellation. Set only while no epoch is running.
    typedef bool (*llama_opt_step_callback)(bool train, void * user_data);
    LLAMA_API void llama_opt_set_step_callback(
            struct llama_context * lctx, llama_opt_step_callback callback, void * user_data);

    // True when an epoch stopped because its training graph could not be allocated (device
    // memory): nothing was evaluated past that point. Cleared by llama_opt_init.
    LLAMA_API bool llama_opt_failed(struct llama_context * lctx);

    // Why the epoch's graph was refused, in words for a person ("" when it was the memory gate or
    // nothing refused): e.g. a node the device backend cannot run. Valid until llama_free.
    LLAMA_API const char * llama_opt_failure(struct llama_context * lctx);

    // Cap, in bytes, what training may add on each GPU device (0 = the device's own free
    // figure). Set before llama_opt_init. See ggml_opt_set_alloc_budget.
    LLAMA_API void llama_opt_set_memory_budget(struct llama_context * lctx, size_t bytes);

    // The largest training graph measured so far on a GPU device, in bytes (0 before the first
    // batch): the footprint a run of this shape needs, from the run's own allocation preflight.
    LLAMA_API size_t llama_opt_graph_bytes(struct llama_context * lctx);
    // The optimizer steps `shadow` has committed on this context (its own optimizer's count, kept
    // across other minds' switches): 0 when it has no optimizer here. Read on the context owner
    // between steps; a snapshot taken then holds exactly that many steps of learning.
    LLAMA_API int64_t llama_opt_shadow_steps(const struct llama_context * lctx, const struct llama_adapter_lora * shadow);
    // A quarantined shadow may have partial writes not represented by committed steps.
    LLAMA_API bool llama_opt_shadow_quarantined(const struct llama_adapter_lora * shadow);
    // Exact current optimizer-owned buffer bytes, per shadow and device. Excludes adapter
    // weights, model/KV, and the serving scheduler (reported by existing memory breakdown).
    // Call only on the context owner between decode/learning chunks.
    typedef void (*llama_opt_memory_callback)(const struct llama_adapter_lora * shadow,
            const char * device, const char * buffer_type, const char * kind,
            size_t bytes, bool host, void * user_data);
    LLAMA_API void llama_opt_visit_memory(const struct llama_context * ctx,
            llama_opt_memory_callback callback, void * user_data);
    // Dry preflight of the selected shadow's real labelled graph at this context's
    // served window and ubatch. Requires opt_init and no active reply; serialize with
    // decode. Allocates metadata only, never evaluates or changes optimizer/KV data.
    // Reports *_required static/host/workspace and shared_compute_held by buffer type.
    // Measurement is not a lease: admission must revalidate before actual allocation.
    // Select only in disposable metadata: preserve serving scheduler buffers and optimizer state.
    LLAMA_API bool llama_opt_measure_shadow(struct llama_context * ctx, struct llama_opt_params params,
            llama_opt_memory_callback callback, void * user_data);
    // One whole-reply optimizer graph, yielded by graph nodes, never token batches.
    // Measures the commit graph only: accumulation-only callers use the general
    // preflight above. Rows describe the actual example, not a context/window limit:
    // reply_rows are the rows it trains, lesson_rows the whole lesson its attention reads
    // (context and reply), so attention is priced at the lesson, never the served window.
    // Execution remeasures its geometry and re-admits growth before mutation.
    LLAMA_API bool llama_opt_measure_shadow_graph(struct llama_context * ctx, struct llama_opt_params params,
            uint32_t reply_rows, uint32_t lesson_rows, llama_opt_memory_callback callback, void * user_data);
    LLAMA_API bool llama_opt_measure_memory(struct llama_context * ctx,
            llama_opt_memory_callback callback, void * user_data);


    // The bytes this context's memory holds on non-host (GPU) buffers: the K/V cache for the whole
    // window, and any recurrent state; not the model's weights, which it shares, nor its compute
    // buffers, which a training graph is allocated into (llama_opt_graph_bytes covers those).
    // What a training run adds on the device beyond its graph.
    LLAMA_API size_t llama_opt_context_device_bytes(struct llama_context * lctx);

    // Cap, in bytes, the HOST memory the exact walk keeps per training window (0 = no cap): the
    // gradient accumulated on every cached K/V position of every attention layer, and a recurrent
    // model's state snapshot at every chunk boundary. A window over the cap refuses the run by
    // name before anything is decoded (llama_opt_failure). Set before llama_opt_epoch.
    LLAMA_API void llama_opt_set_walk_host_budget(struct llama_context * lctx, size_t bytes);

    // A mind's routing as she lived it (Continuum; llama-lived-routing.h). On a mixture-of-experts base
    // with capture on, serving records each row's chosen experts per sequence, position and layer; a
    // live lesson (llama_opt_learn_begin) replays its span's, and on a mixture-of-experts base is
    // refused while capture is off. Off always succeeds.
    enum llama_routing_capture {
        LLAMA_ROUTING_CAPTURE_RECORDING    = 0, // on: serving records, lessons replay
        LLAMA_ROUTING_CAPTURE_NO_EXPERTS   = 1, // a dense base: nothing to record, and lessons need none
        LLAMA_ROUTING_CAPTURE_TOO_MANY     = 2, // more experts than a u8 names (256): refused
        LLAMA_ROUTING_CAPTURE_NO_ROOM      = 3, // the capture buffer could not be allocated: refused
        LLAMA_ROUTING_CAPTURE_OFF          = 4, // turned off
    };
    LLAMA_API enum llama_routing_capture llama_set_routing_capture(struct llama_context * ctx, bool on);

    // Import a span's routing into the table and pin it: `ids` holds, for each MoE layer and each
    // position in [pos0, pos0 + n_pos) of sequence `seq`, its n_used chosen experts
    // ([n_layer][n_pos][n_used]). Per row: a row of `seq` alone inside the span replays its experts;
    // every other row in the same ubatch routes as it serves. n_pos 0 clears the pin. Returns false,
    // setting nothing, when the shape is not the model's or an id is not one of its experts.
    LLAMA_API bool llama_set_pinned_experts(struct llama_context * ctx, llama_seq_id seq, int32_t n_layer, int32_t n_used,
            llama_pos pos0, int32_t n_pos, const int32_t * ids);

    // Pin a span from what serving recorded; false, pinning nothing, when a position was never served.
    LLAMA_API bool llama_pin_lived_routing(struct llama_context * ctx, llama_seq_id seq, llama_pos pos0, int32_t n_pos);

    // Keep each mind's decode graph built and allocated across a switch to another (Continuum): up to
    // `n` decode steps of one token per sequence, each keyed by its sequences and adapter set, keep
    // their own scheduler and graph, so a mind returning to the engine reuses its graph instead of
    // rebuilding, re-splitting and re-allocating it. The owner sets n from the minds it keeps
    // resident; 0 (the default) keeps none. Call between decodes.
    LLAMA_API void llama_set_graph_slots(struct llama_context * ctx, size_t n);

    // The compute buffer bytes the kept graphs hold beside the context's own.
    LLAMA_API size_t llama_graph_slots_bytes(const struct llama_context * ctx);

    // Name whom sequence `seq` serves (Continuum): her steps keep their graph in her own slot, so a
    // mind returning to a stream another mind used finds hers, and a change of her shape rebuilds only
    // hers. Name her when she is bound to the sequence; an unnamed sequence is keyed by its id.
    LLAMA_API void llama_set_graph_slot_key(struct llama_context * ctx, llama_seq_id seq, uint64_t key);

    // Give sequence `seq` its own adapter set (Continuum), so one decode serves sequences wearing different
    // adapters: each adapter's delta is added to its own sequences' rows only. Name it when a mind is bound to the
    // sequence, never per step; n_adapters 0 (or every scale 0) is the base model, no adapter. The adapters must be
    // loaded on the context's model. A sequence that names none wears the context's set (llama_set_adapters_lora).
    // Returns 0, -1 for a sequence outside the context or missing adapters, -2 for an adapter not on the model.
    // A token shared by sequences wearing different sets is refused by decode; an adapter freed after a set was
    // named refuses decode until the set is named again.
    LLAMA_API int32_t llama_set_seq_adapters_lora(
            struct llama_context * ctx,
                    llama_seq_id   seq,
     struct llama_adapter_lora ** adapters,
                          size_t   n_adapters,
                     const float * scales);

    // Return sequence `seq` to the context's set: when her mind is released from it.
    LLAMA_API void llama_clear_seq_adapters_lora(struct llama_context * ctx, llama_seq_id seq);

    // The ubatches whose sequences' sets interleaved, so their rows were gathered and written back by index
    // instead of viewed: the fast path's misses, for a probe. Order a batch's sequences by set to avoid them.
    LLAMA_API uint64_t llama_seq_adapters_gathered(const struct llama_context * ctx);

    // Keep each decode's logits readable while the next decode is queued behind it (Continuum;
    // llama-output-ring.h): two output buffers swapped by pointer per decode, and an event per decode,
    // so a caller serving several minds queues mind B's step before reading mind A's. false, leaving
    // it off, when the output device records no events.
    LLAMA_API bool    llama_set_output_ring(struct llama_context * ctx, bool on);

    // The last decode's ticket with the ring on (-1 before any decode, or with it off).
    LLAMA_API int64_t llama_output_ticket(const struct llama_context * ctx);

    // Row j of the outputs decode `ticket` produced, in the order it produced them, once they landed:
    // waits for that decode alone, never for one queued after it. NULL once the ticket is no longer
    // held (the decode after next has begun) or j is past its outputs.
    LLAMA_API float * llama_ticket_logits(struct llama_context * ctx, int64_t ticket, int32_t j);

    // The bytes the lived-routing table holds, for the owner of this context's memory.
    LLAMA_API size_t llama_lived_routing_bytes(const struct llama_context * ctx);

    // Read a span's lived routing ([n_layer][n_pos][n_used], -1 where serving never routed that layer at
    // that position: the last layer runs only a ubatch's outputs): what a sequence paged out carries
    // with it. False when a position was never served.
    LLAMA_API bool llama_get_lived_routing(struct llama_context * ctx, llama_seq_id seq, llama_pos pos0, int32_t n_pos, int32_t * ids);

    // The host microseconds capture has spent so far (queueing copies and writing the table): its price.
    LLAMA_API int64_t llama_lived_routing_host_us(const struct llama_context * ctx);

    // The host bytes the exact walk's largest window so far kept (0 before one ran, or when the
    // walk is not exact): what a run of this shape needs, from the run's own arithmetic.
    LLAMA_API size_t llama_opt_walk_host_bytes(struct llama_context * lctx);

    // The gradient horizon the exact walk's last window trained at, in positions (0 = the whole
    // window): the requested one, or smaller where a chunk's graph did not fit the device.
    LLAMA_API uint32_t llama_opt_walk_horizon(struct llama_context * lctx);

    // LEARN ON A LIVE SEQUENCE (P2): train one reply on `seq` of a serving context, given the
    // context before it exactly as served. The sequence must hold positions [0, n_cached) as served
    // and nothing after them for a recurrent part (restore the served-prefix checkpoint first:
    // a recurrent state cannot be cut back); attention cells past n_cached are dropped. The reply
    // tokens[0..n) decode at positions n_cached.. with labels[i] the target after tokens[i] (-1:
    // none): the trainable adapter applies to labelled rows only, the context is never decoded
    // again, and afterwards the reply is restored under her stable set, so the sequence (every
    // cell, the recurrent state) is what serving left and every other sequence is untouched.
    // A reply within one batch is one exact step; a longer one steps per batch, its gradient
    // stopped at each batch boundary. false: refused or failed by name (llama_opt_failure),
    // with the sequence restored.
    // Resumable form of the same live-sequence owner. The caller retains exclusive custody
    // of the learning sequence and optimizer until DONE/FAILED; other sequences may decode
    // between steps. Each step executes at most one chunk (training OR stable restoration).
    // restore_tokens are the exact original served tail, which may differ from a correction; with n_restore 0 the
    // sequence ends at its served prefix n_cached and its owner prefills what follows under its own adapters.
    // The chunk is a compute quantum, not a context/window limit. result must outlive the reply.
    enum llama_opt_learn_status {
        LLAMA_OPT_LEARN_MORE,
        LLAMA_OPT_LEARN_DONE,
        LLAMA_OPT_LEARN_FAILED,
    };
    LLAMA_API bool llama_opt_learn_begin(
            struct llama_context * ctx, llama_seq_id seq, llama_pos n_cached,
            const llama_token * tokens, const llama_token * labels, int32_t n,
            const llama_token * restore_tokens, int32_t n_restore, ggml_opt_result_t result);
    LLAMA_API enum llama_opt_learn_status llama_opt_learn_step(struct llama_context * ctx);
    // The minimum graph segment: one indivisible node, retaining the whole reply graph.
    LLAMA_API enum llama_opt_learn_status llama_opt_learn_graph_step(struct llama_context * ctx);
    // Continuum (UNIFIED-PAGING.md, "A long reply learns in tiles"): learn the reply through the exact walk in
    // tiles of `tile` rows, one tile per step (its forward with recurrent checkpoints, then its reverse last to
    // first, gradients carried into the earlier tiles' K/V and state, one optimizer update), instead of one graph
    // for the whole reply. Call after begin, before the first step; the optimizer must walk exactly. Steps go
    // through llama_opt_learn_step; restoration follows as for any reply.
    LLAMA_API bool llama_opt_learn_tile(struct llama_context * ctx, uint32_t tile);
    // What the last tiled step did: the rows it decoded (a span tile, a forward tile, the rows its train decodes) and
    // the rows it trained. The lane's measure of one unit's work, and the proof no unit does more than its tile.
    struct llama_opt_learn_unit { uint32_t decoded; uint32_t trained; };
    LLAMA_API struct llama_opt_learn_unit llama_opt_learn_last_unit(const struct llama_context * ctx);
    LLAMA_API bool llama_opt_learn_draining_graph(const struct llama_context * ctx);
    // Stop admitting gradient chunks, but keep custody until step drains the original served
    // tail. Already committed optimizer steps remain committed. Call only between steps.
    // Returns false when no reply is active; repeated drain requests are harmless.
    LLAMA_API bool llama_opt_learn_drain(struct llama_context * ctx);
    // True only while a further gradient chunk remains; restoration never needs a new grant.
    LLAMA_API bool llama_opt_learn_needs_gradient(const struct llama_context * ctx);


    // Continuum (MIND-PARTS §8c): the next labelled rows decoded on this context, in ordinary llama_decode
    // batches beside any other rows (other sequences, unlabelled prefill, decode), are one lesson of n_labels
    // rows for the trainable adapter (llama_opt_init): each labelled ubatch adds its gradient weighted by its
    // share of the lesson, and the ubatch that completes it commits one optimizer step. The gradient stops at
    // each decode's boundary: earlier rows are read from the cache as they are. n_labels 0 cancels an open
    // lesson: its partial gradient is dropped and nothing commits. A labelled ubatch past what the lesson
    // declared fails its decode. false, with llama_opt_failure saying why: no optimizer, a live reply or walk
    // owns it, or a lesson is already open.
    LLAMA_API bool llama_opt_lesson(struct llama_context * ctx, int64_t n_labels);

    LLAMA_API bool llama_opt_learn(
            struct llama_context * lctx,
            llama_seq_id           seq,
            llama_pos              n_cached,
            const llama_token    * tokens,
            const llama_token    * labels,
            int32_t                n,
            ggml_opt_result_t      result);

    LLAMA_API void llama_opt_epoch(
            struct llama_context    * lctx,
            ggml_opt_dataset_t        dataset,
            ggml_opt_result_t         result_train,
            ggml_opt_result_t         result_eval,
            int64_t                   idata_split,
            ggml_opt_epoch_callback   callback_train,
            ggml_opt_epoch_callback   callback_eval);

#ifdef __cplusplus
}
#endif

#endif // LLAMA_H
