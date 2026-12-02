#include "ggml-opt.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-impl.h"
#include "gguf.h"
#include "ggml-opt-backend-check.h" // Continuum: a learning graph refused, named, when no backend runs an op

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cinttypes>
#include <map>
#include <cstring>
#include <functional>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct ggml_opt_dataset {
    struct ggml_context   * ctx    = nullptr;
    ggml_backend_buffer_t   buf    = nullptr;
    struct ggml_tensor    * data   = nullptr;
    struct ggml_tensor    * labels = nullptr;

    int64_t ndata       = -1;
    int64_t ndata_shard = -1;
    size_t  nbs_data    = -1;
    size_t  nbs_labels  = -1;

    std::vector<int64_t> permutation;
};

struct ggml_opt_context {
    // why the last ggml_opt_alloc refused ("" when it did not)
    std::string                refusal;
    // forward nodes named with this prefix are kept; the rest are recomputed (empty = keep all)
    std::string                checkpoint_prefix;
    ggml_backend_sched_t       backend_sched        = nullptr;
    ggml_cgraph              * allocated_graph      = nullptr;
    ggml_cgraph              * allocated_graph_copy = nullptr;
    struct ggml_context      * ctx_static           = nullptr;
    struct ggml_context      * ctx_cpu              = nullptr;
    struct ggml_context      * ctx_compute          = nullptr;
    struct ggml_context      * ctx_copy             = nullptr;
    ggml_backend_buffer_t      buf_static           = nullptr;
    ggml_backend_buffer_t      buf_cpu              = nullptr;
    bool measurement_only = false;
    bool measurement_ready = false;
    bool measurement_backward = false;
    ggml_backend_sched_allocation_callback graph_allocation_callback = nullptr;
    void * graph_allocation_user_data = nullptr;
    ggml_opt_static_allocation_callback static_allocation_callback = nullptr;
    void * static_allocation_user_data = nullptr;
    // Continuum: the caller's block for the static tensors (ggml_opt_set_static_storage); its step count's slot
    ggml_opt_static_storage    static_storage       = nullptr;
    void                     * static_storage_user_data = nullptr;
    int64_t                  * static_steps         = nullptr;
    std::mt19937               rng;
    enum ggml_opt_loss_type    loss_type;
    enum ggml_opt_build_type   build_type;
    enum ggml_opt_build_type   build_type_alloc;

    struct ggml_tensor * inputs  = nullptr;
    struct ggml_tensor * outputs = nullptr;
    struct ggml_tensor * labels  = nullptr;

    struct ggml_tensor * loss     = nullptr;
    struct ggml_tensor * pred     = nullptr;
    struct ggml_tensor * ncorrect = nullptr;

    struct ggml_cgraph * gf      = nullptr;
    struct ggml_cgraph * gb_grad = nullptr;
    struct ggml_cgraph * gb_opt  = nullptr;
    bool static_graphs           = false;
    size_t alloc_budget          = 0; // bytes a graph may add on a non-CPU device; 0 = the device's own free figure
    size_t peak_graph_bytes      = 0; // largest graph measured by the preflight on a non-CPU device
    bool eval_ready              = false;
    bool allocation_pending      = false;
    bool allocation_backward     = false;
    // Accumulators and momenta belong to a PARAMETER (or to the loss), never to a node index: a
    // graph built per step may differ in topology from the first one (the training walk's chunks
    // with and without a prefix, its reverse pass with GRAD leaves and a surrogate term), and an
    // index would bind one tensor's accumulator to whatever node took that index. grad_accs is
    // the current graph's view of them, rebuilt by every ggml_opt_build.
    std::unordered_map<const struct ggml_tensor *, struct ggml_tensor *> param_grad_acc;
    std::unordered_map<const struct ggml_tensor *, struct ggml_tensor *> param_m;
    std::unordered_map<const struct ggml_tensor *, struct ggml_tensor *> param_v;
    std::unordered_set<const struct ggml_tensor *> checkpoint_parameters;
    struct ggml_tensor * loss_grad_acc = nullptr;
    bool accumulators_created          = false;

    // ggml_opt_set_next_step: a caller-driven period, for the next graph only
    bool                 next_manual     = false;
    bool                 next_period_end = false;
    float                next_loss_scale = 1.0f;
    struct ggml_tensor * next_extra_loss = nullptr;
    bool                 period_fresh    = true; // the next backward starts a period (zeroed gradients)
    bool                 checkpoint_ready = false;
    bool                 evaluation_attempted = false;
    bool                 restore_pending = false;
    bool                 restore_preparation_failed = false;
    bool                 checkpoint_trusted = true;
    // the gradients of the evaluated graph's GRAD leaves, readable until the next alloc
    std::unordered_map<const struct ggml_tensor *, struct ggml_tensor *> leaf_grads;
    // ggml_opt_accumulate_grad: GRAD nodes whose gradient adds into a caller's tensor, for the
    // graph prepared last (ggml_opt_prepare_alloc clears them)
    std::unordered_map<const struct ggml_tensor *, struct ggml_tensor *> next_grad_accs;
    std::vector<struct ggml_tensor *> grad_accs;
    // a weighted cross-entropy for the next graph, and that graph's weights (one per label row)
    bool                 next_label_weights = false;
    struct ggml_tensor * label_weights      = nullptr;
    // ggml_opt_prepare_alloc_head: the outputs' row slices, in row order (empty: one outputs)
    std::vector<struct ggml_tensor *> output_slices;

    int64_t iter               = 1;
    int32_t opt_period         = 1;
    int32_t opt_i              = 0;
    bool    loss_per_datapoint = false;

    ggml_opt_get_optimizer_params get_opt_pars    = nullptr;
    void *                        get_opt_pars_ud = nullptr;
    struct ggml_tensor *          opt_step_params = nullptr; // Stores output of get_opt_pars.

    enum ggml_opt_optimizer_type optimizer = GGML_OPT_OPTIMIZER_TYPE_ADAMW;
};

struct ggml_opt_result {
    int64_t              ndata    = 0;
    std::vector<float>   loss;
    // rows behind each entry of `loss`: batches may differ in size (a training window with
    // outputs only at its labelled positions), so a per-datapoint mean is weighted by them
    std::vector<int64_t> ndata_batch;
    std::vector<int32_t> pred;
    int64_t              ncorrect = 0;

    int64_t opt_period         = -1;
    bool    loss_per_datapoint = false;
};

// ====== Dataset ======

ggml_opt_dataset_t ggml_opt_dataset_init(
        enum ggml_type type_data,
        enum ggml_type type_label,
        int64_t        ne_datapoint,
        int64_t        ne_label,
        int64_t        ndata,
        int64_t        ndata_shard) {
    GGML_ASSERT(ne_datapoint >  0);
    GGML_ASSERT(ne_label     >= 0);
    GGML_ASSERT(ndata        >  0);
    GGML_ASSERT(ndata_shard  >  0);

    ggml_opt_dataset_t result = new ggml_opt_dataset;
    result->ndata       = ndata;
    result->ndata_shard = ndata_shard;

    {
        struct ggml_init_params params = {
            /*.mem_size   =*/ 2*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        result->ctx = ggml_init(params);
    }

    result->data = ggml_new_tensor_2d(result->ctx, type_data, ne_datapoint, ndata);
    result->nbs_data = ggml_nbytes(result->data) * ndata_shard/ndata;

    if (ne_label > 0) {
        result->labels = ggml_new_tensor_2d(result->ctx, type_label, ne_label, ndata);
        result->nbs_labels = ggml_nbytes(result->labels) * ndata_shard/ndata;
    } else {
        result->labels = nullptr;
        result->nbs_labels = 0;
    }

    result->buf = ggml_backend_alloc_ctx_tensors_from_buft(result->ctx, ggml_backend_cpu_buffer_type());

    const int64_t nshards = ndata/ndata_shard;
    result->permutation.resize(nshards);
    for (int64_t i = 0; i < nshards; ++i) {
        result->permutation[i] = i;
    }
    return result;
}

void ggml_opt_dataset_free(ggml_opt_dataset_t dataset) {
    ggml_backend_buffer_free(dataset->buf);
    ggml_free(dataset->ctx);
    delete dataset;
}

int64_t ggml_opt_dataset_ndata(ggml_opt_dataset_t dataset) {
    return dataset->ndata;
}

struct ggml_tensor * ggml_opt_dataset_data(ggml_opt_dataset_t dataset) {
    return dataset->data;
}

struct ggml_tensor * ggml_opt_dataset_labels(ggml_opt_dataset_t dataset) {
    return dataset->labels;
}

void ggml_opt_dataset_shuffle(ggml_opt_context_t opt_ctx, ggml_opt_dataset_t dataset, int64_t idata) {
    GGML_ASSERT(idata <= dataset->ndata);

    if (idata < 0) {
        std::shuffle(dataset->permutation.begin(), dataset->permutation.end(), opt_ctx->rng);
        return;
    }

    GGML_ASSERT(idata % dataset->ndata_shard == 0);
    const int64_t ishard_max = idata / dataset->ndata_shard;
    std::shuffle(dataset->permutation.begin(), dataset->permutation.begin() + ishard_max, opt_ctx->rng);
}

void ggml_opt_dataset_get_batch(ggml_opt_dataset_t dataset, struct ggml_tensor * data_batch, struct ggml_tensor * labels_batch, int64_t ibatch) {
    GGML_ASSERT(   data_batch && ggml_is_contiguous(data_batch));
    GGML_ASSERT(!labels_batch || ggml_is_contiguous(labels_batch));
    GGML_ASSERT((labels_batch == nullptr) == (dataset->labels == nullptr));
    GGML_ASSERT(                   data_batch->type == dataset->data->type);
    GGML_ASSERT(!labels_batch || labels_batch->type == dataset->labels->type);

    const size_t nb_data_batch = ggml_nbytes(data_batch);
    GGML_ASSERT(nb_data_batch % dataset->nbs_data == 0);
    const int64_t shards_per_batch = nb_data_batch / dataset->nbs_data;

    if (labels_batch) {
        const size_t nb_labels_batch = ggml_nbytes(labels_batch);
        GGML_ASSERT(nb_labels_batch == shards_per_batch*dataset->nbs_labels);
    }

    GGML_ASSERT((ibatch + 1)*shards_per_batch <= int64_t(dataset->permutation.size()));

    for (int64_t ishard_batch = 0; ishard_batch < shards_per_batch; ++ishard_batch) {
        const int64_t ishard = dataset->permutation[ibatch*shards_per_batch + ishard_batch];

        const char * ptr_data = (const char *) dataset->data->data + ishard*dataset->nbs_data;
        ggml_backend_tensor_set(data_batch, ptr_data, ishard_batch*dataset->nbs_data, dataset->nbs_data);

        if (!labels_batch) {
            continue;
        }

        const char * ptr_labels = (const char *) dataset->labels->data + ishard*dataset->nbs_labels;
        ggml_backend_tensor_set(labels_batch, ptr_labels, ishard_batch*dataset->nbs_labels, dataset->nbs_labels);
    }
}

void ggml_opt_dataset_get_batch_host(ggml_opt_dataset_t dataset, void * data_batch, size_t nb_data_batch, void * labels_batch, int64_t ibatch) {
    GGML_ASSERT((labels_batch == nullptr) == (dataset->labels == nullptr));
    GGML_ASSERT(nb_data_batch % dataset->nbs_data == 0);

    const int64_t shards_per_batch = nb_data_batch / dataset->nbs_data;

    GGML_ASSERT((ibatch + 1)*shards_per_batch <= int64_t(dataset->permutation.size()));

    for (int64_t ishard_batch = 0; ishard_batch < shards_per_batch; ++ishard_batch) {
        const int64_t ishard = dataset->permutation[ibatch*shards_per_batch + ishard_batch];

        const char * ptr_data       = (const char *) dataset->data->data + ishard      *dataset->nbs_data;
        char       * ptr_data_batch = (char       *) data_batch          + ishard_batch*dataset->nbs_data;
        memcpy(ptr_data_batch, ptr_data, dataset->nbs_data);

        if (!labels_batch) {
            continue;
        }

        const char * ptr_labels       = (const char *) dataset->labels->data + ishard      *dataset->nbs_labels;
        char       * ptr_labels_batch = (char       *) labels_batch          + ishard_batch*dataset->nbs_labels;
        memcpy(ptr_labels_batch, ptr_labels, dataset->nbs_labels);
    }
}

// ====== Model / Context ======

struct ggml_opt_optimizer_params ggml_opt_get_default_optimizer_params(void * userdata) {
    GGML_UNUSED(userdata);

    ggml_opt_optimizer_params result;

    result.adamw.alpha = 0.001f;
    result.adamw.beta1 = 0.9f;
    result.adamw.beta2 = 0.999f;
    result.adamw.eps   = 1e-8f;
    result.adamw.wd    = 0.0f;

    result.sgd.alpha   = 1e-3f;
    result.sgd.wd      = 0.0f;

    return result;
}


struct ggml_opt_optimizer_params ggml_opt_get_constant_optimizer_params(void * userdata) {
    return *((struct ggml_opt_optimizer_params *) userdata);
}

struct ggml_opt_params ggml_opt_default_params(
        ggml_backend_sched_t      backend_sched,
        enum ggml_opt_loss_type   loss_type) {
    return {
        /*backend_sched   =*/ backend_sched,
        /*ctx_compute     =*/ nullptr,
        /*inputs          =*/ nullptr,
        /*logits          =*/ nullptr,
        /*loss_type       =*/ loss_type,
        /*build_type      =*/ GGML_OPT_BUILD_TYPE_OPT,
        /*opt_period      =*/ 1,
        /*get_opt_pars    =*/ ggml_opt_get_default_optimizer_params,
        /*get_opt_pars_ud =*/ nullptr,
        /*optimizer       =*/ GGML_OPT_OPTIMIZER_TYPE_ADAMW,
        /*checkpoint_prefix =*/ nullptr,
    };
}

// Gradient checkpointing, ported from ggml's former ggml_build_backward_gradient_checkpointing
// (llama.cpp #2632, removed with the optimizer rewrite) onto the current graph layout, where
// gradients live on the cgraph by hash slot. The backward nodes of g (nodes [n_fwd, n_nodes))
// stop reading forward intermediates: each one is replaced by a recompute clone rooted at the
// nearest checkpoint, and the clones are placed just before their first consumer. The forward
// originals are then dead after their forward use, so the allocator reuses their memory.
static ggml_tensor * ggml_opt_view_root(ggml_tensor * t) {
    while (t != nullptr && t->view_src != nullptr) {
        t = t->view_src;
    }
    return t;
}

// A CPY whose destination is its own result (ggml_cast) writes no other tensor: it is a pure
// conversion, recomputed like any op. A CPY into another tensor (a cache write) is a side effect.
static bool ggml_opt_is_cast(const ggml_tensor * node) {
    return node->op == GGML_OP_CPY && node->src[1] == node;
}

static ggml_tensor * ggml_opt_recompute_node(
        ggml_context * ctx, const std::unordered_set<ggml_tensor *> & forward,
        const std::unordered_set<ggml_tensor *> & keep, std::unordered_map<ggml_tensor *, ggml_tensor *> & clones,
        ggml_tensor * node) {
    if (node == nullptr || !forward.count(node) || keep.count(node)) {
        return node;
    }
    // keep is also every node that READS a buffer the forward pass writes in place (a recurrent
    // state, a cache): recomputed after that write it would read the advanced value, not the
    // one the original read (measured on a qwen35 delta-net: losses diverged until this)
    if (node->flags & (GGML_TENSOR_FLAG_PARAM | GGML_TENSOR_FLAG_INPUT)) {
        return node;
    }
    // an in-place write into a buffer the forward did not compute (a cache, a state) is a side
    // effect: a clone would apply it a second time to the live buffer (Cormac's review of #5057)
    const bool view_op = node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE ||
                         node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE;
    if (node->view_src != nullptr && !view_op && !forward.count(ggml_opt_view_root(node))) {
        return node;
    }
    switch (node->op) {
        case GGML_OP_NONE:
        case GGML_OP_SET_ROWS:
            return node;
        case GGML_OP_CPY:      // a write into another tensor (a cache): side effect, never repeated
            if (!ggml_opt_is_cast(node)) {
                return node;
            }
            break;
        default:
            break;
    }
    if (auto it = clones.find(node); it != clones.end()) {
        return it->second;
    }
    ggml_tensor * clone = ggml_new_tensor(ctx, node->type, GGML_MAX_DIMS, node->ne);
    clone->op    = node->op;
    clone->flags = node->flags & ~(GGML_TENSOR_FLAG_OUTPUT | GGML_TENSOR_FLAG_LOSS);
    memcpy(clone->op_params, node->op_params, sizeof(node->op_params));
    for (int k = 0; k < GGML_MAX_DIMS; ++k) {
        clone->nb[k] = node->nb[k];
    }
    clones[node] = clone; // before recursing: a graph is acyclic, this only memoises
    for (int k = 0; k < GGML_MAX_SRC; ++k) {
        clone->src[k] = ggml_opt_recompute_node(ctx, forward, keep, clones, node->src[k]);
    }
    if (node->view_src != nullptr) {
        // a view of the recomputed source, not of the original (which is freed)
        clone->view_src  = ggml_opt_recompute_node(ctx, forward, keep, clones, node->view_src);
        clone->view_offs = node->view_offs;
    }
    ggml_format_name(clone, "%s (recompute)", ggml_get_name(node));
    return clone;
}

static void ggml_opt_checkpoint(ggml_context * ctx, ggml_cgraph * g, int n_fwd, const char * prefix) {
    std::unordered_set<ggml_tensor *> forward;
    std::unordered_set<ggml_tensor *> keep;
    // roots of the buffers the forward pass writes in place, each with its last write's position
    std::unordered_map<ggml_tensor *, int> mutated;
    const size_t plen = strlen(prefix);
    for (int i = 0; i < n_fwd; ++i) {
        ggml_tensor * node = g->nodes[i];
        forward.insert(node);
        // A write in place: a copy into another tensor, or any computing op that is a view of
        // its source (an in-place op: ggml_*_inplace writes its result over src). A recompute
        // clone reading such a buffer, or writing into a shared clone, would see a different
        // value than the original did (Metal, 2026-10-06: a deterministic qwen35 run moved by
        // 6.8e-4 with recompute on until in-place ops counted here).
        const bool view_op = node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE ||
                             node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE;
        if ((node->op == GGML_OP_CPY && !ggml_opt_is_cast(node)) || node->op == GGML_OP_SET_ROWS || (node->view_src != nullptr && !view_op)) {
            mutated[ggml_opt_view_root(node)] = i;
        }
    }
    // A clone runs after the whole forward pass, so it sees a mutated buffer as the forward left
    // it: the same value the original read unless the buffer is written AFTER the original. A read
    // of a buffer whose writes all precede it (a layer's cache read after its own chunk's write) is
    // recomputed like any other node; keeping it held a window-sized cast of the cache per layer
    // from the forward to the backward (the M5, qwen3.5-4b, q8_0 cache, window 32768: 16 x 64 MiB).
    auto written_after = [&](ggml_tensor * t, int i) {
        const auto it = mutated.find(ggml_opt_view_root(t));
        return it != mutated.end() && it->second > i;
    };
    for (int i = 0; i < n_fwd; ++i) {
        ggml_tensor * node = g->nodes[i];
        bool reads_mutated = false;
        for (int k = 0; k < GGML_MAX_SRC && !reads_mutated; ++k) {
            reads_mutated = node->src[k] != nullptr && written_after(node->src[k], i);
        }
        if (strncmp(ggml_get_name(node), prefix, plen) == 0 || (node->flags & GGML_TENSOR_FLAG_LOSS) ||
                (node->flags & GGML_TENSOR_FLAG_OUTPUT) || reads_mutated ||
                (node->view_src != nullptr && written_after(node, i))) {
            keep.insert(node);
        }
    }
    if (keep.empty()) {
        return; // no checkpoint named: nothing to rewrite
    }
    std::unordered_map<ggml_tensor *, ggml_tensor *> clones;
    std::vector<ggml_tensor *> backward(g->nodes + n_fwd, g->nodes + g->n_nodes);
    for (ggml_tensor * node : backward) {
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            node->src[k] = ggml_opt_recompute_node(ctx, forward, keep, clones, node->src[k]);
        }
        if (node->view_src != nullptr) {
            node->view_src = ggml_opt_recompute_node(ctx, forward, keep, clones, node->view_src);
        }
    }
    if (clones.empty()) {
        return;
    }
    // re-order: forward nodes as they were, then each backward node after the clones it needs
    std::vector<ggml_tensor *> order(g->nodes, g->nodes + n_fwd);
    std::unordered_set<ggml_tensor *> placed;
    std::unordered_set<ggml_tensor *> is_clone;
    for (auto & kv : clones) {
        is_clone.insert(kv.second);
    }
    std::function<void(ggml_tensor *)> place = [&](ggml_tensor * t) {
        if (t == nullptr || !is_clone.count(t) || placed.count(t)) {
            return;
        }
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            if (t->src[k] != t) { // a cast is its own destination
                place(t->src[k]);
            }
        }
        place(t->view_src);
        placed.insert(t);
        order.push_back(t);
        ggml_hash_insert(&g->visited_hash_set, t);
    };
    for (ggml_tensor * node : backward) {
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            place(node->src[k]);
        }
        place(node->view_src);
        order.push_back(node);
    }
    GGML_ASSERT((int) order.size() <= g->size && "recompute clones overflow the graph: raise the training node budget");
    std::copy(order.begin(), order.end(), g->nodes);
    g->n_nodes = (int) order.size();
    ggml_graph_update_use_counts(g);
}

static ggml_tensor * map_tensor(std::map<ggml_tensor *, ggml_tensor *> & tensor_map, ggml_context * ctx, ggml_tensor * tensor) {
    if (!tensor) {
        return nullptr;
    }

    if (tensor_map.find(tensor) != tensor_map.end()) {
        return tensor_map[tensor];
    }

    ggml_tensor * new_tensor = ggml_dup_tensor(ctx, tensor);
    tensor_map[tensor] = new_tensor;

    new_tensor->op = tensor->op;
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        new_tensor->nb[i] = tensor->nb[i];
    }
    new_tensor->flags = tensor->flags;
    memcpy(new_tensor->op_params, tensor->op_params, sizeof(tensor->op_params));
    strcpy(new_tensor->name, tensor->name);
    new_tensor->data = tensor->data;
    new_tensor->buffer = tensor->buffer;
    new_tensor->extra = tensor->extra;
    new_tensor->view_offs = tensor->view_offs;
    new_tensor->view_src = map_tensor(tensor_map, ctx, tensor->view_src);
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        new_tensor->src[i] = map_tensor(tensor_map, ctx, tensor->src[i]);
    }

    return new_tensor;
}

static ggml_cgraph * dup_graph(ggml_context * ctx, ggml_cgraph * src) {
    std::map<ggml_tensor *, ggml_tensor *> tensor_map;

    ggml_cgraph * dst = ggml_new_graph_custom(ctx, src->size, /*grads =*/ true);

    for (int i = 0; i < src->n_leafs; i++) {
        ggml_build_forward_expand(dst, map_tensor(tensor_map, ctx, src->leafs[i]));
    }
    GGML_ASSERT(dst->n_leafs == src->n_leafs);
    for (int i = 0; i < src->n_nodes; i++) {
        ggml_build_forward_expand(dst, map_tensor(tensor_map, ctx, src->nodes[i]));
    }
    GGML_ASSERT(dst->n_nodes == src->n_nodes);
    for (int i = 0; i < src->n_nodes; ++i) {
        const size_t igrad_src = ggml_hash_find(&src->visited_hash_set, src->nodes[i]);
        const size_t igrad_dst = ggml_hash_find(&dst->visited_hash_set, dst->nodes[i]);

        GGML_ASSERT(igrad_src != GGML_HASHSET_FULL);
        GGML_ASSERT(ggml_bitset_get(src->visited_hash_set.used, igrad_src));
        GGML_ASSERT(igrad_dst != GGML_HASHSET_FULL);
        GGML_ASSERT(ggml_bitset_get(dst->visited_hash_set.used, igrad_dst));

        dst->grads[igrad_dst]     = src->grads[igrad_src];
        dst->grad_accs[igrad_dst] = src->grad_accs[igrad_src];
    }

    return dst;
}

// the outputs' rows: every slice's when sliced
static int64_t ggml_opt_output_rows(ggml_opt_context_t opt_ctx) {
    if (opt_ctx->output_slices.empty()) {
        return opt_ctx->outputs->ne[1];
    }
    int64_t n = 0;
    for (const ggml_tensor * out : opt_ctx->output_slices) {
        n += out->ne[1];
    }
    return n;
}

// false (with refusal set) when the loss's gradient cannot pass through the graph
static bool ggml_opt_static_allocation_allowed(ggml_opt_context_t opt_ctx, ggml_context * ctx,
        ggml_backend_buffer_type_t buft, const char * kind) {
    if (!opt_ctx->static_allocation_callback) { return true; }
    const size_t bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, buft);
    if (opt_ctx->static_allocation_callback(buft, kind, bytes, opt_ctx->static_allocation_user_data)) { return true; }
    opt_ctx->refusal = std::string("optimizer residency not admitted: ") + kind;
    return false;
}

// The static tensors' one allocation (gradient accumulators, AdamW moments): in the caller's block when it gives one
// (ggml_opt_set_static_storage, MIND-PARTS §8c point 3), else a buffer of the backend's own. `reset` is zeroed only
// when the memory is fresh: a restored block keeps its moments and its step count.
// one tensor into a layout fingerprint: memory written for one layout is never read as another, even of equal size
static uint64_t ggml_opt_layout_mix(uint64_t hash, const ggml_tensor * t) {
    auto mix = [&](const void * bytes, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            hash = (hash ^ static_cast<const uint8_t *>(bytes)[i]) * 1099511628211ull;
        }
    };
    mix(t->name, strnlen(t->name, GGML_MAX_NAME));
    mix(&t->type, sizeof(t->type));
    mix(t->ne, sizeof(t->ne));
    return hash;
}

static bool ggml_opt_alloc_static(ggml_opt_context_t opt_ctx, ggml_cgraph * reset) {
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(ggml_backend_sched_get_backend(opt_ctx->backend_sched, 0));
    // where the trained parameters live: a step updates m and v in place beside them, and a step the scheduler ran on
    // another device's copy of them loses that update (her adapter on the host while the first backend is a GPU: the
    // optimizer's own buffer on that GPU trained at cosine 0.942 against moments kept beside the adapter, the M5,
    // 2026-11-30, WALK_LESSON_ONLY -ngl 0)
    for (const auto & [param, m] : opt_ctx->param_m) {
        if (param->buffer != nullptr) {
            buft = ggml_backend_buffer_get_type(param->buffer);
        }
        break; // every parameter of one shadow lives in one buffer type
    }
    if (!opt_ctx->static_storage) {
        if (!ggml_opt_static_allocation_allowed(opt_ctx, opt_ctx->ctx_static, buft, "optimizer_static")) { return false; }
        opt_ctx->buf_static = ggml_backend_alloc_ctx_tensors_from_buft(opt_ctx->ctx_static, buft);
        ggml_graph_reset(reset);
        return true;
    }
    // every static tensor at the buffer type's alignment, in creation order: the same params lay a block out the same
    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    size_t bytes = 0;
    uint64_t layout = 14695981039346656037ull; // FNV-1a over each tensor's name, type and shape, in creation order
    for (ggml_tensor * t = ggml_get_first_tensor(opt_ctx->ctx_static); t != nullptr; t = ggml_get_next_tensor(opt_ctx->ctx_static, t)) {
        if (t->data == nullptr && t->view_src == nullptr) {
            bytes += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), alignment);
            layout = ggml_opt_layout_mix(layout, t);
        }
    }
    ggml_opt_static_block block = { nullptr, nullptr, false };
    if (bytes == 0 || !opt_ctx->static_storage(bytes, layout, buft, &block, opt_ctx->static_storage_user_data) ||
            block.buffer == nullptr || block.steps == nullptr || ggml_backend_buffer_get_size(block.buffer) < bytes) {
        if (block.buffer != nullptr) {
            ggml_backend_buffer_free(block.buffer);
        }
        opt_ctx->refusal = "the optimizer's block was not given at the size asked";
        return false;
    }
    ggml_tallocr talloc = ggml_tallocr_new(block.buffer);
    for (ggml_tensor * t = ggml_get_first_tensor(opt_ctx->ctx_static); t != nullptr; t = ggml_get_next_tensor(opt_ctx->ctx_static, t)) {
        if (t->data == nullptr && t->view_src == nullptr && ggml_tallocr_alloc(&talloc, t) != GGML_STATUS_SUCCESS) {
            ggml_backend_buffer_free(block.buffer);
            opt_ctx->refusal = "the optimizer's block could not hold its tensors";
            return false;
        }
    }
    opt_ctx->buf_static   = block.buffer;
    opt_ctx->static_steps = block.steps;
    GGML_LOG_INFO("%s: optimizer static state in the caller's block: %zu bytes as %s, %s\n", __func__, bytes,
        ggml_backend_buft_name(buft), block.restored ? "restored" : "fresh");
    if (block.restored) {
        opt_ctx->iter = *block.steps + 1; // iter counts from 1 (ggml_opt_committed_steps)
    } else {
        ggml_graph_reset(reset);
        *block.steps = 0;
    }
    return true;
}

static bool ggml_opt_build(ggml_opt_context_t opt_ctx, bool allocate = true) {
    GGML_ASSERT(opt_ctx->ctx_compute && "no compute context set, either use static graphs or set one with ggml_opt_prepare_alloc");
    GGML_ASSERT((!opt_ctx->static_graphs || opt_ctx->inputs->data) && "when using static graphs the inputs must be allocated statically");

    const enum ggml_opt_optimizer_type optimizer = opt_ctx->optimizer;

    const bool accumulate = opt_ctx->build_type_alloc >= GGML_OPT_BUILD_TYPE_GRAD &&
        !(opt_ctx->static_graphs && opt_ctx->build_type_alloc == GGML_OPT_BUILD_TYPE_OPT && opt_ctx->opt_period == 1);

    const bool need_momenta = opt_ctx->build_type_alloc == GGML_OPT_BUILD_TYPE_OPT &&
        opt_ctx->optimizer == GGML_OPT_OPTIMIZER_TYPE_ADAMW;

    ggml_set_input(opt_ctx->inputs);
    if (opt_ctx->output_slices.empty()) {
        ggml_set_output(opt_ctx->outputs);
    }

    int n_param = 0;
    for (int i = 0; i < opt_ctx->gf->n_nodes; ++i) {
        const struct ggml_tensor * node = opt_ctx->gf->nodes[i];
        if (node->flags & GGML_TENSOR_FLAG_PARAM) {
            n_param++;
        }
        GGML_ASSERT(!(node->flags & GGML_TENSOR_FLAG_LOSS) && "support for extra loss terms not implemented");
    }

    if (!opt_ctx->ctx_static) {
        // The static context is used for:
        //   - gradients (1 per loss, 1 tensor per param if using gradient accumulation)
        //   - optimizer momenta (2 tensors per param)
        //   - labels (if using static graphs)
        //   - loss (if using static graphs, up to 5 tensors)
        //   - pred (if using static graphs)
        //   - ncorrect (if using static graphs, 2 tensors).
        constexpr size_t n_loss = 1;
        const size_t tensors_per_param = (accumulate ? 1 : 0) + (need_momenta ? 2 : 0);
        const size_t tensors_const = opt_ctx->static_graphs ? 9 : 0;
        const size_t size_meta = (n_loss + tensors_per_param*n_param + tensors_const) * ggml_tensor_overhead();
        struct ggml_init_params params = {
            /*.mem_size   =*/ size_meta,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        opt_ctx->ctx_static = ggml_init(params);
    }
    GGML_ASSERT(opt_ctx->build_type <= opt_ctx->build_type_alloc);

    {
        // The cpu context is allocated statically if using static graphs, dynamically otherwise.
        // It is used for:
        //   - optimizer parameters (1 shared for all optimizer invocations)
        const size_t size_meta = 1 * ggml_tensor_overhead();
        struct ggml_init_params params = {
            /*.mem_size   =*/ size_meta,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_free(opt_ctx->ctx_cpu);
        opt_ctx->ctx_cpu = ggml_init(params);

        ggml_backend_buffer_free(opt_ctx->buf_cpu);
        opt_ctx->buf_cpu = nullptr;
    }

    struct ggml_context * ctx_results = opt_ctx->static_graphs ? opt_ctx->ctx_static : opt_ctx->ctx_compute;

    switch (opt_ctx->loss_type) {
        case GGML_OPT_LOSS_TYPE_MEAN: {
            opt_ctx->loss = ggml_sum(ctx_results, opt_ctx->outputs);
            ggml_set_name(opt_ctx->loss, "loss_sum");
            const float scale = 1.0f / (opt_ctx->opt_period * ggml_nelements(opt_ctx->outputs));
            opt_ctx->loss = ggml_scale(ctx_results, opt_ctx->loss, scale);
            ggml_set_name(opt_ctx->loss, "loss_mean");
            opt_ctx->loss_per_datapoint = true;
            break;
        }
        case GGML_OPT_LOSS_TYPE_SUM: {
            opt_ctx->loss = ggml_sum(ctx_results, opt_ctx->outputs);
            ggml_set_name(opt_ctx->loss, "loss_sum");
            opt_ctx->loss_per_datapoint = false;
            break;
        }
        case GGML_OPT_LOSS_TYPE_CROSS_ENTROPY:
        case GGML_OPT_LOSS_TYPE_CROSS_ENTROPY_TARGETS: {
            opt_ctx->labels = opt_ctx->loss_type == GGML_OPT_LOSS_TYPE_CROSS_ENTROPY_TARGETS
                ? ggml_new_tensor_1d(ctx_results, GGML_TYPE_I32, ggml_opt_output_rows(opt_ctx))
                : ggml_dup_tensor(ctx_results, opt_ctx->outputs);
            ggml_set_input(opt_ctx->labels);
            ggml_set_name(opt_ctx->labels, "labels");
            opt_ctx->label_weights = nullptr;
            if (opt_ctx->next_label_weights) {
                GGML_ASSERT(opt_ctx->loss_type == GGML_OPT_LOSS_TYPE_CROSS_ENTROPY_TARGETS && "a weight per row needs one target index per row");
                opt_ctx->label_weights = ggml_new_tensor_1d(ctx_results, GGML_TYPE_F32, opt_ctx->labels->ne[0]);
                ggml_set_input(opt_ctx->label_weights);
                ggml_set_name(opt_ctx->label_weights, "label_weights");
            }
            auto row_loss = [&](ggml_tensor * out, ggml_tensor * lab, int64_t r0) {
                if (opt_ctx->label_weights == nullptr) {
                    return ggml_cross_entropy_loss(ctx_results, out, lab);
                }
                ggml_tensor * w = ggml_view_1d(ctx_results, opt_ctx->label_weights, out->ne[1], r0*sizeof(float));
                return ggml_cross_entropy_loss_weighted(ctx_results, out, lab, w);
            };
            if (opt_ctx->output_slices.empty()) {
                opt_ctx->loss = row_loss(opt_ctx->outputs, opt_ctx->labels, 0);
            } else {
                // the mean over every row: each slice's mean weighted by its share of the rows
                const int64_t n = opt_ctx->labels->ne[0];
                int64_t r0 = 0;
                ggml_tensor * sum = nullptr;
                for (ggml_tensor * out : opt_ctx->output_slices) {
                    const int64_t nr = out->ne[1];
                    ggml_tensor * lab = ggml_view_1d(ctx_results, opt_ctx->labels, nr, r0*sizeof(int32_t));
                    ggml_tensor * l   = ggml_scale(ctx_results, row_loss(out, lab, r0), (float) nr / (float) n);
                    sum = sum ? ggml_add(ctx_results, sum, l) : l;
                    r0 += nr;
                }
                opt_ctx->loss = sum;
            }
            ggml_set_name(opt_ctx->loss, "loss_cross_entropy");
            if (opt_ctx->next_manual) {
                // weighted by the caller below, beside its extra term
            } else if (opt_ctx->opt_period > 1) {
                opt_ctx->loss = ggml_scale(ctx_results, opt_ctx->loss, 1.0f / opt_ctx->opt_period);
                ggml_set_name(opt_ctx->loss, "loss_cross_entropy_scaled");
            }
            opt_ctx->loss_per_datapoint = true;
            break;
        }
        case GGML_OPT_LOSS_TYPE_MEAN_SQUARED_ERROR: {
            opt_ctx->labels = ggml_dup_tensor(ctx_results, opt_ctx->outputs);
            ggml_set_input(opt_ctx->labels);
            ggml_set_name(opt_ctx->labels, "labels");
            opt_ctx->loss = ggml_sub(ctx_results, opt_ctx->outputs, opt_ctx->labels);
            ggml_set_name(opt_ctx->loss, "loss_error");
            opt_ctx->loss = ggml_sqr(ctx_results, opt_ctx->loss);
            ggml_set_name(opt_ctx->loss, "loss_squared_error");
            opt_ctx->loss = ggml_sum(ctx_results, opt_ctx->loss);
            ggml_set_name(opt_ctx->loss, "loss_sum_squared_error");
            const float scale = 1.0f / (opt_ctx->opt_period * ggml_nelements(opt_ctx->outputs));
            opt_ctx->loss = ggml_scale(ctx_results, opt_ctx->loss, scale);
            ggml_set_name(opt_ctx->loss, "loss_mean_squared_error");
            opt_ctx->loss_per_datapoint = true;
            break;
        }
    }
    ggml_set_output(opt_ctx->loss);
    if (opt_ctx->next_manual) {
        GGML_ASSERT(!opt_ctx->static_graphs && "a caller-driven period needs graphs built per step");
        GGML_ASSERT(opt_ctx->loss_type == GGML_OPT_LOSS_TYPE_CROSS_ENTROPY || opt_ctx->loss_type == GGML_OPT_LOSS_TYPE_CROSS_ENTROPY_TARGETS);
        // the loss the backward differentiates: the caller's weight of this graph's loss, plus
        // its extra term; opt_ctx->loss stays the unweighted loss the result reports
        struct ggml_tensor * total = ggml_scale(ctx_results, opt_ctx->loss, opt_ctx->next_loss_scale);
        if (opt_ctx->next_extra_loss) {
            GGML_ASSERT(ggml_is_scalar(opt_ctx->next_extra_loss) && opt_ctx->next_extra_loss->type == GGML_TYPE_F32);
            total = ggml_add(ctx_results, total, opt_ctx->next_extra_loss);
        }
        ggml_set_name(total, "loss_total");
        ggml_set_loss(total);
        ggml_build_forward_expand(opt_ctx->gf, opt_ctx->loss);
        ggml_build_forward_expand(opt_ctx->gf, total);
    } else {
        ggml_set_loss(opt_ctx->loss);
        ggml_build_forward_expand(opt_ctx->gf, opt_ctx->loss);
    }

    // per-step graphs rebuild these: one left from the previous graph would be read after it is freed
    opt_ctx->pred     = nullptr;
    opt_ctx->ncorrect = nullptr;
    if ((opt_ctx->loss_type == GGML_OPT_LOSS_TYPE_CROSS_ENTROPY || opt_ctx->loss_type == GGML_OPT_LOSS_TYPE_CROSS_ENTROPY_TARGETS)
            && opt_ctx->output_slices.empty()) {
        opt_ctx->pred = ggml_argmax(ctx_results, opt_ctx->outputs);
        ggml_set_name(opt_ctx->pred, "pred");
        ggml_set_output(opt_ctx->pred);
        ggml_build_forward_expand(opt_ctx->gf, opt_ctx->pred);

        ggml_tensor * truth = opt_ctx->loss_type == GGML_OPT_LOSS_TYPE_CROSS_ENTROPY_TARGETS
            ? opt_ctx->labels : ggml_argmax(ctx_results, opt_ctx->labels);
        opt_ctx->ncorrect = ggml_count_equal(ctx_results, opt_ctx->pred, truth);
        ggml_set_name(opt_ctx->ncorrect, "ncorrect");
        ggml_set_output(opt_ctx->ncorrect);
        ggml_build_forward_expand(opt_ctx->gf, opt_ctx->ncorrect);
    }

    if (opt_ctx->buf_static) {
        if (opt_ctx->build_type == GGML_OPT_BUILD_TYPE_FORWARD) {
            return true;
        }
    } else if (opt_ctx->build_type_alloc == GGML_OPT_BUILD_TYPE_FORWARD) {
        if (!allocate) { return true; }
        return ggml_opt_alloc_static(opt_ctx, nullptr);
    }

    // Refused by the op's name before anything is built: ggml_build_backward_expand aborts on such a
    // graph, and the M5's serving engine went down with it (the 35B-A3B's first /train met the MoE
    // router's CLAMP, 2026-11-01).
    {
        const char * why = nullptr;
        if (const ggml_tensor * node = ggml_graph_backward_refusal(opt_ctx->gf, &why)) {
            opt_ctx->refusal = std::string("the training graph has no backward through ") + ggml_op_desc(node)
                + " (node \"" + node->name + "\"): " + why;
            GGML_LOG_ERROR("%s: %s\n", __func__, opt_ctx->refusal.c_str());
            return false;
        }
    }

    if (!opt_ctx->accumulators_created) {
        GGML_ASSERT(opt_ctx->build_type_alloc >= GGML_OPT_BUILD_TYPE_GRAD);
        opt_ctx->accumulators_created = true;

        // created once, in ctx_static, for the parameters of the first graph: every later graph
        // trains the same parameters (asserted below), whatever else its topology holds
        for (int i = 0; i < opt_ctx->gf->n_nodes; ++i) {
            ggml_tensor * node = opt_ctx->gf->nodes[i];
            if (node->flags & GGML_TENSOR_FLAG_LOSS) {
                opt_ctx->loss_grad_acc = ggml_new_tensor(opt_ctx->ctx_static, GGML_TYPE_F32, GGML_MAX_DIMS, node->ne);
                ggml_set_name(opt_ctx->loss_grad_acc, "loss.grad_acc"); // named: a static block's layout is bound by name
            }
            if (!(node->flags & GGML_TENSOR_FLAG_PARAM)) {
                continue;
            }
            opt_ctx->checkpoint_parameters.insert(node);
            if (accumulate) {
                opt_ctx->param_grad_acc[node] = ggml_new_tensor(opt_ctx->ctx_static, GGML_TYPE_F32, GGML_MAX_DIMS, node->ne);
                ggml_format_name(opt_ctx->param_grad_acc[node], "%s.grad_acc", node->name);
            }
            if (need_momenta && opt_ctx->build_type_alloc >= GGML_OPT_BUILD_TYPE_OPT) {
                opt_ctx->param_m[node] = ggml_new_tensor(opt_ctx->ctx_static, GGML_TYPE_F32, GGML_MAX_DIMS, node->ne);
                opt_ctx->param_v[node] = ggml_new_tensor(opt_ctx->ctx_static, GGML_TYPE_F32, GGML_MAX_DIMS, node->ne);
                ggml_format_name(opt_ctx->param_m[node], "%s.m", node->name);
                ggml_format_name(opt_ctx->param_v[node], "%s.v", node->name);
            }
        }
    }

    // this graph's view of the accumulators, by tensor
    opt_ctx->grad_accs.assign(opt_ctx->gf->n_nodes, nullptr);
    for (int i = 0; i < opt_ctx->gf->n_nodes; ++i) {
        ggml_tensor * node = opt_ctx->gf->nodes[i];
        if (node->flags & GGML_TENSOR_FLAG_LOSS) {
            opt_ctx->grad_accs[i] = opt_ctx->loss_grad_acc;
        } else if (node->flags & GGML_TENSOR_FLAG_PARAM) {
            GGML_ASSERT((!accumulate || opt_ctx->param_grad_acc.count(node)) &&
                "a graph trains a parameter the optimizer context was not built with");
            if (accumulate) {
                opt_ctx->grad_accs[i] = opt_ctx->param_grad_acc.at(node);
            }
        } else if (const auto it = opt_ctx->next_grad_accs.find(node); it != opt_ctx->next_grad_accs.end()) {
            opt_ctx->grad_accs[i] = it->second;
        }
    }

    // gb_grad == graph backward gradients, forward pass, then backward pass to calculate gradients.
    opt_ctx->gb_grad = ggml_graph_dup(opt_ctx->ctx_compute, opt_ctx->gf, /*force_grads =*/ true);
    // A backward that breaks its own contract on this graph's shapes (a source given a gradient of
    // another shape) is refused like a node without one, before anything is allocated: asserted,
    // it aborted the M5's serving engine mid-act (the MoE router's broadcast divisor, 2026-11-07).
    {
        const char * why = nullptr;
        if (const ggml_tensor * node = ggml_build_backward_expand_or_refuse(
                opt_ctx->ctx_compute, opt_ctx->gb_grad, opt_ctx->grad_accs.data(), &why)) {
            opt_ctx->gb_grad = nullptr; // half built: never reset, duplicated or allocated
            opt_ctx->gb_opt  = nullptr;
            opt_ctx->refusal = std::string("the training graph's backward cannot be built through ") + ggml_op_desc(node)
                + " (node \"" + node->name + "\"): " + why + "; nothing was allocated and serving is unaffected";
            GGML_LOG_ERROR("%s: %s\n", __func__, opt_ctx->refusal.c_str());
            return false;
        }
    }
    opt_ctx->leaf_grads.clear();
    for (int i = 0; i < opt_ctx->gf->n_nodes; ++i) {
        ggml_tensor * node = opt_ctx->gf->nodes[i];
        if ((node->flags & GGML_TENSOR_FLAG_GRAD) && !opt_ctx->next_grad_accs.count(node)) {
            ggml_tensor * grad = ggml_graph_get_grad(opt_ctx->gb_grad, node);
            if (grad) {
                ggml_set_output(grad); // read back after the step: the allocator must not reuse it
                opt_ctx->leaf_grads[node] = grad;
            }
        }
    }
    if (!opt_ctx->checkpoint_prefix.empty()) {
        ggml_opt_checkpoint(opt_ctx->ctx_compute, opt_ctx->gb_grad, opt_ctx->gf->n_nodes, opt_ctx->checkpoint_prefix.c_str());
    }

    if (opt_ctx->buf_static) {
        if (opt_ctx->build_type == GGML_OPT_BUILD_TYPE_GRAD) {
            return true;
        }
    } else if (opt_ctx->build_type_alloc == GGML_OPT_BUILD_TYPE_GRAD) {
        if (!allocate) { return true; }
        if (!ggml_opt_alloc_static(opt_ctx, opt_ctx->gb_grad)) { return false; }
    }

    GGML_ASSERT(opt_ctx->build_type_alloc == GGML_OPT_BUILD_TYPE_OPT);

    // gb_opt == graph backward optimize, forward pass, then backward pass to calculate gradients, then optimizer step.
    opt_ctx->gb_opt = ggml_graph_dup(opt_ctx->ctx_compute, opt_ctx->gb_grad, /*force_grads =*/ true);

    opt_ctx->opt_step_params = ggml_new_tensor_1d(opt_ctx->ctx_cpu, GGML_TYPE_F32, need_momenta ? 7 : 2);
    ggml_tensor * adamw_params = opt_ctx->opt_step_params;
    ggml_set_input(adamw_params);
    const char * optimizer_name = ggml_opt_optimizer_name(opt_ctx->optimizer);
    ggml_format_name(adamw_params, "%s_params", optimizer_name);
    for (int i = opt_ctx->gf->n_nodes-1; i >= 0; --i) {
        struct ggml_tensor * node = opt_ctx->gb_opt->nodes[i];
        struct ggml_tensor * grad = ggml_graph_get_grad(opt_ctx->gb_opt, node);

        if (grad && (node->flags & GGML_TENSOR_FLAG_PARAM)) {
            struct ggml_tensor * m = nullptr;
            struct ggml_tensor * v = nullptr;
            if (need_momenta) {
                m = opt_ctx->param_m.at(node);
                v = opt_ctx->param_v.at(node);
                ggml_format_name(m, "AdamW m for %s", node->name);
                ggml_format_name(v, "AdamW v for %s", node->name);
            }
            struct ggml_tensor * opt_step;
            switch (optimizer) {
                case GGML_OPT_OPTIMIZER_TYPE_ADAMW:
                    opt_step = ggml_opt_step_adamw(opt_ctx->ctx_compute, node, grad, m, v, adamw_params);
                    break;
                case GGML_OPT_OPTIMIZER_TYPE_SGD:
                    opt_step = ggml_opt_step_sgd(opt_ctx->ctx_compute, node, grad, adamw_params);
                    break;
                default:
                    GGML_ABORT("fatal error");
            }
            ggml_format_name(opt_step, "%s step for %s", optimizer_name, node->name);
            ggml_build_forward_expand(opt_ctx->gb_opt, opt_step);
        }
    }

    if (!allocate) { return true; }

    // Admit all newly owned buffers before allocating either one. A host refusal must
    // not leave device residency allocated from an otherwise refused preparation.
    if (!opt_ctx->buf_static && !opt_ctx->static_storage && !ggml_opt_static_allocation_allowed(opt_ctx, opt_ctx->ctx_static,
            ggml_backend_get_default_buffer_type(ggml_backend_sched_get_backend(opt_ctx->backend_sched, 0)), "optimizer_static")) { return false; }
    if (!ggml_opt_static_allocation_allowed(opt_ctx, opt_ctx->ctx_cpu,
            ggml_backend_cpu_buffer_type(), "optimizer_host")) { return false; }

    if (!opt_ctx->buf_static) {
        if (!ggml_opt_alloc_static(opt_ctx, opt_ctx->gb_opt)) { return false; }
        // what one optimizer keeps resident between steps (gradient accumulators, AdamW moments):
        // the per-mind memory cost a serving context carries for each shadow that learns
        GGML_LOG_INFO("%s: optimizer static buffer %zu bytes (%zu params)\n", __func__,
            opt_ctx->buf_static ? ggml_backend_buffer_get_size(opt_ctx->buf_static) : (size_t) 0, opt_ctx->param_m.size());
    }

    opt_ctx->buf_cpu = ggml_backend_alloc_ctx_tensors_from_buft(opt_ctx->ctx_cpu, ggml_backend_cpu_buffer_type());
    return true;
}

ggml_opt_context_t ggml_opt_init(struct ggml_opt_params params) {
    ggml_opt_context_t result = new struct ggml_opt_context;
    result->backend_sched    = params.backend_sched;
    result->ctx_compute      = params.ctx_compute;
    result->loss_type        = params.loss_type;
    result->build_type       = params.build_type;
    result->build_type_alloc = params.build_type;
    result->inputs           = params.inputs;
    result->outputs          = params.outputs;
    result->opt_period       = params.opt_period;
    result->get_opt_pars     = params.get_opt_pars;
    result->get_opt_pars_ud  = params.get_opt_pars_ud;
    result->optimizer        = params.optimizer;
    result->checkpoint_prefix = params.checkpoint_prefix ? params.checkpoint_prefix : "";

    GGML_ASSERT(result->opt_period >= 1);

    result->static_graphs = result->ctx_compute;

    if (!result->static_graphs) {
        GGML_ASSERT(!result->inputs);
        GGML_ASSERT(!result->outputs);
        return result;
    }

    GGML_ASSERT(result->inputs);
    GGML_ASSERT(result->outputs);

    result->gf = ggml_new_graph_custom(result->ctx_compute, GGML_DEFAULT_GRAPH_SIZE, /*grads =*/ true); // Forward pass.
    ggml_build_forward_expand(result->gf, result->outputs);

    // static graphs are built here, where no request can be refused: a graph without a backward
    // stays the caller's abort, with its reason
    if (!ggml_opt_build(result)) {
        GGML_ABORT("%s", result->refusal.c_str());
    }

    return result;
}

void ggml_opt_free(ggml_opt_context_t opt_ctx) {
    if (opt_ctx == nullptr) {
        return;
    }
    // Freeing releases only this context's own buffers and metadata, never the shared scheduler,
    // so another context's graph may be mid-step (an idle mind unloads while another learns,
    // llama_context::opt_release). This context's OWN graph must not be the one in flight.
    GGML_ASSERT(!opt_ctx->allocation_pending &&
                !ggml_backend_sched_graph_pending_for(opt_ctx->backend_sched, opt_ctx->allocated_graph_copy));
    ggml_backend_buffer_free(opt_ctx->buf_static);
    ggml_backend_buffer_free(opt_ctx->buf_cpu);
    ggml_free(opt_ctx->ctx_static);
    ggml_free(opt_ctx->ctx_cpu);
    ggml_free(opt_ctx->ctx_copy);
    delete opt_ctx;
}

void ggml_opt_set_next_step(ggml_opt_context_t opt_ctx, bool period_end, float loss_scale, struct ggml_tensor * extra_loss) {
    GGML_ASSERT(!opt_ctx->allocation_pending && !opt_ctx->eval_ready && "set the next step before ggml_opt_alloc");
    opt_ctx->next_manual     = true;
    opt_ctx->next_period_end = period_end;
    opt_ctx->next_loss_scale = loss_scale;
    opt_ctx->next_extra_loss = extra_loss;
}

void ggml_opt_accumulate_grad(ggml_opt_context_t opt_ctx, struct ggml_tensor * tensor, struct ggml_tensor * acc) {
    GGML_ASSERT(!opt_ctx->allocation_pending && !opt_ctx->eval_ready && "register an accumulator before ggml_opt_alloc");
    GGML_ASSERT(acc->type == GGML_TYPE_F32 && ggml_are_same_shape(tensor, acc));
    GGML_ASSERT((acc->view_src ? acc->view_src : acc)->buffer != nullptr && "the accumulator lives in the caller's buffer");
    ggml_set_grad(tensor);
    opt_ctx->next_grad_accs[tensor] = acc;
}

struct ggml_tensor * ggml_opt_leaf_grad(ggml_opt_context_t opt_ctx, struct ggml_tensor * leaf) {
    const auto it = opt_ctx->leaf_grads.find(leaf);
    return it == opt_ctx->leaf_grads.end() ? nullptr : it->second;
}

void ggml_opt_set_graph_allocation_callback(ggml_opt_context_t opt_ctx,
        ggml_backend_sched_allocation_callback callback, void * user_data) {
    opt_ctx->graph_allocation_callback = callback;
    opt_ctx->graph_allocation_user_data = user_data;
}

void ggml_opt_set_static_allocation_callback(ggml_opt_context_t opt_ctx,
        ggml_opt_static_allocation_callback callback, void * user_data) {
    opt_ctx->static_allocation_callback = callback;
    opt_ctx->static_allocation_user_data = user_data;
}

void ggml_opt_set_static_storage(ggml_opt_context_t opt_ctx, ggml_opt_static_storage storage, void * user_data) {
    opt_ctx->static_storage = storage;
    opt_ctx->static_storage_user_data = user_data;
}

// iter starts at 1 and advances once per applied optimizer step (ggml_opt_eval), so the committed
// count is one less; a reset with optimizer=true returns it to 0.
int64_t ggml_opt_committed_steps(ggml_opt_context_t opt_ctx) {
    return opt_ctx ? opt_ctx->iter - 1 : 0;
}

void ggml_opt_visit_owned_buffers(ggml_opt_context_t opt_ctx, ggml_opt_buffer_callback callback, void * user_data) {
    if (!opt_ctx || !callback) { return; }
    if (opt_ctx->buf_static) { callback(opt_ctx->buf_static, "optimizer_static", user_data); }
    if (opt_ctx->buf_cpu && opt_ctx->buf_cpu != opt_ctx->buf_static) {
        callback(opt_ctx->buf_cpu, "optimizer_host", user_data);
    }
}

void ggml_opt_reset(ggml_opt_context_t opt_ctx, bool optimizer) {
    GGML_ASSERT(!opt_ctx->allocation_pending && !ggml_backend_sched_graph_pending(opt_ctx->backend_sched));
    opt_ctx->checkpoint_ready = false;
    if (optimizer) {
        ggml_graph_reset(opt_ctx->gb_opt);
        opt_ctx->iter = 1;
        if (opt_ctx->static_steps) { *opt_ctx->static_steps = 0; }
    } else {
        ggml_graph_reset(opt_ctx->gb_grad);
    }
    // Dynamic graphs do not own the persistent accumulator map. A revoked partial
    // manual period must not flow into the next reply; preserve Adam moments unless
    // optimizer reset was explicitly requested above.
    for (auto & entry : opt_ctx->param_grad_acc) { ggml_set_zero(entry.second); }
    opt_ctx->period_fresh = true;
    opt_ctx->opt_i = 0;

}

// Stable names describe parameter identity; pointer addresses are local to a graph.
static bool opt_state_tensors(ggml_opt_context_t ctx, std::map<std::string, ggml_tensor *> & tensors,
                              std::vector<std::string> & names, std::vector<int32_t> & types, std::vector<int64_t> & shapes) {
    std::map<std::string, const ggml_tensor *> parameters;
    for (const auto * parameter : ctx->checkpoint_parameters) {
        const std::string name = parameter->name;
        if (name.empty() || !parameters.emplace(name, parameter).second) {
            return false;
        }
    }
    for (const auto & entry : parameters) {
        const std::string suffix = std::to_string(names.size());
        names.push_back(entry.first);
        types.push_back(entry.second->type);
        shapes.insert(shapes.end(), entry.second->ne, entry.second->ne + GGML_MAX_DIMS);
        if (ctx->param_grad_acc.count(entry.second)) {
            tensors.emplace("gradient." + suffix, ctx->param_grad_acc.at(entry.second));
        }
        if (ctx->optimizer == GGML_OPT_OPTIMIZER_TYPE_ADAMW) {
            if (!ctx->param_m.count(entry.second) || !ctx->param_v.count(entry.second)) {
                return false;
            }
            tensors.emplace("moment1." + suffix, ctx->param_m.at(entry.second));
            tensors.emplace("moment2." + suffix, ctx->param_v.at(entry.second));
        }
    }
    return !parameters.empty();
}

static bool opt_state_write(ggml_opt_context_t ctx, FILE * file, const char * binding, bool initial) {
    std::map<std::string, ggml_tensor *> tensors;
    std::vector<std::string> names;
    std::vector<int32_t> types;
    std::vector<int64_t> shapes;
    if (!opt_state_tensors(ctx, tensors, names, types, shapes)) {
        return false;
    }
    ggml_backend_sched_synchronize(ctx->backend_sched);
    gguf_context * state = gguf_init_empty();
    gguf_set_val_u32(state, "optimizer.state.version", initial ? 2 : 1);
    if (initial) { gguf_set_val_str(state, "optimizer.state.boundary", "initial"); }
    gguf_set_val_str(state, "optimizer.state.binding", binding);
    gguf_set_val_i32(state, "optimizer.type", ctx->optimizer);
    gguf_set_val_i32(state, "optimizer.loss", ctx->loss_type);
    gguf_set_val_i32(state, "optimizer.period", ctx->opt_period);
    gguf_set_val_i32(state, "optimizer.period_index", ctx->opt_i);
    gguf_set_val_i64(state, "optimizer.iteration", ctx->iter);
    std::ostringstream rng;
    rng << ctx->rng;
    gguf_set_val_str(state, "optimizer.rng", rng.str().c_str());
    std::vector<const char *> name_ptrs;
    for (const auto & name : names) {
        name_ptrs.push_back(name.c_str());
    }
    gguf_set_arr_str(state, "optimizer.parameters", name_ptrs.data(), name_ptrs.size());
    gguf_set_arr_data(state, "optimizer.parameter_types", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_arr_data(state, "optimizer.parameter_shapes", GGUF_TYPE_INT64, shapes.data(), shapes.size());
    for (const auto & entry : tensors) {
        ggml_tensor tensor = *entry.second;
        ggml_set_name(&tensor, entry.first.c_str());
        tensor.data = nullptr;
        tensor.buffer = nullptr;
        gguf_add_tensor(state, &tensor);
    }
    bool ok = gguf_write_to_file_ptr(state, file, true);
    std::vector<uint8_t> buffer;
    const uint8_t padding[GGUF_DEFAULT_ALIGNMENT] = {};
    for (const auto & entry : tensors) {
        if (!ok) { break; }
        buffer.resize(ggml_nbytes(entry.second));
        ggml_backend_tensor_get(entry.second, buffer.data(), 0, buffer.size());
        const size_t pad = (GGUF_DEFAULT_ALIGNMENT - buffer.size() % GGUF_DEFAULT_ALIGNMENT) % GGUF_DEFAULT_ALIGNMENT;
        ok = fwrite(buffer.data(), 1, buffer.size(), file) == buffer.size() && fwrite(padding, 1, pad, file) == pad;
    }
    gguf_free(state);
    return ok;
}

bool ggml_opt_state_write(ggml_opt_context_t ctx, FILE * file, const char * binding) {
    if (!file || !binding || !*binding || !ctx->checkpoint_ready || !ctx->checkpoint_trusted ||
        !ctx->period_fresh || ctx->allocation_pending || ctx->eval_ready || ctx->next_manual || ctx->next_extra_loss) {
        return false;
    }
    return opt_state_write(ctx, file, binding, false);
}

bool ggml_opt_state_write_initial(ggml_opt_context_t ctx, FILE * file, const char * binding) {
    if (!ctx || !file || !binding || !*binding || !ctx->restore_pending || ctx->restore_preparation_failed ||
        ctx->evaluation_attempted || ctx->allocation_pending || ctx->eval_ready || ctx->checkpoint_ready || !ctx->checkpoint_trusted ||
        ctx->iter != 1 || ctx->opt_i != 0 || !ctx->period_fresh || ctx->next_manual || ctx->next_extra_loss) {
        return false;
    }
    std::map<std::string, ggml_tensor *> tensors;
    std::vector<std::string> names;
    std::vector<int32_t> types;
    std::vector<int64_t> shapes;
    if (!opt_state_tensors(ctx, tensors, names, types, shapes)) { return false; }
    // Allocation is not initialization. Explicitly establish the zero-step persistent state;
    // no parameter weights, RNG, counters or sample are touched. Backend writes have the same
    // documented completion contract as restore, not a recoverable hardware-failure status.
    ggml_backend_sched_synchronize(ctx->backend_sched);
    for (const auto & entry : tensors) {
        ggml_backend_tensor_memset(entry.second, 0, 0, ggml_nbytes(entry.second));
    }
    ggml_backend_sched_synchronize(ctx->backend_sched);
    // Even a successful export leaves the import gate closed: caller must commit and restore
    // the same-generation weights/policy and this artifact before the first real update.
    return opt_state_write(ctx, file, binding, true);
}

struct ggml_opt_state {
    ggml_opt_context_t owner;
    std::map<std::string, ggml_tensor *> tensors;
    std::vector<std::vector<uint8_t>> payload;
    int64_t iteration;
    int32_t index;
    std::mt19937 rng;
    bool initial;
};

ggml_opt_state * ggml_opt_state_prepare(ggml_opt_context_t ctx, FILE * file, const char * binding) {
    if (!file || !binding || !*binding || ctx->restore_preparation_failed || ctx->allocation_pending || ctx->eval_ready || ctx->next_manual || ctx->next_extra_loss) {
        return nullptr;
    }
    std::map<std::string, ggml_tensor *> tensors;
    std::vector<std::string> names;
    std::vector<int32_t> types;
    std::vector<int64_t> shapes;
    if (!opt_state_tensors(ctx, tensors, names, types, shapes)) {
        return nullptr;
    }
    fpos_t start;
    if (fgetpos(file, &start) != 0) {
        return nullptr;
    }
    ggml_context * data = nullptr;
    gguf_context * state = gguf_init_from_file_ptr(file, {true, &data});
    if (!state) {
        return nullptr;
    }
    const auto key = [&](const char * name, gguf_type type) {
        const int64_t id = gguf_find_key(state, name);
        return id >= 0 && gguf_get_kv_type(state, id) == type ? id : -1;
    };
    const auto i32_equals = [&](const char * name, int32_t value) {
        const int64_t id = key(name, GGUF_TYPE_INT32);
        return id >= 0 && gguf_get_val_i32(state, id) == value;
    };
    const int64_t version = key("optimizer.state.version", GGUF_TYPE_UINT32);
    const int64_t bound = key("optimizer.state.binding", GGUF_TYPE_STRING);
    const int64_t iteration = key("optimizer.iteration", GGUF_TYPE_INT64);
    const int64_t index = key("optimizer.period_index", GGUF_TYPE_INT32);
    const int64_t random = key("optimizer.rng", GGUF_TYPE_STRING);
    const int64_t params = key("optimizer.parameters", GGUF_TYPE_ARRAY);
    const int64_t dtypes = key("optimizer.parameter_types", GGUF_TYPE_ARRAY);
    const int64_t dims = key("optimizer.parameter_shapes", GGUF_TYPE_ARRAY);
    const int64_t boundary = key("optimizer.state.boundary", GGUF_TYPE_STRING);
    const bool initial = version >= 0 && gguf_get_val_u32(state, version) == 2 &&
        boundary >= 0 && std::string(gguf_get_val_str(state, boundary)) == "initial";
    const bool completed = version >= 0 && gguf_get_val_u32(state, version) == 1 &&
        gguf_find_key(state, "optimizer.state.boundary") < 0;
    bool ok = (initial || completed) &&
        bound >= 0 && std::string(gguf_get_val_str(state, bound)) == binding &&
        iteration >= 0 && (initial ? gguf_get_val_i64(state, iteration) == 1 : gguf_get_val_i64(state, iteration) > 1) &&
        (!initial || (index >= 0 && gguf_get_val_i32(state, index) == 0)) &&
        index >= 0 && gguf_get_val_i32(state, index) >= 0 && gguf_get_val_i32(state, index) < ctx->opt_period &&
        random >= 0 && params >= 0 && dtypes >= 0 && dims >= 0 &&
        i32_equals("optimizer.type", ctx->optimizer) && i32_equals("optimizer.loss", ctx->loss_type) &&
        i32_equals("optimizer.period", ctx->opt_period) &&
        gguf_get_arr_type(state, params) == GGUF_TYPE_STRING && gguf_get_arr_n(state, params) == names.size() &&
        gguf_get_arr_type(state, dtypes) == GGUF_TYPE_INT32 && gguf_get_arr_n(state, dtypes) == types.size() &&
        gguf_get_arr_type(state, dims) == GGUF_TYPE_INT64 && gguf_get_arr_n(state, dims) == shapes.size() &&
        gguf_get_n_tensors(state) == (int64_t) tensors.size() && gguf_get_alignment(state) == GGUF_DEFAULT_ALIGNMENT;
    std::mt19937 restored_rng;
    if (ok) {
        std::istringstream rng(gguf_get_val_str(state, random));
        ok = bool(rng >> restored_rng);
        rng >> std::ws;
        ok = ok && rng.eof();
        const auto * saved_types = static_cast<const int32_t *>(gguf_get_arr_data(state, dtypes));
        const auto * saved_shapes = static_cast<const int64_t *>(gguf_get_arr_data(state, dims));
        ok = ok && std::equal(shapes.begin(), shapes.end(), saved_shapes);
        for (size_t i = 0; ok && i < names.size(); ++i) {
            ok = names[i] == gguf_get_arr_str(state, params, i) && types[i] == saved_types[i];
        }
    }
    for (const auto & entry : tensors) {
        if (!ok) { break; }
        const ggml_tensor * saved = ggml_get_tensor(data, entry.first.c_str());
        ok = saved && saved->type == entry.second->type && ggml_are_same_shape(saved, entry.second) &&
            ggml_nbytes(saved) == ggml_nbytes(entry.second);
    }
    std::vector<std::vector<uint8_t>> payload;
    if (ok) {
        // Only validated destination sizes allocate memory. Never parse mutable file metadata twice.
        std::vector<uint8_t> metadata(gguf_get_meta_size(state));
        gguf_get_meta_data(state, metadata.data());
        std::vector<uint8_t> actual(metadata.size());
        ok = fsetpos(file, &start) == 0 && fread(actual.data(), 1, actual.size(), file) == actual.size() && metadata == actual;
        size_t offset = 0;
        uint8_t padding[GGUF_DEFAULT_ALIGNMENT];
        for (const auto & entry : tensors) {
            if (!ok) { break; }
            const int64_t id = gguf_find_tensor(state, entry.first.c_str());
            ok = id >= 0 && gguf_get_tensor_offset(state, id) == offset;
            if (!ok) { break; }
            payload.emplace_back(ggml_nbytes(entry.second));
            auto & bytes = payload.back();
            const size_t pad = (GGUF_DEFAULT_ALIGNMENT - bytes.size() % GGUF_DEFAULT_ALIGNMENT) % GGUF_DEFAULT_ALIGNMENT;
            ok = fread(bytes.data(), 1, bytes.size(), file) == bytes.size() && fread(padding, 1, pad, file) == pad;
            if (initial) { ok = ok && std::all_of(bytes.begin(), bytes.end(), [](uint8_t b) { return b == 0; }); }
            offset += bytes.size() + pad;
        }
    }
    ggml_opt_state * prepared = nullptr;
    if (ok) {
        prepared = new ggml_opt_state{ctx, std::move(tensors), std::move(payload),
            gguf_get_val_i64(state, iteration), gguf_get_val_i32(state, index), restored_rng, initial};
    }
    gguf_free(state);
    ggml_free(data);
    return prepared;
}

bool ggml_opt_state_apply(ggml_opt_context_t ctx, ggml_opt_state * state) {
    if (!state || state->owner != ctx || ctx->restore_preparation_failed || ctx->allocation_pending || ctx->eval_ready || ctx->next_manual || ctx->next_extra_loss) {
        return false;
    }
    std::map<std::string, ggml_tensor *> tensors;
    std::vector<std::string> names;
    std::vector<int32_t> types;
    std::vector<int64_t> shapes;
    if (!opt_state_tensors(ctx, tensors, names, types, shapes) || tensors != state->tensors) {
        return false;
    }
    // Tensor setters do not return backend status. Caller must treat any interrupted/failed
    // application as uncertain and keep the associated shadow unavailable until restored.
    ctx->checkpoint_trusted = false;
    ctx->checkpoint_ready = false;
    ggml_backend_sched_synchronize(ctx->backend_sched);
    size_t i = 0;
    for (const auto & entry : tensors) {
        const auto & bytes = state->payload[i++];
        ggml_backend_tensor_set(entry.second, bytes.data(), 0, bytes.size());
    }
    ctx->iter = state->iteration;
    ctx->opt_i = state->index;
    ctx->rng = state->rng;
    ctx->period_fresh = true;
    ctx->checkpoint_trusted = true;
    ctx->checkpoint_ready = !state->initial;
    ctx->restore_pending = false;
    return true;
}

void ggml_opt_state_free(ggml_opt_state * state) { delete state; }

bool ggml_opt_state_read(ggml_opt_context_t ctx, FILE * file, const char * binding) {
    ggml_opt_state * prepared = ggml_opt_state_prepare(ctx, file, binding);
    const bool ok = ggml_opt_state_apply(ctx, prepared);
    ggml_opt_state_free(prepared);
    return ok;
}

bool ggml_opt_static_graphs(ggml_opt_context_t opt_ctx) {
    return opt_ctx->static_graphs;
}

struct ggml_tensor * ggml_opt_inputs(ggml_opt_context_t opt_ctx) {
    return opt_ctx->inputs;
}

struct ggml_tensor * ggml_opt_outputs(ggml_opt_context_t opt_ctx) {
    return opt_ctx->outputs;
}

struct ggml_tensor * ggml_opt_labels(ggml_opt_context_t opt_ctx) {
    return opt_ctx->labels;
}

struct ggml_tensor * ggml_opt_label_weights(ggml_opt_context_t opt_ctx) {
    return opt_ctx->label_weights;
}

void ggml_opt_set_next_label_weights(ggml_opt_context_t opt_ctx, bool weighted) {
    GGML_ASSERT(!opt_ctx->allocation_pending && !opt_ctx->eval_ready && "set before ggml_opt_alloc");
    opt_ctx->next_label_weights = weighted;
}

struct ggml_tensor * ggml_opt_loss(ggml_opt_context_t opt_ctx) {
    return opt_ctx->loss;
}

struct ggml_tensor * ggml_opt_pred(ggml_opt_context_t opt_ctx) {
    return opt_ctx->pred;
}

struct ggml_tensor * ggml_opt_ncorrect(ggml_opt_context_t opt_ctx) {
    return opt_ctx->ncorrect;
}

struct ggml_tensor * ggml_opt_grad_acc(ggml_opt_context_t opt_ctx, struct ggml_tensor * node) {
    return ggml_graph_get_grad_acc(opt_ctx->gb_opt, node);
}

// ====== Optimization Result ======

ggml_opt_result_t ggml_opt_result_init() {
    return new ggml_opt_result;
}

void ggml_opt_result_free(ggml_opt_result_t result) {
    delete result;
}

void ggml_opt_result_reset(ggml_opt_result_t result) {
    result->ndata = 0;
    result->loss.clear();
    result->ndata_batch.clear();
    result->pred.clear();
    result->ncorrect = 0;
}

void ggml_opt_result_ndata(ggml_opt_result_t result, int64_t * ndata) {
    *ndata = result->ndata;
}

void ggml_opt_result_loss(ggml_opt_result_t result, double * loss, double * unc) {
    const int64_t nbatches = result->loss.size(); // Number of physical batches.

    if (nbatches == 0) {
        *loss = 0.0;
        *unc  = NAN;
        return;
    }

    double sum         = 0.0;
    double sum_squared = 0.0;
    double weight_sum  = 0.0;

    for (size_t i = 0; i < result->loss.size(); ++i) {
        // If the loss is per datapoint it was scaled by 1.0f/opt_period for each physical batch.
        const float loss_scaled = result->loss_per_datapoint ? result->loss[i]*result->opt_period : result->loss[i];
        // A per-datapoint loss is a mean over that batch's rows: batches of different sizes
        // weigh by their rows, so the epoch's loss is the mean over every row, never a mean
        // of per-batch means. A summed loss carries its rows already (weight 1).
        const double w = result->loss_per_datapoint && i < result->ndata_batch.size() ? double(result->ndata_batch[i]) : 1.0;
        sum         += w*loss_scaled;
        sum_squared += w*loss_scaled*loss_scaled;
        weight_sum  += w;
    }

    const double mean = weight_sum > 0.0 ? sum/weight_sum : 0.0;
    *loss = result->loss_per_datapoint ? mean : sum;

    if (!unc) {
        return;
    }

    if (nbatches < 2 || !(weight_sum > 0.0)) {
        *unc = NAN;
        return;
    }

    const double var_sum = sum_squared/weight_sum - mean*mean; // weighted variance without Bessel's correction, i.e. nbatches/(nbatches-1)
    *unc = result->loss_per_datapoint ? sqrt(var_sum / (nbatches - 1)) : sqrt(var_sum * nbatches/(nbatches - 1));
}

void ggml_opt_result_pred(ggml_opt_result_t result, int32_t * pred) {
    for (size_t i = 0; i < result->pred.size(); ++i) {
        pred[i] = result->pred[i];
    }
}

void ggml_opt_result_accuracy(ggml_opt_result_t result, double * accuracy, double * unc) {
    *accuracy = result->ncorrect >= 0 ? double(result->ncorrect) / double(result->ndata) : NAN;

    if (!unc) {
        return;
    }

    *unc = result->ncorrect >= 0 && result->ndata >= 2 ?
        sqrt((*accuracy) * (1.0 - (*accuracy)) / double(result->ndata - 1)) : NAN;
}

// ====== Computation ======

void ggml_opt_prepare_alloc(
        ggml_opt_context_t    opt_ctx,
        struct ggml_context * ctx_compute,
        struct ggml_cgraph  * gf,
        struct ggml_tensor  * inputs,
        struct ggml_tensor  * outputs) {
    GGML_ASSERT(!opt_ctx->allocation_pending && !ggml_backend_sched_graph_pending(opt_ctx->backend_sched));
    GGML_ASSERT(!opt_ctx->static_graphs);
    opt_ctx->ctx_compute = ctx_compute;
    opt_ctx->gf          = gf;
    opt_ctx->inputs      = inputs;
    opt_ctx->outputs     = outputs;
    opt_ctx->next_grad_accs.clear(); // registrations belong to the graph prepared last
    opt_ctx->output_slices.clear();
}

int ggml_opt_project_head(
        struct ggml_context * ctx_compute,
        struct ggml_cgraph  * gf,
        struct ggml_tensor  * hidden,
        struct ggml_tensor  * outputs,
        struct ggml_tensor * shadow_rows,
        struct ggml_tensor * public_rows,
        struct ggml_tensor * label_rows,
        struct ggml_tensor * public_shadow_rows,
        struct ggml_tensor ** slice_shadow_rows,
        int64_t               rows,
        struct ggml_tensor ** public_outputs,
        struct ggml_tensor ** slices,
        size_t                slices_capacity) {
    const int64_t n = label_rows ? label_rows->ne[0] : hidden->ne[1];
    if (rows <= 0 || n <= 0 || !ggml_is_contiguous(hidden) || ggml_n_dims(hidden) > 2 ||
            outputs->ne[1] != hidden->ne[1] || slices_capacity < (size_t) ((n + rows - 1) / rows)) {
        return 0;
    }
    // the head: the nodes between hidden and outputs, in graph order
    std::unordered_set<const ggml_tensor *> on_path = { hidden };
    std::vector<ggml_tensor *> head;
    for (int i = 0; i < gf->n_nodes; ++i) {
        ggml_tensor * node = gf->nodes[i];
        bool reads_path = false;
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            reads_path |= node->src[k] != nullptr && on_path.count(node->src[k]) > 0;
        }
        if (!reads_path) {
            continue;
        }
        const bool replayable = node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL ||
                                node->op == GGML_OP_ADD || node->op == GGML_OP_SCALE ||
                                (shadow_rows && (node->op == GGML_OP_DUP || node->op == GGML_OP_GET_ROWS || node->op == GGML_OP_SET_ROWS));
        if (!replayable || (node->view_src != nullptr && node->op != GGML_OP_SET_ROWS)) {
            return 0; // unsupported head
        }
        if ((node->op == GGML_OP_GET_ROWS && node->src[1] != shadow_rows) ||
                (node->op == GGML_OP_SET_ROWS && node->src[1] != shadow_rows)) {
            return 0;
        }
        if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
            for (int k = 0; k < 2; ++k) {
                if (!on_path.count(node->src[k]) && node->src[k]->ne[1] != 1) {
                    return 0;
                }
            }
        }
        on_path.insert(node);
        head.push_back(node);
    }
    if (head.empty() || head.back() != outputs) {
        return 0;
    }
    // nothing else in the graph may read the head (it is about to leave the graph)
    for (int i = 0; i < gf->n_nodes; ++i) {
        const ggml_tensor * node = gf->nodes[i];
        if (on_path.count(node) > 0) {
            continue;
        }
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            if (node->src[k] != nullptr && node->src[k] != hidden && on_path.count(node->src[k]) > 0) {
                return 0;
            }
        }
    }
    int j = 0;
    for (int i = 0; i < gf->n_nodes; ++i) {
        if (gf->nodes[i] == hidden || on_path.count(gf->nodes[i]) == 0) {
            gf->nodes[j++] = gf->nodes[i];
        }
    }
    gf->n_nodes = j;
    auto replay = [&](ggml_tensor * selected, ggml_tensor * local_shadow_rows, int64_t row) {
        std::unordered_map<const ggml_tensor *, ggml_tensor *> as_slice;
        as_slice[hidden] = selected;
        if (shadow_rows) {
            as_slice[shadow_rows] = local_shadow_rows;
        }
        for (ggml_tensor * node : head) {
            auto src = [&](int k) { const auto it = as_slice.find(node->src[k]); return it != as_slice.end() ? it->second : node->src[k]; };
            ggml_tensor * t = nullptr;
            if (node->op == GGML_OP_SET_ROWS && shadow_rows && !local_shadow_rows) {
                as_slice[node] = src(2);
                continue;
            }
            bool missing = false;
            for (int k = 0; k < GGML_MAX_SRC; ++k) {
                missing |= node->src[k] != nullptr && src(k) == nullptr;
            }
            if (missing) {
                as_slice[node] = nullptr;
                continue;
            }
            switch (node->op) {
                case GGML_OP_DUP:      t = ggml_dup(ctx_compute, src(0)); break;
                case GGML_OP_GET_ROWS: t = ggml_get_rows(ctx_compute, src(0), src(1)); break;
                case GGML_OP_SET_ROWS: t = ggml_set_rows(ctx_compute, src(2), src(0), src(1)); break;
                case GGML_OP_MUL_MAT: t = ggml_mul_mat(ctx_compute, src(0), src(1)); break;
                case GGML_OP_MUL:     t = ggml_mul    (ctx_compute, src(0), src(1)); break;
                case GGML_OP_ADD:     t = ggml_add    (ctx_compute, src(0), src(1)); break;
                case GGML_OP_SCALE: {
                    float s, b;
                    memcpy(&s, (const float *) node->op_params + 0, sizeof(float));
                    memcpy(&b, (const float *) node->op_params + 1, sizeof(float));
                    t = ggml_scale_bias(ctx_compute, src(0), s, b);
                } break;
                default: GGML_ABORT("not a head op");
            }
            ggml_set_op_params(t, node->op_params, sizeof(node->op_params));
            ggml_format_name(t, "%s-rows%lld", node->name, (long long) row);
            as_slice[node] = t;
        }
        return as_slice.at(outputs);
    };
    *public_outputs = nullptr;
    if (public_rows) {
        *public_outputs = replay(ggml_get_rows(ctx_compute, hidden, public_rows),
                public_shadow_rows, -1);
        ggml_build_forward_expand(gf, *public_outputs);
    }
    ggml_tensor * selected = label_rows ? ggml_get_rows(ctx_compute, hidden, label_rows) : hidden;
    size_t count = 0;
    for (int64_t r0 = 0; r0 < n; r0 += rows) {
        const int64_t nr = std::min(rows, n - r0);
        slices[count] = replay(
                ggml_view_2d(ctx_compute, selected, selected->ne[0], nr, selected->nb[1], r0 * selected->nb[1]),
                slice_shadow_rows ? slice_shadow_rows[count] : nullptr, r0);
        ++count;
    }
    ggml_graph_update_use_counts(gf);
    return (int) count;
}

void ggml_opt_prepare_alloc_slices(
        ggml_opt_context_t opt_ctx, ggml_context * ctx_compute, ggml_cgraph * gf,
        ggml_tensor * inputs, ggml_tensor ** slices, size_t n_slices) {
    GGML_ASSERT(n_slices > 0);
    ggml_opt_prepare_alloc(opt_ctx, ctx_compute, gf, inputs, slices[0]);
    opt_ctx->output_slices.assign(slices, slices + n_slices);
}

int ggml_opt_prepare_alloc_head(
        ggml_opt_context_t opt_ctx, ggml_context * ctx_compute, ggml_cgraph * gf,
        ggml_tensor * inputs, ggml_tensor * hidden, ggml_tensor * outputs, int64_t rows) {
    ggml_opt_prepare_alloc(opt_ctx, ctx_compute, gf, inputs, outputs);
    const int64_t n = hidden->ne[1];
    if (opt_ctx->loss_type != GGML_OPT_LOSS_TYPE_CROSS_ENTROPY_TARGETS || rows <= 0 || rows >= n) {
        return 1;
    }
    std::vector<ggml_tensor *> slices((n + rows - 1) / rows);
    ggml_tensor * public_outputs = nullptr;
    const int count = ggml_opt_project_head(ctx_compute, gf, hidden, outputs, nullptr, nullptr, nullptr, nullptr, nullptr,
            rows, &public_outputs, slices.data(), slices.size());
    if (count == 0) {
        return 1;
    }
    ggml_opt_prepare_alloc_slices(opt_ctx, ctx_compute, gf, inputs, slices.data(), count);
    return count;
}
void ggml_opt_set_alloc_budget(ggml_opt_context_t opt_ctx, size_t bytes) {
    opt_ctx->alloc_budget = bytes;
}

size_t ggml_opt_peak_graph_bytes(ggml_opt_context_t opt_ctx) {
    return opt_ctx->peak_graph_bytes;
}

// Release only the prepared graph lifecycle, not optimizer counters, moments or parameter weights.
static void opt_disarm_evaluation(ggml_opt_context_t opt_ctx) {
    opt_ctx->next_manual     = false;
    opt_ctx->next_period_end = false;
    opt_ctx->next_loss_scale = 1.0f;
    opt_ctx->next_extra_loss = nullptr;

    if (!opt_ctx->static_graphs) {
        opt_ctx->gf                   = nullptr;
        opt_ctx->gb_grad              = nullptr;
        opt_ctx->gb_opt               = nullptr;
        opt_ctx->allocated_graph      = nullptr;
        opt_ctx->allocated_graph_copy = nullptr;
    }

    opt_ctx->eval_ready = false;

}

void ggml_opt_eval_quarantine(ggml_opt_context_t opt_ctx) {
    ggml_backend_sched_graph_discard(opt_ctx->backend_sched);
    opt_ctx->checkpoint_trusted = false;
    opt_ctx->checkpoint_ready = false;
    opt_disarm_evaluation(opt_ctx);
}

bool ggml_opt_measure_prepare(ggml_opt_context_t opt_ctx, bool backward) {
    // This owner builds metadata only. Its scheduler and tensors must remain alive
    // until measure_alloc or teardown; no optimizer update can use this probe.
    if (opt_ctx->static_graphs || opt_ctx->ctx_static || opt_ctx->measurement_only ||
            opt_ctx->restore_pending || opt_ctx->restore_preparation_failed) {
        opt_ctx->refusal = "measurement requires a fresh dynamic optimizer";
        return false;
    }
    opt_ctx->measurement_only = true;
    opt_ctx->measurement_backward = backward;
    opt_ctx->build_type = !backward ? GGML_OPT_BUILD_TYPE_FORWARD :
        opt_ctx->next_manual && !opt_ctx->next_period_end ? GGML_OPT_BUILD_TYPE_GRAD : opt_ctx->build_type_alloc;
    if (!ggml_opt_build(opt_ctx, false)) { return false; }
    opt_ctx->measurement_ready = true;
    opt_ctx->refusal.clear();
    return true;
}

bool ggml_opt_measure_alloc(ggml_opt_context_t opt_ctx, bool backward,
        size_t * static_bytes, size_t * host_bytes, size_t * graph_sizes) {
    if (!static_bytes || !host_bytes || !graph_sizes) {
        opt_ctx->refusal = "measurement requires output sizes";
        return false;
    }
    if (!opt_ctx->measurement_only && !ggml_opt_measure_prepare(opt_ctx, backward)) { return false; }
    if (!opt_ctx->measurement_ready || opt_ctx->measurement_backward != backward) {
        opt_ctx->refusal = "measurement must consume its prepared phase exactly once";
        return false;
    }
    opt_ctx->measurement_ready = false;
    const auto sched = opt_ctx->backend_sched;
    const auto device = ggml_backend_sched_get_backend(sched, 0);
    const auto static_buft = ggml_backend_get_default_buffer_type(device);
    *static_bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(opt_ctx->ctx_static, static_buft);
    *host_bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(opt_ctx->ctx_cpu, ggml_backend_cpu_buffer_type());
    ggml_backend_t cpu = nullptr;
    for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
        auto candidate = ggml_backend_sched_get_backend(sched, i);
        auto dev = ggml_backend_get_device(candidate);
        if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) { cpu = candidate; break; }
    }
    if (*host_bytes && !cpu) {
        opt_ctx->refusal = "optimizer host measurement requires the scheduler's CPU backend";
        return false;
    }
    std::vector<ggml_tensor *> external;
    std::vector<ggml_backend_t> owners;
    auto add = [&](ggml_context * ctx, ggml_backend_t owner) {
        for (auto * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
            external.push_back(t);
            owners.push_back(owner);
        }
    };
    add(opt_ctx->ctx_static, device);
    if (*host_bytes) { add(opt_ctx->ctx_cpu, cpu); }
    ggml_cgraph * graph = opt_ctx->build_type == GGML_OPT_BUILD_TYPE_OPT ? opt_ctx->gb_opt :
        opt_ctx->build_type == GGML_OPT_BUILD_TYPE_GRAD ? opt_ctx->gb_grad : opt_ctx->gf;
    if (!ggml_opt_graph_runs(sched, graph, opt_ctx->refusal)) { return false; } // Continuum: ggml-opt-backend-check.h
    ggml_backend_sched_reset(sched);
    ggml_backend_sched_measure_graph_external(sched, graph, graph_sizes, external.data(), owners.data(), external.size());
    ggml_backend_sched_reset(sched);
    opt_ctx->refusal.clear();
    return true;
}

static bool opt_alloc(ggml_opt_context_t opt_ctx, bool backward, bool build_only) {
    if (opt_ctx->allocation_pending && (build_only || backward != opt_ctx->allocation_backward)) {
        opt_ctx->refusal = "pending preparation must finish with its original graph phase";
        return false;
    }
    if (opt_ctx->measurement_only) {
        opt_ctx->refusal = "discard the measurement optimizer and rebuild before allocating";
        return false;
    }
    if (opt_ctx->restore_preparation_failed) {
        opt_ctx->refusal = "failed restore allocation requires optimizer teardown";
        return false;
    }
    if (opt_ctx->restore_pending) {
        opt_ctx->refusal = "fresh optimizer allocation awaits a validated generation restore";
        return false;
    }
    GGML_ASSERT(!opt_ctx->eval_ready);
    if (!opt_ctx->allocation_pending) {
        if (opt_ctx->build_type == GGML_OPT_BUILD_TYPE_OPT && opt_ctx->opt_period > 1 && opt_ctx->opt_i == 0) {
            ggml_graph_reset(opt_ctx->gb_grad);
        }
        if (backward && opt_ctx->next_manual) {
            opt_ctx->build_type = opt_ctx->next_period_end ? GGML_OPT_BUILD_TYPE_OPT : GGML_OPT_BUILD_TYPE_GRAD;
        } else if (backward) {
            const int32_t opt_i_next = (opt_ctx->opt_i + 1) % opt_ctx->opt_period;
            opt_ctx->build_type = opt_i_next == 0 ? GGML_OPT_BUILD_TYPE_OPT : GGML_OPT_BUILD_TYPE_GRAD;
        } else {
            opt_ctx->build_type = GGML_OPT_BUILD_TYPE_FORWARD;
        }

        if (!opt_ctx->static_graphs) {
            if (!ggml_opt_build(opt_ctx)) {
                return false;
            }

            // Graphs built per step keep their gradient accumulators in ctx_static across graphs,
            // and the reset above found no graph to reset (gb_grad is rebuilt every step). Without
            // this, a period's step applied the SUM of every gradient since the run began, since
            // each backward adds into the accumulator in place (test-opt-dynamic-accum).
            if (backward && (opt_ctx->next_manual ? opt_ctx->period_fresh : opt_ctx->opt_i == 0)) {
                for (auto & [param, acc] : opt_ctx->param_grad_acc) {
                    ggml_set_zero(acc);
                }
            }
        }

    }
    if (build_only) {
        opt_ctx->allocation_pending = true;
        opt_ctx->allocation_backward = backward;
        return true;
    }
    opt_ctx->allocation_pending = false;
    struct ggml_cgraph * graph = nullptr;
    switch (opt_ctx->build_type) {
        case GGML_OPT_BUILD_TYPE_FORWARD: {
            graph = opt_ctx->gf;
        } break;
        case GGML_OPT_BUILD_TYPE_GRAD: {
            graph = opt_ctx->gb_grad;
        } break;
        case GGML_OPT_BUILD_TYPE_OPT: {
            graph = opt_ctx->gb_opt;
        } break;
    }
    GGML_ASSERT(graph);

    if (opt_ctx->allocated_graph == graph) {
        opt_ctx->eval_ready = true;
        return true;
    }

    ggml_backend_sched_reset(opt_ctx->backend_sched); // clear allocation of previous graph

    if (opt_ctx->static_graphs) {
        ggml_init_params params = {
            /*.mem_size   =*/ graph->size*ggml_tensor_overhead() + ggml_graph_overhead_custom(graph->size, graph->grads),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_free(opt_ctx->ctx_copy);
        opt_ctx->ctx_copy = ggml_init(params);

        opt_ctx->allocated_graph_copy = dup_graph(opt_ctx->ctx_copy, graph);
    } else {
        opt_ctx->allocated_graph_copy = graph;
    }

    opt_ctx->refusal.clear();

    // A training graph with a node the device cannot run is refused BEFORE anything is allocated.
    // For inference the scheduler falls back to another backend; inside a training graph that
    // fallback is not contained (measured on the 5090 2026-10-06: a viewed SQR placed on the CPU
    // aborted the scheduler on a cache view pinned to CUDA0), and a kernel run on an input it does
    // not support aborts the whole process, the SERVING process when training runs in place.
    // supports_op stays the one place that knows what a backend can run; a training graph only
    // turns its "no" into a refused job instead of a fallback.
    if (backward) {
        ggml_backend_sched_t sched  = opt_ctx->backend_sched;
        ggml_backend_t       device = ggml_backend_sched_get_backend(sched, 0);
        if (device != nullptr) {
            ggml_cgraph * g = opt_ctx->allocated_graph_copy;
            for (int i = 0; i < ggml_graph_n_nodes(g); ++i) {
                ggml_tensor * node = ggml_graph_node(g, i);
                switch (node->op) {
                    case GGML_OP_NONE: case GGML_OP_VIEW: case GGML_OP_RESHAPE:
                    case GGML_OP_PERMUTE: case GGML_OP_TRANSPOSE:
                        continue; // metadata, no kernel
                    default:
                        break;
                }
                // Refuse only a node NO backend of the scheduler can run. A device "no" with
                // another backend's "yes" falls back as it always has: Metal has no GET_ROWS_BACK
                // and runs it on the CPU (the M5 2026-10-06, refused by the first version of this
                // check). supports_op is truthful, so a "yes" is a kernel that will not abort.
                bool runnable = false;
                for (int b = 0; b < ggml_backend_sched_get_n_backends(sched) && !runnable; ++b) {
                    runnable = ggml_backend_supports_op(ggml_backend_sched_get_backend(sched, b), node);
                }
                if (!runnable) {
                    const ggml_tensor * s0 = node->src[0];
                    opt_ctx->refusal = std::string("the training graph has a node no backend can run (")
                        + ggml_backend_name(device) + " included): " + ggml_op_desc(node) + " '" + node->name + "'"
                        + (s0 ? std::string(" on '") + s0->name + "'" + (ggml_is_contiguous(s0) ? "" : " (a non-contiguous view)") : std::string())
                        + "; nothing was allocated and serving is unaffected";
                    GGML_LOG_ERROR("%s: %s\n", __func__, opt_ctx->refusal.c_str());
                    return false;
                }
            }
        }
    }

    // A training graph that cannot fit must be refused BEFORE it is allocated. Attempting it is not
    // contained: on the 5090 (2026-09-27) a 75 GB graph's failed CUDA allocation spilled into host
    // memory, exhausted the machine's commit and aborted the continuum core beside it. Each
    // backend may grow by its device's free memory (capped by the caller's budget on GPUs: on
    // Windows/WDDM a CUDA device reports nearly the whole card free beside other processes) minus
    // allocator slack; the CPU device reports free system RAM, so host spill is covered too.
    {
        ggml_backend_sched_t sched = opt_ctx->backend_sched;
        const int n = ggml_backend_sched_get_n_backends(sched);
        std::vector<size_t> max_new(n, SIZE_MAX);
        std::vector<size_t> sizes(n, 0);
        for (int i = 0; i < n; ++i) {
            ggml_backend_dev_t dev = ggml_backend_get_device(ggml_backend_sched_get_backend(sched, i));
            if (dev == nullptr) {
                continue;
            }
            size_t free = 0, total = 0;
            ggml_backend_dev_memory(dev, &free, &total);
            // A backend with no memory of its own (BLAS reports free = total = 0: Accelerate
            // on a Mac, OpenBLAS anywhere) computes in HOST buffers, so its allowance is the
            // host's, as the CPU device reports it. With 0 the gate refused every training
            // graph on a Metal+BLAS build at the first window (the M5, 2026-10-05: "needs
            // 150.4 MiB more on BLAS, over the 0.0 MiB it may add") while 40 GB sat free.
            bool host_backed = false;
            if (total == 0) {
                for (int j = 0; j < n; ++j) {
                    ggml_backend_dev_t cpu = ggml_backend_get_device(ggml_backend_sched_get_backend(sched, j));
                    if (cpu != nullptr && ggml_backend_dev_type(cpu) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                        ggml_backend_dev_memory(cpu, &free, &total);
                        host_backed = true;
                        break;
                    }
                }
            }
            if (opt_ctx->alloc_budget > 0 && !host_backed && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                free = std::min(free, opt_ctx->alloc_budget);
            }
            const size_t margin = std::min<size_t>(free, 512u*1024*1024); // allocator slack
            max_new[i] = free - margin;
        }
        const bool ok = ggml_backend_sched_alloc_graph_admitted(sched, opt_ctx->allocated_graph_copy, max_new.data(), sizes.data(),
                opt_ctx->graph_allocation_callback, opt_ctx->graph_allocation_user_data);
        for (int i = 0; i < n; ++i) {
            ggml_backend_dev_t dev = ggml_backend_get_device(ggml_backend_sched_get_backend(sched, i));
            if (dev != nullptr && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                opt_ctx->peak_graph_bytes = std::max(opt_ctx->peak_graph_bytes, sizes[i]);
            }
        }
        if (!ok) {
            ggml_backend_sched_reset(sched);
            opt_ctx->allocated_graph = nullptr;
            opt_ctx->eval_ready      = false;
            opt_ctx->refusal = "optimizer workspace allocation was refused";
            return false;
        }
    }
    opt_ctx->allocated_graph = graph;

    // GGML_OPT_TOP=N: the graph's N largest tensors, nodes and the leaves it allocates (inputs, not
    // views or weights), where its memory goes
    if (const char * top = getenv("GGML_OPT_TOP")) {
        ggml_cgraph * g = opt_ctx->allocated_graph_copy;
        std::vector<std::pair<size_t, const ggml_tensor *>> rows;
        for (int i = 0; i < g->n_nodes; ++i) {
            if (g->nodes[i]->view_src == nullptr) {
                rows.emplace_back(ggml_nbytes(g->nodes[i]), g->nodes[i]);
            }
        }
        for (int i = 0; i < g->n_leafs; ++i) {
            const ggml_tensor * l = g->leafs[i];
            if (l->view_src == nullptr && (l->flags & GGML_TENSOR_FLAG_INPUT)) {
                rows.emplace_back(ggml_nbytes(l), l);
            }
        }
        std::sort(rows.begin(), rows.end(), [](const auto & x, const auto & y) { return x.first > y.first; });
        size_t sum = 0;
        for (const auto & r : rows) {
            sum += r.first;
        }
        GGML_LOG_INFO("%s: graph of %d nodes, %d leafs: its tensors sum to %.1f MiB, the peak so far %.1f MiB\n", __func__,
            g->n_nodes, g->n_leafs, sum/1048576.0, opt_ctx->peak_graph_bytes/1048576.0);
        const size_t n = std::min<size_t>(rows.size(), (size_t) atoi(top));
        for (size_t i = 0; i < n; ++i) {
            const ggml_tensor * t = rows[i].second;
            GGML_LOG_INFO("%s: top %2zu: %8.1f MiB %-12s %-6s [%lld,%lld,%lld,%lld] %s <- %s %s [%lld,%lld] | %s %s [%lld,%lld]\n", __func__, i,
                rows[i].first/1048576.0, ggml_op_desc(t), ggml_type_name(t->type), (long long) t->ne[0], (long long) t->ne[1],
                (long long) t->ne[2], (long long) t->ne[3], t->name,
                t->src[0] ? ggml_op_desc(t->src[0]) : "-", t->src[0] ? t->src[0]->name : "", t->src[0] ? (long long) t->src[0]->ne[0] : 0LL,
                t->src[0] ? (long long) t->src[0]->ne[1] : 0LL,
                t->src[1] ? ggml_op_desc(t->src[1]) : "-", t->src[1] ? t->src[1]->name : "", t->src[1] ? (long long) t->src[1]->ne[0] : 0LL,
                t->src[1] ? (long long) t->src[1]->ne[1] : 0LL);
        }
    }

    opt_ctx->eval_ready = true;
    return true;
}

bool ggml_opt_alloc_begin(ggml_opt_context_t opt_ctx, bool backward) {
    return opt_alloc(opt_ctx, backward, true);
}

bool ggml_opt_alloc(ggml_opt_context_t opt_ctx, bool backward) {
    return opt_alloc(opt_ctx, backward, false);
}

bool ggml_opt_alloc_cancel(ggml_opt_context_t opt_ctx) {
    if (!opt_ctx->allocation_pending) { return false; }
    const bool committed_boundary = opt_ctx->checkpoint_ready && opt_ctx->period_fresh && opt_ctx->opt_i == 0;
    opt_ctx->allocation_pending = false;
    if (opt_ctx->allocation_backward) { ggml_opt_reset(opt_ctx, false); }
    opt_disarm_evaluation(opt_ctx);
    opt_ctx->checkpoint_ready = committed_boundary;
    return true;
}

bool ggml_opt_can_prepare_restore(ggml_opt_context_t opt_ctx) {
    return opt_ctx && !opt_ctx->restore_preparation_failed && !opt_ctx->evaluation_attempted && !opt_ctx->restore_pending && !opt_ctx->allocation_pending && !opt_ctx->eval_ready &&
        opt_ctx->iter == 1 && opt_ctx->opt_i == 0 && opt_ctx->period_fresh &&
        opt_ctx->checkpoint_trusted && !opt_ctx->checkpoint_ready &&
        !opt_ctx->next_manual && !opt_ctx->next_extra_loss;
}

bool ggml_opt_alloc_for_restore(ggml_opt_context_t opt_ctx) {
    if (!ggml_opt_can_prepare_restore(opt_ctx)) { return false; }
    const bool allocated = ggml_opt_alloc(opt_ctx, true);
    // The caller may release its transient graph metadata as soon as this returns, on either
    // outcome. Never leave a rejected allocation pointing into that storage. Persistent parameter
    // and optimizer tensors retain their existing ownership; a failed attempt is teardown-only.
    opt_disarm_evaluation(opt_ctx);
    if (!opt_ctx->static_graphs) {
        opt_ctx->ctx_compute = nullptr;
        opt_ctx->inputs = nullptr;
        opt_ctx->outputs = nullptr;
        opt_ctx->output_slices.clear();
        opt_ctx->leaf_grads.clear();
        opt_ctx->next_grad_accs.clear();
    }
    opt_ctx->restore_preparation_failed = !allocated;
    opt_ctx->restore_pending = allocated;
    return allocated;
}

enum ggml_status ggml_opt_eval_step(ggml_opt_context_t opt_ctx, ggml_opt_result_t result,
        int max_nodes, bool * complete) {
    GGML_ASSERT(complete);
    *complete = false;
    const bool pending = ggml_backend_sched_graph_pending(opt_ctx->backend_sched);
    if (max_nodes < 0 || (pending && max_nodes == 0)) { return GGML_STATUS_FAILED; }
    GGML_ASSERT(opt_ctx->eval_ready);
    // a caller-driven step's loss is not scaled by 1/opt_period (ggml_opt_build): recorded as if it
    // were, so the result's reader (which multiplies a per-datapoint loss by opt_period) reports it right
    const bool manual = opt_ctx->next_manual;
    if (!pending && opt_ctx->allocated_graph == opt_ctx->gb_opt) {
        const ggml_opt_optimizer_params & opt_pars = opt_ctx->get_opt_pars(opt_ctx->get_opt_pars_ud);

        switch (opt_ctx->optimizer) {
            case GGML_OPT_OPTIMIZER_TYPE_ADAMW: {
                GGML_ASSERT(opt_pars.adamw.alpha > 0.0f);
                GGML_ASSERT(opt_pars.adamw.beta1 >= 0.0f);
                GGML_ASSERT(opt_pars.adamw.beta1 <= 1.0f);
                GGML_ASSERT(opt_pars.adamw.beta2 >= 0.0f);
                GGML_ASSERT(opt_pars.adamw.beta2 <= 1.0f);
                GGML_ASSERT(opt_pars.adamw.eps >= 0.0f);
                GGML_ASSERT(opt_pars.adamw.wd >= 0.0f);
                GGML_ASSERT(opt_pars.adamw.wd <= 1.0f);

                // beta1, beta2 after applying warmup
                const float beta1h = 1.0f / (1.0f - powf(opt_pars.adamw.beta1, opt_ctx->iter));
                const float beta2h = 1.0f / (1.0f - powf(opt_pars.adamw.beta2, opt_ctx->iter));

                float * adamw_par_data = ggml_get_data_f32(opt_ctx->opt_step_params);
                adamw_par_data[0] = opt_pars.adamw.alpha;
                adamw_par_data[1] = opt_pars.adamw.beta1;
                adamw_par_data[2] = opt_pars.adamw.beta2;
                adamw_par_data[3] = opt_pars.adamw.eps;
                adamw_par_data[4] = opt_pars.adamw.wd;
                adamw_par_data[5] = beta1h;
                adamw_par_data[6] = beta2h;
            } break;
            case GGML_OPT_OPTIMIZER_TYPE_SGD: {
                GGML_ASSERT(opt_pars.sgd.alpha > 0.0f);
                GGML_ASSERT(opt_pars.sgd.wd >= 0.0f);
                GGML_ASSERT(opt_pars.sgd.wd <= 1.0f);
                float * sgd = ggml_get_data_f32(opt_ctx->opt_step_params);
                sgd[0] = opt_pars.sgd.alpha;
                sgd[1] = opt_pars.sgd.wd;
            } break;
            default:
                GGML_ABORT("fatal error");
        }
    }

    opt_ctx->evaluation_attempted = true;
    opt_ctx->checkpoint_ready = false;
    bool graph_complete = max_nodes == 0;
    const enum ggml_status status = max_nodes == 0
        ? ggml_backend_sched_graph_compute(opt_ctx->backend_sched, opt_ctx->allocated_graph_copy)
        : ggml_backend_sched_graph_step(opt_ctx->backend_sched, opt_ctx->allocated_graph_copy, max_nodes, &graph_complete);
    if (status == GGML_STATUS_SUCCESS && !graph_complete) { return status; }
    opt_ctx->checkpoint_trusted &= status == GGML_STATUS_SUCCESS;
    opt_ctx->checkpoint_ready = opt_ctx->checkpoint_trusted && opt_ctx->allocated_graph == opt_ctx->gb_opt;
    if (status != GGML_STATUS_SUCCESS) {
        // the step's gradients (and the optimizer update inside this graph) were computed on
        // memory the backend says it did not have: the run must stop, never continue on them
        opt_ctx->refusal = std::string("the backend failed to compute the training graph (") + ggml_status_to_string(status)
            + "): this step's gradients are not trusted, so the run stopped; parameter effects are uncertain";
        GGML_LOG_ERROR("%s: %s\n", __func__, opt_ctx->refusal.c_str());
        // Partial graph mutations cannot be published as an optimizer commit.
        if (!ggml_backend_sched_graph_pending(opt_ctx->backend_sched)) { opt_disarm_evaluation(opt_ctx); }
        return status;
    }
    opt_ctx->iter += opt_ctx->allocated_graph == opt_ctx->gb_opt;
    if (opt_ctx->static_steps) { *opt_ctx->static_steps = opt_ctx->iter - 1; } // the block carries its committed steps
    opt_ctx->opt_i = (opt_ctx->opt_i + 1) % opt_ctx->opt_period;
    if (opt_ctx->allocated_graph == opt_ctx->gb_opt) {
        opt_ctx->period_fresh = true;
    } else if (opt_ctx->allocated_graph == opt_ctx->gb_grad) {
        opt_ctx->period_fresh = false;
    }
    opt_disarm_evaluation(opt_ctx);
    *complete = true;

    if (!result) {
        return GGML_STATUS_SUCCESS;
    }

    if (result->ndata == 0) {
        result->loss_per_datapoint = opt_ctx->loss_per_datapoint;
        result->opt_period         = opt_ctx->opt_period;
    } else {
        GGML_ASSERT(result->loss_per_datapoint == opt_ctx->loss_per_datapoint);
        GGML_ASSERT(result->opt_period         == opt_ctx->opt_period);
    }

    const int64_t ndata = ggml_opt_output_rows(opt_ctx);
    result->ndata += ndata;
    result->ndata_batch.push_back(ndata);

    GGML_ASSERT(ggml_is_scalar(opt_ctx->loss));
    GGML_ASSERT(opt_ctx->loss->type == GGML_TYPE_F32);
    float loss;
    ggml_backend_tensor_get(opt_ctx->loss, &loss, 0, ggml_nbytes(opt_ctx->loss));
    result->loss.push_back(manual && opt_ctx->loss_per_datapoint ? loss / opt_ctx->opt_period : loss);

    if (opt_ctx->pred) {
        GGML_ASSERT(opt_ctx->pred->type == GGML_TYPE_I32);
        std::vector<int32_t> pred(ndata);
        ggml_backend_tensor_get(opt_ctx->pred, pred.data(), 0, ggml_nbytes(opt_ctx->pred));
        result->pred.insert(result->pred.end(), pred.begin(), pred.end());
    }

    if (!opt_ctx->ncorrect || result->ncorrect < 0) {
        result->ncorrect = -1;
        return GGML_STATUS_SUCCESS;
    }

    GGML_ASSERT(ggml_is_scalar(opt_ctx->ncorrect));
    GGML_ASSERT(opt_ctx->ncorrect->type == GGML_TYPE_I64);
    int64_t ncorrect;
    ggml_backend_tensor_get(opt_ctx->ncorrect, &ncorrect, 0, ggml_nbytes(opt_ctx->ncorrect));
    result->ncorrect += ncorrect;
    return GGML_STATUS_SUCCESS;
}

void ggml_opt_eval(ggml_opt_context_t opt_ctx, ggml_opt_result_t result) {
    bool complete = false;
    ggml_opt_eval_step(opt_ctx, result, 0, &complete);
}

// ====== High-Level Functions ======

void ggml_opt_epoch(
        ggml_opt_context_t      opt_ctx,
        ggml_opt_dataset_t      dataset,
        ggml_opt_result_t       result_train,
        ggml_opt_result_t       result_eval,
        int64_t                 idata_split,
        ggml_opt_epoch_callback callback_train,
        ggml_opt_epoch_callback callback_eval) {
    GGML_ASSERT(ggml_opt_static_graphs(opt_ctx) && "ggml_opt_epoch requires static graphs");
    struct ggml_tensor * inputs = ggml_opt_inputs(opt_ctx);
    struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
    struct ggml_tensor * data   = ggml_opt_dataset_data(dataset);
    GGML_ASSERT(data->ne[0] == inputs->ne[0]);

    const int64_t ndata       =   data->ne[1];
    const int64_t ndata_batch = inputs->ne[1];

    GGML_ASSERT(data->ne[1] % inputs->ne[1] == 0);
    const int64_t nbatches = ndata/ndata_batch;

    idata_split = idata_split < 0 ? ndata : idata_split;
    GGML_ASSERT(idata_split % ndata_batch == 0);
    const int64_t ibatch_split = idata_split / ndata_batch;

    int64_t ibatch = 0;
    int64_t t_loop_start = ggml_time_us();
    for (; ibatch < ibatch_split; ++ibatch) {
        GGML_ASSERT(ggml_opt_alloc(opt_ctx, /*backward =*/ true) && "the training graph does not fit in device memory");
        ggml_opt_dataset_get_batch(dataset, inputs, labels, ibatch);
        ggml_opt_eval(opt_ctx, result_train);
        if (callback_train) {
            callback_train(true, opt_ctx, dataset, result_train, ibatch+1, ibatch_split, t_loop_start);
        }
    }
    t_loop_start = ggml_time_us();
    for (; ibatch < nbatches; ++ibatch) {
        GGML_ASSERT(ggml_opt_alloc(opt_ctx, /*backward =*/ false) && "the evaluation graph does not fit in device memory");
        ggml_opt_dataset_get_batch(dataset, inputs, labels, ibatch);
        ggml_opt_eval(opt_ctx, result_eval);
        if (callback_eval) {
            callback_eval(false, opt_ctx, dataset, result_eval, ibatch+1-ibatch_split, nbatches-ibatch_split, t_loop_start);
        }
    }
}

void ggml_opt_epoch_callback_progress_bar(
        bool               train,
        ggml_opt_context_t opt_ctx,
        ggml_opt_dataset_t dataset,
        ggml_opt_result_t  result,
        int64_t            ibatch,
        int64_t            ibatch_max,
        int64_t            t_start_us) {
    fprintf(stderr, "%s[", train ? "train: " : "val:   ");

    // The progress bar consists of partially filled blocks, unicode has 8 separate fill levels.
    constexpr int64_t bar_length = 8;
    const int64_t ibatch8 = 8 * ibatch;
    for (int64_t j = 0; j < bar_length; ++j) {
        if        (ibatch_max * (8*j + 8) / bar_length < ibatch8) {
            fprintf(stderr, "\u2588"); // full block
        } else if (ibatch_max * (8*j + 7) / bar_length < ibatch8) {
            fprintf(stderr, "\u2589"); // 7/8 filled
        } else if (ibatch_max * (8*j + 6) / bar_length < ibatch8) {
            fprintf(stderr, "\u258A"); // 6/8 filled
        } else if (ibatch_max * (8*j + 5) / bar_length < ibatch8) {
            fprintf(stderr, "\u258B"); // 5/8 filled
        } else if (ibatch_max * (8*j + 4) / bar_length < ibatch8) {
            fprintf(stderr, "\u258C"); // 4/8 filled
        } else if (ibatch_max * (8*j + 3) / bar_length < ibatch8) {
            fprintf(stderr, "\u258D"); // 3/8 filled
        } else if (ibatch_max * (8*j + 2) / bar_length < ibatch8) {
            fprintf(stderr, "\u258E"); // 2/8 filled
        } else if (ibatch_max * (8*j + 1) / bar_length < ibatch8) {
            fprintf(stderr, "\u258F"); // 1/8 filled
        } else {
            fprintf(stderr, " ");
        }
    }

    const int64_t batch_size = ggml_opt_inputs(opt_ctx)->ne[1];
    const int64_t idata      = ibatch*batch_size;
    const int64_t idata_max  = ibatch_max*batch_size;

    double loss;
    double loss_unc;
    ggml_opt_result_loss(result, &loss, &loss_unc);

    double accuracy;
    double accuracy_unc;
    ggml_opt_result_accuracy(result, &accuracy, &accuracy_unc);

    const int64_t t_ibatch_us = ggml_time_us() - t_start_us;
    int64_t t_ibatch_s = t_ibatch_us / 1000000;
    const int64_t t_ibatch_h = t_ibatch_s / 3600;
    t_ibatch_s -= t_ibatch_h * 3600;
    const int64_t t_ibatch_m = t_ibatch_s / 60;
    t_ibatch_s -= t_ibatch_m * 60;

    const int64_t t_eta_us = t_ibatch_us * (ibatch_max - ibatch)/ibatch;
    int64_t t_eta_s = t_eta_us / 1000000;
    const int64_t t_eta_h = t_eta_s / 3600;
    t_eta_s -= t_eta_h * 3600;
    const int64_t t_eta_m = t_eta_s / 60;
    t_eta_s -= t_eta_m * 60;

    fprintf(stderr, "] data=%07" PRId64 "/%07" PRId64 " loss=%.5lf±%.5lf acc=%.2lf±%.2lf%% "
            "t=%02" PRId64 ":%02" PRId64 ":%02" PRId64 " ETA=%02" PRId64 ":%02" PRId64 ":%02" PRId64 " \r",
            idata, idata_max, loss, loss_unc, 100.0*accuracy, 100.0*accuracy_unc,
            t_ibatch_h, t_ibatch_m, t_ibatch_s, t_eta_h, t_eta_m, t_eta_s);
    if (ibatch == ibatch_max) {
        fprintf(stderr, "\n");
    }
    fflush(stderr);

    GGML_UNUSED(dataset);
}

void ggml_opt_fit(
        ggml_backend_sched_t            backend_sched,
        ggml_context                  * ctx_compute,
        ggml_tensor                   * inputs,
        ggml_tensor                   * outputs,
        ggml_opt_dataset_t              dataset,
        enum ggml_opt_loss_type         loss_type,
        enum ggml_opt_optimizer_type    optimizer,
        ggml_opt_get_optimizer_params   get_opt_pars,
        int64_t                         nepoch,
        int64_t                         nbatch_logical,
        float                           val_split,
        bool                            silent) {
    ggml_time_init();
    const int64_t t_start_us = ggml_time_us();

    const int64_t ndata           = ggml_opt_dataset_data(dataset)->ne[1];
    const int64_t nbatch_physical = inputs->ne[1];
    GGML_ASSERT(ndata          % nbatch_logical  == 0);
    GGML_ASSERT(nbatch_logical % nbatch_physical == 0);

    const int64_t opt_period       = nbatch_logical / nbatch_physical;
    const int64_t nbatches_logical = ndata / nbatch_logical;

    GGML_ASSERT(val_split >= 0.0f);
    GGML_ASSERT(val_split <  1.0f);
    const int64_t ibatch_split = int64_t(((1.0f - val_split) * nbatches_logical)) * opt_period; // train <-> val split index (physical)
    const int64_t idata_split  = ibatch_split * nbatch_physical;

    int64_t epoch = 1;

    ggml_opt_params params = ggml_opt_default_params(backend_sched, loss_type);
    params.ctx_compute     = ctx_compute;
    params.inputs          = inputs;
    params.outputs         = outputs;
    params.opt_period      = opt_period;
    params.get_opt_pars    = get_opt_pars;
    params.get_opt_pars_ud = &epoch;
    params.optimizer       = optimizer;
    ggml_opt_context_t opt_ctx = ggml_opt_init(params);

    // Shuffling the data is generally useful but there is only a point if not all data is used in a single batch.
    if (nbatch_logical < ndata) {
        ggml_opt_dataset_shuffle(opt_ctx, dataset, -1); // Shuffle all data (train + validation).
    }

    ggml_opt_result_t result_train = ggml_opt_result_init();
    ggml_opt_result_t result_val   = ggml_opt_result_init();

    ggml_opt_epoch_callback epoch_callback = silent ? nullptr : ggml_opt_epoch_callback_progress_bar;

    for (; epoch <= nepoch; ++epoch) {
        if (nbatch_logical < idata_split) {
            ggml_opt_dataset_shuffle(opt_ctx, dataset, idata_split);
        }

        ggml_opt_result_reset(result_train);
        ggml_opt_result_reset(result_val);

        if (!silent) {
            fprintf(stderr, "%s: epoch %04" PRId64 "/%04" PRId64 ":\n", __func__, epoch, nepoch);
        }
        ggml_opt_epoch(opt_ctx, dataset, result_train, result_val, idata_split, epoch_callback, epoch_callback);
        if (!silent) {
            fprintf(stderr, "\n");
        }
    }

    if (!silent) {
        int64_t t_total_s = (ggml_time_us() - t_start_us) / 1000000;
        const int64_t t_total_h = t_total_s / 3600;
        t_total_s -= t_total_h * 3600;
        const int64_t t_total_m = t_total_s / 60;
        t_total_s -= t_total_m * 60;
        fprintf(stderr, "%s: training took %02" PRId64 ":%02" PRId64 ":%02" PRId64 "\n", __func__, t_total_h, t_total_m, t_total_s);
    }

    ggml_opt_free(opt_ctx);
    ggml_opt_result_free(result_train);
    ggml_opt_result_free(result_val);
}

enum ggml_opt_optimizer_type ggml_opt_context_optimizer_type(ggml_opt_context_t c) {
    return c->optimizer;
}

GGML_API const char * ggml_opt_optimizer_name(enum ggml_opt_optimizer_type o) {
    switch (o) {
        case GGML_OPT_OPTIMIZER_TYPE_ADAMW:
            return "adamw";
        case GGML_OPT_OPTIMIZER_TYPE_SGD:
            return "sgd";
        default:
            return "undefined";
    };
}

const char * ggml_opt_refusal(ggml_opt_context_t opt_ctx) {
    return opt_ctx->refusal.c_str();
}
