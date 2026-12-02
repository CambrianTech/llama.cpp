// Continuum: see ggml-opt-backend-check.h.
#include "ggml-opt-backend-check.h"

#include "ggml.h"

static std::string shape_of(const ggml_tensor * t) {
    return std::string(ggml_type_name(t->type)) + "[" + std::to_string(t->ne[0]) + "," + std::to_string(t->ne[1]) + "," +
        std::to_string(t->ne[2]) + "," + std::to_string(t->ne[3]) + (ggml_is_contiguous(t) ? "]" : "] non-contiguous");
}

bool ggml_opt_graph_runs(ggml_backend_sched_t sched, struct ggml_cgraph * graph, std::string & refusal) {
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        ggml_tensor * node = ggml_graph_node(graph, i);
        if (node->buffer || node->view_src || ggml_is_empty(node)) { continue; }
        bool runs = false;
        for (int b = 0; b < ggml_backend_sched_get_n_backends(sched) && !runs; ++b) {
            runs = ggml_backend_supports_op(ggml_backend_sched_get_backend(sched, b), node);
        }
        if (runs) { continue; }
        std::string operands;
        for (int s = 0; s < GGML_MAX_SRC && node->src[s]; ++s) {
            const char * buft = node->src[s]->buffer ? ggml_backend_buft_name(ggml_backend_buffer_get_type(node->src[s]->buffer)) : "unplaced";
            operands += std::string(s ? ", " : "") + "src" + std::to_string(s) + " " + shape_of(node->src[s]) + " in " + buft;
        }
        refusal = std::string("the learning graph's ") + ggml_op_desc(node) + " -> " + shape_of(node) + " (" + operands +
            ") runs on no backend this engine holds";
        return false;
    }
    return true;
}
