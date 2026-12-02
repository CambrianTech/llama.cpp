// Continuum: whether every op of a learning graph runs on some backend of its scheduler, checked before
// the split. Kept beside ggml-opt.cpp so upstream's optimizer merges without touching it; reached by the
// one-line hook ggml_opt_graph_runs in ggml_opt_measure_alloc.
#pragma once

#include "ggml-backend.h"

#include <string>

// True when every node of `graph` is placed (a buffer, a view) or some backend of `sched` supports it.
// Otherwise false, with `refusal` naming the node's op and every operand's type and shape: the IntelMac's
// CPU-only core crash-looped at the split's assert on a seat measure whose OUT_PROD read q4_K weights
// repacked into a CPU extra buffer, which supports matmul only (2026-12-02).
bool ggml_opt_graph_runs(ggml_backend_sched_t sched, struct ggml_cgraph * graph, std::string & refusal);
