// The per-node launch floor of a backend: a graph of N tiny dependent ops (each a scale of a 32-float
// tensor, so no kernel does measurable work), timed end to end, repeated. Prints microseconds per node.
// usage: dispatch-floor <backend name, e.g. Metal|MTL0|CPU> [n_nodes=3939] [repeats=20]
// build (against a built tree): c++ -std=c++17 -O2 tools/dispatch-floor/dispatch-floor.cpp -Iggml/include -Lbuild/bin -lggml -lggml-base -Wl,-rpath,$PWD/build/bin -o dispatch-floor
// IntelMac reference, 2026-12-04: Radeon Pro 560X 1.84 us/node (3939 dependent empty scales), CPU 0.06 us/node.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <backend> [n_nodes] [repeats]\n", argv[0]); return 1; }
    const int n_nodes = argc > 2 ? atoi(argv[2]) : 3939;
    const int repeats = argc > 3 ? atoi(argv[3]) : 20;

    ggml_backend_load_all();
    ggml_backend_t backend = ggml_backend_init_by_name(argv[1], nullptr);
    if (!backend) { fprintf(stderr, "no backend %s\n", argv[1]); return 1; }

    ggml_init_params ip = { ggml_tensor_overhead() * (size_t) (n_nodes + 2) + ggml_graph_overhead_custom(n_nodes + 2, false), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 32);
    ggml_set_input(x);
    ggml_tensor * cur = x;
    for (int i = 0; i < n_nodes; ++i) cur = ggml_scale(ctx, cur, 1.0f);   // each node depends on the last: no concurrency
    ggml_set_output(cur);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, n_nodes + 2, false);
    ggml_build_forward_expand(gf, cur);

    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!ggml_gallocr_alloc_graph(alloc, gf)) { fprintf(stderr, "alloc failed\n"); return 1; }
    std::vector<float> in(32, 1.0f);
    ggml_backend_tensor_set(x, in.data(), 0, sizeof(float) * 32);

    ggml_backend_graph_compute(backend, gf); // warm-up: pipelines compiled, buffers resident
    ggml_backend_synchronize(backend);

    double best = 1e30, sum = 0;
    for (int r = 0; r < repeats; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        ggml_backend_graph_compute(backend, gf);
        ggml_backend_synchronize(backend);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        best = us < best ? us : best; sum += us;
    }
    printf("%s: %d dependent nodes: best %.2f ms, mean %.2f ms -> %.2f us/node (best), %.2f us/node (mean)\n",
           ggml_backend_name(backend), ggml_graph_n_nodes(gf), best/1000, sum/repeats/1000, best/ggml_graph_n_nodes(gf), sum/repeats/ggml_graph_n_nodes(gf));

    ggml_gallocr_free(alloc); ggml_free(ctx); ggml_backend_free(backend);
    return 0;
}
