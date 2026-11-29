// what this catches: a learn entry reaching the training graph with base weights in a repacked CPU
// buffer (CPU_REPACK). The backward has no backend for a node that reads such a weight, and the
// scheduler asserts (GGML_ASSERT(*cur_backend_id != -1) in ggml_backend_sched_split_graph): the
// IntelMac crash-looped on continuum c15004444 (2026-11-29) when its trainer reached
// llama_opt_measure_shadow_graph, the entry the core calls directly with no server check before it.
// The engine must refuse by name at every entry, and only when a weight is actually repacked.
//
//   test-learn-refuses-repacked -m stories15M-q4_0.gguf
//
// Loads the model twice on the CPU: with extra buffer types (the default) and with --no-repack.

#include "arg.h"
#include "common.h"
#include "llama.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>

static void count_bytes(const llama_adapter_lora *, const char *, const char *, const char *, size_t bytes, bool, void * ud) {
    *static_cast<size_t *>(ud) += bytes;
}

// the measure never steps, so the step size is never read
static ggml_opt_optimizer_params sgd_pars(void * ud) {
    return ggml_opt_get_default_optimizer_params(ud);
}

// one load: whether the engine reports repacked weights, and whether every learn entry agrees
static bool check(common_params params, bool no_repack, bool * repacked_out) {
    params.no_extra_bufts = no_repack;
    params.n_gpu_layers   = 0; // weights stay on the CPU, where the extra buffer types apply
    auto mparams = common_model_params_to_llama(params);
    llama_model * model = llama_model_load_from_file(params.model.path.c_str(), mparams);
    if (model == nullptr) {
        fprintf(stderr, "FAIL: model did not load\n");
        return false;
    }
    const bool repacked = llama_model_weights_repacked(model);
    *repacked_out = repacked;

    const std::string init = "test-learn-refuses-repacked." +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".gguf";
    bool ok = common_lora_write_fresh(model, init, 8, 16, { "attn_q", "attn_v" }, 42);
    llama_adapter_lora * adapter = ok ? llama_adapter_lora_init(model, init.c_str()) : nullptr;
    std::remove(init.c_str());
    llama_context_params cparams = common_context_params_to_llama(params);
    cparams.n_ctx = 256;
    llama_context * ctx = adapter ? llama_init_from_model(model, cparams) : nullptr;
    float scale = 1.0f;
    ok = ctx != nullptr && llama_set_adapters_lora(ctx, &adapter, 1, &scale) == 0;
    if (!ok) {
        fprintf(stderr, "FAIL: could not attach a fresh shadow\n");
    }

    llama_opt_params lopt{};
    lopt.param_filter   = llama_opt_param_filter_all;
    lopt.get_opt_pars   = sgd_pars;
    lopt.optimizer_type = GGML_OPT_OPTIMIZER_TYPE_SGD;
    lopt.adapter        = adapter;

    // the core's entry (core/llama/learn_boundary.cpp): a whole-reply commit graph, measured dry
    size_t bytes = 0;
    const bool measured = ok && llama_opt_measure_shadow_graph(ctx, lopt, 16, 64, count_bytes, &bytes);
    const char * why = ctx ? llama_opt_failure(ctx) : nullptr;
    const bool named = why != nullptr && strstr(why, "CPU_REPACK") != nullptr;
    if (ok && repacked && (measured || !named)) {
        fprintf(stderr, "FAIL: repacked weights were not refused by name at the measure (failure: %s)\n", why ? why : "none");
        ok = false;
    }
    if (ok && !repacked && named) {
        fprintf(stderr, "FAIL: standard-layout weights were refused as repacked\n");
        ok = false;
    }
    // the optimizer's own entry refuses alike
    if (ok && repacked) {
        const bool inited = llama_opt_init(ctx, model, lopt);
        why = llama_opt_failure(ctx);
        if (inited || why == nullptr || strstr(why, "CPU_REPACK") == nullptr) {
            fprintf(stderr, "FAIL: llama_opt_init accepted repacked weights\n");
            ok = false;
        }
    }
    fprintf(stderr, "%s: repacked=%d measured=%d failure=%s\n", no_repack ? "--no-repack" : "default",
            repacked, measured, why ? why : "none");

    if (ctx) { llama_free(ctx); }
    if (adapter) { llama_adapter_lora_free(adapter); }
    llama_model_free(model);
    return ok;
}

int main(int argc, char ** argv) {
    common_params params;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    llama_backend_init();
    bool repacked_default = false;
    bool repacked_off     = false;
    bool ok = check(params, false, &repacked_default);
    ok = check(params, true, &repacked_off) && ok;
    if (repacked_off) {
        fprintf(stderr, "FAIL: --no-repack still reported repacked weights\n");
        ok = false;
    }
    llama_backend_free();
    fprintf(stderr, "%s\n", ok ? "OK" : "FAILED");
    return ok ? 0 : 1;
}
