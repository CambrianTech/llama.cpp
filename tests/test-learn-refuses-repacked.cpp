// what this catches: a learn entry reaching the training graph with base weights in a CPU extra
// buffer type (CPU_REPACK, AMX, KLEIDIAI, ...). The backward has no backend for a node that reads such
// a weight, and the scheduler asserts (GGML_ASSERT(*cur_backend_id != -1) in
// ggml_backend_sched_split_graph): the IntelMac crash-looped on continuum c15004444 (2026-11-29) when
// its trainer reached llama_opt_measure_shadow_graph, the entry the core calls directly with no
// server check before it. The engine must refuse by name at every entry, and only then.
//
//   LEARN_EXPECT_EXTRA_BUFT=required test-learn-refuses-repacked -m stories15M-q4_0.gguf
//
// The reproducer: a Q4_0 model at -ngl 0. Where the runner declares its CPU build repacks it
// (required), the default load MUST place a weight in an extra buffer type and every learn entry must
// refuse naming that type. Where it declares it does not (absent), the default load must hold none and
// measure positive bytes. The --no-repack load MUST measure successfully everywhere.

#include "arg.h"
#include "common.h"
#include "llama.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

static void count_bytes(const llama_adapter_lora *, const char *, const char *, const char *, size_t bytes, bool, void * ud) {
    *static_cast<size_t *>(ud) += bytes;
}

// the measure never steps, so the step size is never read
static ggml_opt_optimizer_params sgd_pars(void * ud) {
    return ggml_opt_get_default_optimizer_params(ud);
}

static bool names(const char * why, const char * buft) {
    return why != nullptr && buft != nullptr && strstr(why, buft) != nullptr;
}

// one load at -ngl 0; `repack` selects the default extra buffer types or --no-repack
static bool check(common_params params, bool repack, bool expect_extra) {
    const char * load = repack ? "default" : "--no-repack";
    params.no_extra_bufts = !repack;
    params.n_gpu_layers   = 0; // weights stay on the CPU, where the extra buffer types apply
    auto mparams = common_model_params_to_llama(params);
    llama_model * model = llama_model_load_from_file(params.model.path.c_str(), mparams);
    if (model == nullptr) {
        fprintf(stderr, "FAIL %s: model did not load\n", load);
        return false;
    }
    const char * buft = llama_model_weights_extra_buft(model);
    bool ok = true;
    // this load must refuse only where the runner declared it repacks (LEARN_EXPECT_EXTRA_BUFT)
    const bool refuse_expected = repack && expect_extra;
    if (refuse_expected && buft == nullptr) {
        fprintf(stderr, "FAIL default: no weight landed in a CPU extra buffer type, so the refusal is never exercised\n");
        ok = false;
    }
    if (!refuse_expected && buft != nullptr) {
        fprintf(stderr, "FAIL %s: a weight sits in %s where the standard layout was declared\n", load, buft);
        ok = false;
    }

    const std::string init = "test-learn-refuses-repacked." +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".gguf";
    const bool written = common_lora_write_fresh(model, init, 8, 16, { "attn_q", "attn_v" }, 42);
    llama_adapter_lora * adapter = written ? llama_adapter_lora_init(model, init.c_str()) : nullptr;
    std::remove(init.c_str());
    llama_context_params cparams = common_context_params_to_llama(params);
    cparams.n_ctx = 256;
    llama_context * ctx = adapter ? llama_init_from_model(model, cparams) : nullptr;
    float scale = 1.0f;
    if (ctx == nullptr || llama_set_adapters_lora(ctx, &adapter, 1, &scale) != 0) {
        fprintf(stderr, "FAIL %s: could not attach a fresh shadow\n", load);
        ok = false;
    }

    llama_opt_params lopt{};
    lopt.param_filter   = llama_opt_param_filter_all;
    lopt.get_opt_pars   = sgd_pars;
    lopt.optimizer_type = GGML_OPT_OPTIMIZER_TYPE_SGD;
    lopt.adapter        = adapter;

    // the core's entry (core/llama/learn_boundary.cpp): a whole-reply commit graph, measured dry
    size_t bytes = 0;
    const bool measured = ok && llama_opt_measure_shadow_graph(ctx, lopt, 16, 64, count_bytes, &bytes);
    const std::string measure_why = ctx && llama_opt_failure(ctx) ? llama_opt_failure(ctx) : "";
    if (ok && refuse_expected && (measured || !names(measure_why.c_str(), buft))) {
        fprintf(stderr, "FAIL default: the measure was not refused naming %s (failure: %s)\n", buft, measure_why.c_str());
        ok = false;
    }
    if (ok && !refuse_expected && (!measured || bytes == 0)) {
        fprintf(stderr, "FAIL %s: the standard-layout measure did not succeed (failure: %s, %zu bytes)\n", load, measure_why.c_str(), bytes);
        ok = false;
    }
    // the optimizer's own entry refuses alike
    std::string init_why;
    if (ok && refuse_expected) {
        const bool inited = llama_opt_init(ctx, model, lopt);
        init_why = llama_opt_failure(ctx) ? llama_opt_failure(ctx) : "";
        if (inited || !names(init_why.c_str(), buft)) {
            fprintf(stderr, "FAIL default: llama_opt_init was not refused naming %s (failure: %s)\n", buft, init_why.c_str());
            ok = false;
        }
    }
    fprintf(stderr, "%s: extra_buft=%s measured=%d bytes=%zu measure_failure=%s init_failure=%s\n", load,
            buft ? buft : "none", measured, bytes, measure_why.c_str(), init_why.c_str());

    if (ctx) { llama_free(ctx); }
    if (adapter) { llama_adapter_lora_free(adapter); }
    llama_model_free(model);
    return ok;
}

int main(int argc, char ** argv) {
    // what the runner's CPU build does with the reproducer, declared by whoever provisions the runner and
    // never read from the predicate under test: "required" (its default load repacks, so every entry must
    // refuse) or "absent" (it does not, so its default load is a standard-layout control that must measure)
    const char * expect = getenv("LEARN_EXPECT_EXTRA_BUFT");
    const bool required = expect != nullptr && strcmp(expect, "required") == 0;
    if (!required && (expect == nullptr || strcmp(expect, "absent") != 0)) {
        fprintf(stderr, "FAIL: set LEARN_EXPECT_EXTRA_BUFT=required or =absent for this runner's CPU build\n");
        return 1;
    }
    common_params params;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    llama_backend_init();
    bool ok = check(params, true, required);
    ok = check(params, false, false) && ok;
    llama_backend_free();
    fprintf(stderr, "%s\n", ok ? "OK" : "FAILED");
    return ok ? 0 : 1;
}
