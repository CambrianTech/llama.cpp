// Continuum (MIND-PARTS.md §8c, "Learning in place"): a lesson whose labelled rows ride ordinary
// llama_decode batches beside every other row. Nothing learning-only runs: the step's own graph adds
// the loss and the backward for its labelled rows (opt_ubatch), each ubatch's gradient weighted by its
// share of the lesson, and the ubatch that completes the lesson commits one optimizer step.

#include "llama-context.h"

#include "ggml-opt.h"

bool llama_context::opt_lesson(int64_t n_labels) {
    if (n_labels < 0) {
        opt_fail("a lesson's labelled rows cannot be negative");
        return false;
    }
    if (opt_ctx == nullptr) {
        opt_fail("a lesson needs an initialized optimizer (llama_opt_init)");
        return false;
    }
    if (opt_reply || opt_walk_active != nullptr) {
        opt_fail("a live reply or walk owns the optimizer; a lesson waits for it to finish");
        return false;
    }
    if (n_labels == 0) {
        // cancel: whatever the open lesson accumulated is dropped, nothing commits, the moments stay
        ggml_opt_reset(opt_ctx, /*optimizer =*/ false);
        opt_lesson_open       = false;
        opt_learn_labels      = 0;
        opt_learn_labels_done = 0;
        return true;
    }
    if (opt_lesson_open) {
        opt_fail("a lesson is already open: it completes, or is cancelled first");
        return false;
    }
    opt_lesson_open       = true;
    opt_learn_labels      = n_labels;
    opt_learn_labels_done = 0;
    return true;
}

// a decode's labelled rows inside an open lesson, admitted whole before any of its ubatches steps: false when they
// run past what it declared
bool llama_context::opt_lesson_admits(int64_t n_labels) const {
    return !opt_lesson_open || opt_learn_labels_done + n_labels <= opt_learn_labels;
}

// a ubatch's lesson rows whose step evaluated: counted now, so a refused or failed step leaves the lesson as it was;
// the ubatch that completed the lesson took its step, and the next labelled rows start another
void llama_context::opt_lesson_evaluated(int64_t n_labels) {
    if (!opt_lesson_open || n_labels == 0) {
        return;
    }
    opt_learn_labels_done += n_labels;
    if (opt_learn_labels_done >= opt_learn_labels) {
        opt_lesson_open       = false;
        opt_learn_labels      = 0;
        opt_learn_labels_done = 0;
    }
}

bool llama_opt_lesson(llama_context * ctx, int64_t n_labels) {
    return ctx->opt_lesson(n_labels);
}
