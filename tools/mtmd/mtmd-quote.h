#pragma once

// Continuum fork (card ea0cc485): a projector's needs, priced without serving it. A C view over
// mtmd_get_memory_usage (C++ only, a std::map): the most tokens one image becomes, whether those
// tokens must decode in one micro-batch (non-causal attention), and the bytes the projector holds
// on host and device. A serving lane sizes its window and micro-batch from these, never a constant.

#include "mtmd.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct mtmd_mmproj_quote {
    int32_t  image_max_tokens; // the dynamic-resolution cap; -1 for a projector without one (its count is per image, see mtmd_init_for_counting)
    bool     use_non_causal;
    uint64_t host_bytes;
    uint64_t device_bytes;
};

// False when the projector cannot be opened; `out` is untouched then.
MTMD_API bool mtmd_quote_mmproj(const char * mmproj_fname, struct mtmd_context_params params, struct mtmd_mmproj_quote * out);

// A projector bound for counting a request's tokens with mtmd_tokenize on placeholder bitmaps
// (mtmd_bitmap_init with data == nullptr): its preprocessing and slicing run, no weights are
// allocated, mtmd_encode refuses. Freed with mtmd_free. nullptr when it cannot be opened.
MTMD_API mtmd_context * mtmd_init_for_counting(const char * mmproj_fname,
                                               const struct llama_model * text_model,
                                               const struct mtmd_context_params ctx_params);

#ifdef __cplusplus
}
#endif
