#pragma once

// The coarse copy of the output head for the two-pass LM head (docs: continuum docs/architecture/LM-HEAD-TWO-PASS.md).
// A low-bit copy of output.weight ranks the whole vocabulary; the exact head re-scores the top-K candidates.
// The copy is built once per context from the model's head and lives on the head's device.

#include "llama-memory.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>

struct llama_model;

struct llama_lm_head_coarse {
    // quantizes model.output (dequantized through its type traits, output_s applied) to `type` into a tensor on the
    // buffer type of model.output; throws on a type that cannot be quantized without an imatrix or on an allocation failure
    // with no_alloc (the fit pass measuring memory) only the tensor and a dummy buffer exist, no data is read
    llama_lm_head_coarse(const llama_model & model, ggml_type type, bool no_alloc);
    ~llama_lm_head_coarse();

    llama_lm_head_coarse(const llama_lm_head_coarse &) = delete;
    llama_lm_head_coarse & operator=(const llama_lm_head_coarse &) = delete;

    ggml_tensor * tensor() const { return weight; }
    size_t        bytes()  const { return weight ? ggml_nbytes(weight) : 0; }

private:
    ggml_context_ptr        ctx;
    ggml_backend_buffer_ptr buf;
    ggml_tensor           * weight = nullptr;
};
