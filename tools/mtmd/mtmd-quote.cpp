#include "mtmd-quote.h"

#include "ggml-backend.h"

bool mtmd_quote_mmproj(const char * mmproj_fname, struct mtmd_context_params params, struct mtmd_mmproj_quote * out) {
    if (mmproj_fname == nullptr || out == nullptr) {
        return false;
    }
    const mtmd_memory_usage usage = mtmd_get_memory_usage(mmproj_fname, params);
    if (usage.backend_mem_usage.empty()) {
        return false; // the projector did not open (mtmd_get_memory_usage logged why)
    }
    struct mtmd_mmproj_quote quote = { usage.image_max_tokens, usage.use_non_causal, 0, 0 };
    for (const auto & [dev, bytes] : usage.backend_mem_usage) {
        const bool host = dev == nullptr || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU;
        (host ? quote.host_bytes : quote.device_bytes) += bytes;
    }
    *out = quote;
    return true;
}
