#include "llama-lm-head.h"

#include "llama-impl.h"
#include "llama-model.h"

#include <stdexcept>
#include <thread>
#include <vector>

llama_lm_head_coarse::llama_lm_head_coarse(const llama_model & model, ggml_type type, bool no_alloc) {
    const ggml_tensor * head = model.output;
    if (!head) {
        throw std::runtime_error("two-pass LM head: the model has no output head");
    }
    if (ggml_quantize_requires_imatrix(type)) {
        throw std::runtime_error(format("two-pass LM head: %s needs an imatrix to quantize; choose a type that does not", ggml_type_name(type)));
    }
    const auto * traits = ggml_get_type_traits(head->type);
    if (head->type != GGML_TYPE_F32 && !traits->to_float) {
        throw std::runtime_error(format("two-pass LM head: cannot dequantize an output head of type %s", ggml_type_name(head->type)));
    }

    const int64_t n_embd  = head->ne[0];
    const int64_t n_vocab = head->ne[1];
    // a quantized copy of the stored rows ranks only a head read as stored: a weight scale, an input scale or a
    // Hadamard fold (build_lora_mm applies them) would rank the wrong products, so such a head gets no coarse copy
    // and the request is refused here, loudly, rather than served by the exact head in silence
    if (model.w_scales.get(head) != nullptr || model.w_scales.get_input(head) != nullptr ||
        model.hdmd.rot.find(head) != model.hdmd.rot.end()) {
        throw std::runtime_error("two-pass LM head: the output head carries a weight scale, an input scale or a Hadamard fold; use the exact head (--lm-head-candidates 0)");
    }
    if (n_embd % ggml_blck_size(type) != 0) {
        throw std::runtime_error(format("two-pass LM head: n_embd %lld is not a multiple of the %s block size", (long long) n_embd, ggml_type_name(type)));
    }

    ggml_init_params ip = { ggml_tensor_overhead(), nullptr, true };
    ctx.reset(ggml_init(ip));
    weight = ggml_new_tensor_2d(ctx.get(), type, n_embd, n_vocab);
    ggml_set_name(weight, "output_coarse.weight");
    // the copy lives beside the head; with no_alloc a dummy buffer stands in so the memory is still measured
    buf = llama_memory_bufs::alloc_buf(ctx.get(), ggml_backend_buffer_get_type(head->buffer), no_alloc, "LM head coarse copy");
    if (!buf) {
        throw std::runtime_error("two-pass LM head: cannot allocate the coarse copy on the head's device");
    }
    ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    if (no_alloc) {
        return;
    }

    // the head's rows, dequantized
    std::vector<uint8_t> raw(ggml_nbytes(head));
    ggml_backend_tensor_get(head, raw.data(), 0, raw.size());
    const size_t row_bytes = ggml_row_size(head->type, n_embd);

    const size_t q_row = ggml_row_size(type, n_embd);
    std::vector<uint8_t> q((size_t) n_vocab * q_row);

    const int n_threads = std::max(1u, std::min(std::thread::hardware_concurrency(), 16u));
    std::vector<std::thread> workers;
    const int64_t rows_per = (n_vocab + n_threads - 1) / n_threads;
    for (int t = 0; t < n_threads; ++t) {
        workers.emplace_back([&, t]() {
            const int64_t r0 = t * rows_per, r1 = std::min(n_vocab, r0 + rows_per);
            if (r0 >= r1) return;
            std::vector<float> rows((size_t) (r1 - r0) * n_embd);
            for (int64_t r = r0; r < r1; ++r) {
                float * dst = rows.data() + (size_t) (r - r0) * n_embd;
                const uint8_t * src = raw.data() + (size_t) r * row_bytes;
                if (head->type == GGML_TYPE_F32) {
                    memcpy(dst, src, n_embd * sizeof(float));
                } else {
                    traits->to_float(src, dst, n_embd);
                }
            }
            ggml_quantize_chunk(type, rows.data(), q.data() + (size_t) r0 * q_row, 0, r1 - r0, n_embd, nullptr);
        });
    }
    for (auto & w : workers) w.join();

    ggml_backend_tensor_set(weight, q.data(), 0, q.size());

    LLAMA_LOG_INFO("%s: coarse %s copy of the output head, %lld x %lld, %.1f MiB on %s\n", __func__,
            ggml_type_name(type), (long long) n_embd, (long long) n_vocab, q.size() / 1024.0 / 1024.0,
            ggml_backend_buffer_name(buf.get()));
}

llama_lm_head_coarse::~llama_lm_head_coarse() = default;
