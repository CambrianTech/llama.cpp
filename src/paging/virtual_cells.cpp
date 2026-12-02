// Continuum fork: virtual_cells.h.
#include "virtual_cells.h"

#include "../llama-memory.h"
#include "host.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace llama_paging {

const char * name(cells_outcome outcome) {
    switch (outcome) {
        case cells_outcome::placed:              return "placed";
        case cells_outcome::device_cannot_wrap:  return "device_cannot_wrap";
        case cells_outcome::nothing_to_place:    return "nothing_to_place";
        case cells_outcome::refused_reservation: return "refused_reservation";
        case cells_outcome::refused_wrap:        return "refused_wrap";
        case cells_outcome::refused_layout:      return "refused_layout";
    }
    return "unknown";
}

namespace {

// Each tensor's offset in one pass: the size its own buffer type gives it, padded to the alignment both the buffer
// type and the wrapping device accept. Views are bound after their sources, as ggml's own allocation does.
struct layout {
    size_t alignment;
    size_t bytes = 0;

    size_t place(ggml_backend_buffer_type_t buft, const ggml_tensor * t) {
        const size_t at = bytes;
        bytes += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), alignment);
        return at;
    }
};

bool owns_bytes(const ggml_tensor * t) {
    return t->data == nullptr && t->view_src == nullptr;
}

} // namespace

cells_outcome place_cells(ggml_context * ctx, ggml_backend_buffer_type_t buft, region & mem, ggml_backend_buffer_ptr & buf) {
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    if (dev == nullptr || ggml_backend_dev_buffer_type(dev) != buft) {
        return cells_outcome::device_cannot_wrap; // a host or split buffer type: not a device's own cells
    }
    ggml_backend_dev_props props;
    ggml_backend_dev_get_props(dev, &props);
    if (!props.caps.buffer_from_host_ptr) {
        return cells_outcome::device_cannot_wrap;
    }

    layout sizing { std::max<size_t>(ggml_backend_buft_get_alignment(buft), 256) };
    size_t largest = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        if (owns_bytes(t)) {
            const size_t at = sizing.bytes;
            sizing.place(buft, t);
            largest = std::max(largest, sizing.bytes - at);
        }
    }
    if (sizing.bytes == 0) {
        return cells_outcome::nothing_to_place;
    }

    region fresh = region::reserve(sizing.bytes);
    if (fresh.empty()) {
        return cells_outcome::refused_reservation;
    }
    ggml_backend_buffer_ptr wrapped(ggml_backend_dev_buffer_from_host_ptr(dev, fresh.base(), fresh.bytes(), largest));
    if (!wrapped) {
        return cells_outcome::refused_wrap;
    }

    char * base = static_cast<char *>(fresh.base());
    layout placing { sizing.alignment };
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        if (owns_bytes(t) && ggml_backend_tensor_alloc(wrapped.get(), t, base + placing.place(buft, t)) != GGML_STATUS_SUCCESS) {
            return cells_outcome::refused_layout;
        }
    }
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        if (t->data == nullptr && t->view_src != nullptr && ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
            return cells_outcome::refused_layout;
        }
    }

    mem = std::move(fresh);
    buf = std::move(wrapped);
    return cells_outcome::placed;
}

ggml_backend_buffer_t emplace_cells(llama_memory_bufs & bufs, ggml_context_ptr & ctx, ggml_backend_buffer_type_t buft, const char * name) {
    region mem;
    ggml_backend_buffer_ptr buf;
    const cells_outcome outcome = place_cells(ctx.get(), buft, mem, buf);
    switch (outcome) {
        case cells_outcome::placed:
            break;
        case cells_outcome::device_cannot_wrap:
            bufs.policy = fold(bufs.policy, cells_policy::physical_device); // the memory allocates on the device as upstream does
            return nullptr;
        case cells_outcome::nothing_to_place:
            return nullptr;
        case cells_outcome::refused_reservation:
        case cells_outcome::refused_wrap:
        case cells_outcome::refused_layout:
            throw std::runtime_error(std::string("virtual cells for ") + name + " refused: " + llama_paging::name(outcome));
    }
    bufs.policy = fold(bufs.policy, host::commits_on_write() ? cells_policy::lazy_host : cells_policy::committed_host);
    ggml_backend_buffer_t placed = buf.get();
    bufs.regions.push_back(std::move(mem)); // declared before `bufs` in llama_memory_bufs: the buffer goes first
    bufs.bufs.emplace_back(std::move(ctx), std::move(buf));
    return placed;
}

} // namespace llama_paging
