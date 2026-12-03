// Continuum fork: a parked mind's rows on a discrete device, and how they move (llama-persona-rows.h).

#include "llama-persona-rows.h"

#include "ggml-cpu.h"

#include <algorithm>
#include <cstring>
#include <utility>

llama_persona_rows::llama_persona_rows(llama_persona_rows && other) noexcept : buf(std::move(other.buf)), n(other.n) {
    other.n = 0;
}

llama_persona_rows & llama_persona_rows::operator=(llama_persona_rows && other) noexcept {
    buf = std::move(other.buf);
    n = other.n;
    other.n = 0;
    return *this;
}

uint8_t * llama_persona_rows::base() const {
    return buf ? static_cast<uint8_t *>(ggml_backend_buffer_get_base(buf.get())) : nullptr;
}

void llama_persona_rows::resize(size_t bytes, ggml_backend_buffer_type_t type) {
    const size_t capacity = buf ? ggml_backend_buffer_get_size(buf.get()) : 0;
    const bool   other_type = type != nullptr && buf && ggml_backend_buffer_get_type(buf.get()) != type;
    if (bytes <= capacity && !other_type) {
        n = bytes;
        return;
    }
    if (bytes == 0) {
        n = 0; // nothing to hold: the buffer stays for her next rows
        return;
    }
    ggml_backend_buffer_type_t into = type ? type : (buf ? ggml_backend_buffer_get_type(buf.get()) : ggml_backend_cpu_buffer_type());
    // twice what it held, so a mind whose rows grow a little at every save reallocates log2 times in her life
    ggml_backend_buffer_ptr grown(ggml_backend_buft_alloc_buffer(into, std::max(bytes, 2 * capacity)));
    const size_t kept = std::min(n, bytes);
    if (kept > 0) {
        std::memcpy(ggml_backend_buffer_get_base(grown.get()), base(), kept);
    }
    buf = std::move(grown);
    n = bytes;
}

void llama_persona_rows::swap(llama_persona_rows & other) noexcept {
    std::swap(buf, other.buf);
    std::swap(n, other.n);
}

llama_persona_pending::llama_persona_pending(llama_persona_pending && other) noexcept
    : marks(std::move(other.marks)), n_copies(other.n_copies), n_waits(other.n_waits) {
    other.marks.clear();
}

llama_persona_pending & llama_persona_pending::operator=(llama_persona_pending && other) noexcept {
    if (this != &other) {
        release();
        marks = std::move(other.marks);
        n_copies = other.n_copies;
        n_waits = other.n_waits;
        other.marks.clear();
    }
    return *this;
}

llama_persona_pending::~llama_persona_pending() {
    release();
}

void llama_persona_pending::release() {
    settle();
    for (auto & m : marks) {
        if (m.event) {
            ggml_backend_event_free(m.event);
        }
    }
    marks.clear();
}

void llama_persona_pending::queued(ggml_backend_t backend) {
    n_copies += 1;
    for (auto & m : marks) {
        if (m.backend == backend) {
            m.queued = true;
            return;
        }
    }
    mark m;
    m.backend = backend;
    m.event = ggml_backend_event_new(ggml_backend_get_device(backend)); // made once per backend she copies on
    m.queued = true;
    marks.push_back(m);
}

void llama_persona_pending::seal() {
    for (auto & m : marks) {
        if (!m.queued) {
            continue;
        }
        if (m.event) {
            ggml_backend_event_record(m.event, m.backend);
        }
        m.queued = false;
        m.sealed = true;
    }
}

void llama_persona_pending::settle() const {
    for (auto & m : marks) {
        if (!m.sealed && !m.queued) {
            continue;
        }
        if (m.event && !m.queued) {
            ggml_backend_event_synchronize(m.event);
        } else {
            ggml_backend_synchronize(m.backend); // no event, or copies queued past the last seal: the backend's own wait
        }
        m.queued = false;
        m.sealed = false;
        n_waits += 1;
    }
}

void llama_persona_copier::build(const std::vector<ggml_backend_ptr> & backends) {
    queues_by_device.clear();
    pinned = nullptr;
    for (const auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
        if (dev == nullptr || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            continue;
        }
        ggml_backend_buffer_type_t host = ggml_backend_dev_host_buffer_type(dev);
        if (host == nullptr) {
            continue; // a device without pinned host memory (Metal: it views host memory, so minds move by pointer)
        }
        pinned = pinned ? pinned : host;
        queues_by_device.push_back({ dev, backend.get() });
    }
    ready = true;
}

ggml_backend_t llama_persona_copier::backend_for(const ggml_tensor * t) const {
    if (t == nullptr || t->buffer == nullptr) {
        return nullptr;
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer));
    for (const auto & q : queues_by_device) {
        if (q.device == dev) {
            return q.backend;
        }
    }
    return nullptr;
}

void llama_persona_copier::get(const ggml_tensor * t, void * dst, size_t offset, size_t size, llama_persona_pending & pending) const {
    if (size == 0) {
        return;
    }
    ggml_backend_t backend = pinned ? backend_for(t) : nullptr;
    if (backend == nullptr) {
        ggml_backend_tensor_get(t, dst, offset, size);
        return;
    }
    ggml_backend_tensor_get_async(backend, t, dst, offset, size);
    pending.queued(backend);
}

void llama_persona_copier::set(ggml_tensor * t, const void * src, size_t offset, size_t size, llama_persona_pending & pending) const {
    if (size == 0) {
        return;
    }
    ggml_backend_t backend = pinned ? backend_for(t) : nullptr;
    if (backend == nullptr) {
        ggml_backend_tensor_set(t, src, offset, size);
        return;
    }
    ggml_backend_tensor_set_async(backend, t, src, offset, size);
    pending.queued(backend);
}
