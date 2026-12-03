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
    : in_flight(std::move(other.in_flight)), times(std::move(other.times)), n_copies(other.n_copies), n_waits(other.n_waits) {
    other.in_flight.clear();
    other.times.clear();
}

llama_persona_pending & llama_persona_pending::operator=(llama_persona_pending && other) noexcept {
    if (this != &other) {
        release();
        in_flight = std::move(other.in_flight);
        times     = std::move(other.times);
        n_copies  = other.n_copies;
        n_waits   = other.n_waits;
        other.in_flight.clear();
        other.times.clear();
    }
    return *this;
}

llama_persona_pending::~llama_persona_pending() {
    release();
}

void llama_persona_pending::release() {
    settle(); // every queued copy lands before her rows can be freed
    times.clear();
}

void llama_persona_pending::begin(uint64_t id, bool out) {
    harvest();
    move m;
    m.id  = id;
    m.out = out;
    in_flight.push_back(std::move(m));
}

void llama_persona_pending::before_copy(ggml_backend_t backend, const ggml_backend_timed_events_i * timing) {
    n_copies += 1;
    if (in_flight.empty() || in_flight.back().sealed) {
        begin(0, false); // a copy outside a begun move: kept as move 0, never lost from the settle
    }
    move & m = in_flight.back();
    for (const leg & l : m.legs) {
        if (l.backend == backend) {
            return;
        }
    }
    leg l;
    l.backend = backend;
    l.timing  = timing;
    if (timing != nullptr) {
        l.start = timing->event_new_timed(backend);
        ggml_backend_event_record(l.start, backend); // before her first copy on this queue
    }
    m.legs.push_back(l);
}

void llama_persona_pending::seal() {
    if (in_flight.empty() || in_flight.back().sealed) {
        return;
    }
    move & m = in_flight.back();
    if (m.legs.empty()) {
        in_flight.pop_back(); // a move that queued nothing (by pointer, or synchronous copies): nothing to time
        return;
    }
    for (leg & l : m.legs) {
        l.end = l.timing ? l.timing->event_new_timed(l.backend) : ggml_backend_event_new(ggml_backend_get_device(l.backend));
        if (l.end != nullptr) {
            ggml_backend_event_record(l.end, l.backend);
        }
    }
    m.sealed = true;
}

bool llama_persona_pending::landed(const move & m) const {
    if (!m.sealed) {
        return false;
    }
    for (const leg & l : m.legs) {
        if (l.timing == nullptr || l.end == nullptr || !l.timing->event_done(l.end)) {
            return false; // a backend that cannot say without waiting is read at the settle
        }
    }
    return true;
}

void llama_persona_pending::land(move & m) const {
    llama_persona_move_time t { m.id, m.out, 0, (uint32_t) m.legs.size(), true };
    for (leg & l : m.legs) {
        uint64_t us = 0;
        if (l.timing != nullptr && l.start != nullptr && l.end != nullptr && l.timing->elapsed_us(l.start, l.end, &us)) {
            t.device_us = std::max(t.device_us, us); // her copies on different backends overlap: the longest, never a sum
        } else {
            t.timed = false;
        }
        if (l.start) { ggml_backend_event_free(l.start); }
        if (l.end)   { ggml_backend_event_free(l.end); }
        l.start = l.end = nullptr;
    }
    times.push_back(t);
}

void llama_persona_pending::harvest() const {
    while (!in_flight.empty() && landed(in_flight.front())) {
        land(in_flight.front());
        in_flight.erase(in_flight.begin());
    }
}

void llama_persona_pending::settle() const {
    for (move & m : in_flight) {
        bool waited = false;
        for (leg & l : m.legs) {
            const bool done = m.sealed && l.end != nullptr && l.timing != nullptr && l.timing->event_done(l.end);
            if (done) {
                continue;
            }
            if (m.sealed && l.end != nullptr) {
                ggml_backend_event_synchronize(l.end);
            } else {
                ggml_backend_synchronize(l.backend); // no event, or copies queued past the last seal
            }
            waited = true;
        }
        n_waits += waited ? 1 : 0;
        if (!m.sealed) {
            for (leg & l : m.legs) {
                if (l.start) { ggml_backend_event_free(l.start); }
                l.start = nullptr;
                l.timing = nullptr; // landed, but with no end event its device time is unknown
            }
        }
        land(m);
    }
    in_flight.clear();
}

size_t llama_persona_pending::take(llama_persona_move_time * out, size_t cap) const {
    harvest();
    const size_t n = std::min(cap, times.size());
    std::copy(times.begin(), times.begin() + n, out);
    times.erase(times.begin(), times.begin() + n);
    return n;
}

void llama_persona_copier::build(const std::vector<ggml_backend_ptr> & backends) {
    queues_by_device.clear();
    pinned = nullptr;
    for (const auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
        if (dev == nullptr || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            continue;
        }
        if (ggml_backend_dev_host_buffer_type(dev) == nullptr) {
            continue; // a device without pinned host memory (Metal: it views host memory, so minds move by pointer)
        }
        // Her rows are NOT held in the device's pinned memory: `pinned` stays null, so rows are ordinary host memory and
        // copies are synchronous. Measured on the 5090 (Codex, #2507, 2026-12-03): per-mind pinned rows grown to twice
        // their size pinned ~2 GB a mind outside every budget; the host fell to 311 MiB available (6,290 on the
        // baseline), page-ins rose 4x, and one move in of 1.09 GB took 26.7 s. Pinned memory comes back only as one
        // bounded staging ring claimed through the memory governor, never as per-mind rows.
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        const auto * timing = reg ? (const ggml_backend_timed_events_i *) ggml_backend_reg_get_proc_address(reg, GGML_BACKEND_TIMED_EVENTS_PROC) : nullptr;
        queues_by_device.push_back({ dev, backend.get(), timing });
    }
    ready = true;
}

const llama_persona_copier::on_device * llama_persona_copier::device_for(const ggml_tensor * t) const {
    if (t == nullptr || t->buffer == nullptr) {
        return nullptr;
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer));
    for (const auto & q : queues_by_device) {
        if (q.device == dev) {
            return &q;
        }
    }
    return nullptr;
}

ggml_backend_t llama_persona_copier::backend_for(const ggml_tensor * t) const {
    const on_device * q = device_for(t);
    return q ? q->backend : nullptr;
}

void llama_persona_copier::get(const ggml_tensor * t, void * dst, size_t offset, size_t size, llama_persona_pending & pending) const {
    if (size == 0) {
        return;
    }
    const on_device * q = pinned ? device_for(t) : nullptr;
    if (q == nullptr) {
        ggml_backend_tensor_get(t, dst, offset, size);
        return;
    }
    ggml_backend_t backend = q->backend;
    pending.before_copy(backend, q->timing);
    ggml_backend_tensor_get_async(backend, t, dst, offset, size);
}

void llama_persona_copier::set(ggml_tensor * t, const void * src, size_t offset, size_t size, llama_persona_pending & pending) const {
    if (size == 0) {
        return;
    }
    const on_device * q = pinned ? device_for(t) : nullptr;
    if (q == nullptr) {
        ggml_backend_tensor_set(t, src, offset, size);
        return;
    }
    ggml_backend_t backend = q->backend;
    pending.before_copy(backend, q->timing);
    ggml_backend_tensor_set_async(backend, t, src, offset, size);
}
