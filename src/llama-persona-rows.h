#pragma once

// Continuum fork (UNIFIED-PAGING.md, "A mind's memory": the Dedicated adapter). On a device that cannot view host memory
// (a discrete GPU), a parked mind's rows live in host memory and move by copy. Three objects own that:
// - llama_persona_rows: her rows of one tensor, in one host buffer of the device's pinned type (full-rate DMA, no driver
//   bounce through pageable memory), growing in place so rows already saved stay where they are;
// - llama_persona_pending: what a move of hers left queued on a device, owned by her blocks, settled only before the
//   CPU reads, grows or frees her rows;
// - llama_persona_copier: how a row copy runs: on the tensor's own device queue, behind the compute already queued
//   there, where the device has pinned host memory to copy from; synchronous where it has none (CPU, Metal, whose
//   minds move by pointer and never take this path on the Core).

#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstddef>
#include <cstdint>
#include <vector>

class llama_persona_rows {
public:
    llama_persona_rows() = default;
    llama_persona_rows(llama_persona_rows && other) noexcept;
    llama_persona_rows & operator=(llama_persona_rows && other) noexcept;
    llama_persona_rows(const llama_persona_rows &) = delete;
    llama_persona_rows & operator=(const llama_persona_rows &) = delete;

    uint8_t *       data()       { return base(); }
    const uint8_t * data() const { return base(); }
    size_t size()  const { return n; }
    size_t capacity() const { return buf ? ggml_backend_buffer_get_size(buf.get()) : 0; } // the host bytes she holds
    bool   empty() const { return n == 0; }

    // Hold `bytes`, the first min(size(), bytes) kept. Its memory is `type` when given (nullptr: whatever it holds,
    // or the CPU's for a first buffer); a buffer too small or of another type is replaced by one twice as large or
    // `bytes`, the kept bytes copied once. The CPU writes here: the owner settles her pending copies first.
    void resize(size_t bytes, ggml_backend_buffer_type_t type = nullptr);
    void swap(llama_persona_rows & other) noexcept;

private:
    uint8_t * base() const;

    ggml_backend_buffer_ptr buf;
    size_t                  n = 0;
};

class llama_persona_pending {
public:
    llama_persona_pending() = default;
    llama_persona_pending(llama_persona_pending && other) noexcept;
    // settles what this one had queued before taking the other's: rows replaced beside it are never still being read
    llama_persona_pending & operator=(llama_persona_pending && other) noexcept;
    llama_persona_pending(const llama_persona_pending &) = delete;
    llama_persona_pending & operator=(const llama_persona_pending &) = delete;
    ~llama_persona_pending();

    // A copy of hers was queued on `backend`.
    void queued(ggml_backend_t backend);
    // The move's copies are all queued: one event after them on each backend they went to.
    void seal();
    // The CPU is about to read, grow or free her rows: waits for her sealed copies, and for nothing once they landed.
    void settle() const; // a wait, not a change to what she holds: callable where her blocks are only read

    // Receipts: copies queued, and settles that had to wait.
    uint64_t copies() const { return n_copies; }
    uint64_t waits()  const { return n_waits; }

private:
    struct mark {
        ggml_backend_t       backend  = nullptr;
        ggml_backend_event_t event    = nullptr; // nullptr: the backend has no events, so a settle waits on it whole
        bool                 queued   = false;   // copies queued since the last seal
        bool                 sealed   = false;   // an event recorded after them that a settle has not waited on
    };
    void release();

    mutable std::vector<mark> marks;
    uint64_t                  n_copies = 0;
    mutable uint64_t          n_waits  = 0;
};

class llama_persona_copier {
public:
    // From the context's backends: each one whose device offers pinned host memory copies on its own queue.
    void build(const std::vector<ggml_backend_ptr> & backends);
    bool built() const { return ready; }

    // The memory her rows are held in: the device's pinned host memory, or nullptr (plain host memory, synchronous copies).
    ggml_backend_buffer_type_t rows_type() const { return pinned; }
    // Whether a copy of `t` runs on its device's queue (true) or makes the CPU wait for it (false).
    bool queues(const ggml_tensor * t) const { return pinned != nullptr && backend_for(t) != nullptr; }

    // `size` bytes at `offset` of `t` to or from her rows; queued where `queues(t)`, recorded in `pending`.
    void get(const ggml_tensor * t, void * dst, size_t offset, size_t size, llama_persona_pending & pending) const;
    void set(ggml_tensor * t, const void * src, size_t offset, size_t size, llama_persona_pending & pending) const;

private:
    ggml_backend_t backend_for(const ggml_tensor * t) const;

    struct on_device {
        ggml_backend_dev_t device;
        ggml_backend_t     backend;
    };
    std::vector<on_device>     queues_by_device;
    ggml_backend_buffer_type_t pinned = nullptr;
    bool                       ready  = false;
};
