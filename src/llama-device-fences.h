// Continuum (THE-FORK-ON-SAGE.md, "Waiting on the device: one owner"). Whether the CPU must wait for the device is a
// fact about a resource: has the submitted work that uses it landed. This object is the one place that decides it,
// from state it keeps per resource; no caller drains the whole device to be safe.
//
// Each graph submitted records one event per backend of the scheduler (a generation) and marks the resources it uses:
// the sequences of its ubatch, or every resource when the submitter does not narrow it. A CPU access to a resource
// waits on that resource's last generation alone, and not at all once it landed. A device consumer on the same
// in-order queue never asks: work already encoded or launched captured its pointers, so a pointer move of a mind's
// storage needs no wait.
#pragma once

#include "llama.h"

#include "ggml-backend.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

// What an operation does to a resource's device bytes from the CPU.
enum class llama_device_access : uint8_t {
    none,   // a pointer move: no byte is read or written by the CPU
    reads,  // the CPU reads bytes the device may still be writing
    writes, // the CPU writes bytes the device may still be reading or writing
};

// The more demanding of two accesses (a hybrid memory's attention and recurrent parts).
llama_device_access llama_device_access_max(llama_device_access a, llama_device_access b);

class llama_device_fences {
public:
    // `depth` generations are kept; a wait for one already overwritten waits on a later one, which covers it.
    explicit llama_device_fences(uint32_t depth);
    ~llama_device_fences();
    llama_device_fences(const llama_device_fences &) = delete;
    llama_device_fences & operator=(const llama_device_fences &) = delete;

    // The next submitted graph uses only these sequences (a decode's ubatch); without this, it uses everything.
    void touching(const llama_seq_id * seqs, uint32_t n);

    // A graph was submitted on `sched`: its generation's events are recorded on every backend.
    void submitted(ggml_backend_sched_t sched);

    // Before the CPU touches sequence `seq`'s device bytes with `access`: waits only for the last work using it.
    void before_cpu(llama_seq_id seq, llama_device_access access);

    // Before the CPU touches a resource every graph uses (adapters, the optimizer, the routing table, a ring).
    void before_cpu_all(llama_device_access access);

    // Every submitted generation was synchronized by its owner (a context's whole-device sync): all count as landed.
    void synchronized();

    // Receipts: how many CPU accesses waited, and how many needed none.
    uint64_t waits() const { return n_waits; }
    uint64_t skips() const { return n_skips; }

private:
    // What one generation recorded: an event on each backend that has them, and the backends that do not (waited on
    // directly, their declared capability).
    struct generation {
        std::vector<ggml_backend_event_t> events;
        std::vector<ggml_backend_t>       no_event;
    };

    // Each backend's own ring of events, made once when the backend is first seen: schedulers are swapped per mind
    // (llama-graph-slots), the backends under them are shared, so events belong to backends, never to a scheduler.
    struct backend_events {
        std::vector<ggml_backend_event_t> ring; // empty: the backend has no events
    };

    void wait_for(uint64_t gen);

    uint32_t                                             depth;
    std::vector<generation>                              ring;
    std::unordered_map<ggml_backend_t, backend_events>   backends;
    uint64_t                                             submitted_gen = 0; // the newest generation submitted (0: none)
    uint64_t                                             landed_gen    = 0; // every generation at or below has landed
    uint64_t                                             all_gen       = 0; // the newest generation that used everything
    std::unordered_map<llama_seq_id, uint64_t>           seq_gen;           // each sequence's newest generation
    std::vector<llama_seq_id>                            narrowed;          // the next submission's sequences, if narrowed
    bool                                                 is_narrowed   = false;
    uint64_t                                             n_waits       = 0;
    uint64_t                                             n_skips       = 0;
};

