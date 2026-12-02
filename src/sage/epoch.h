// epoch: frame-epoch reclamation (RCU on the SAGE frame number) for values readers hold without locks.
// Mirrors the guarantee of continuum-sage `dataflow::State` (core/continuum-sage/src/dataflow/): readers read the newest
// without waiting. Rust gets that from Arc swaps; C++ has no cheap lock-free shared_ptr, so the frame number, which every
// publication already carries, is the epoch.
//
// A reader's section stores the current frame in its own slot, THEN the owner loads the pointer (both seq_cst). A
// writer swaps the pointer and retires the old value tagged with the frame r at that moment. A reader holding the old
// value entered before the swap, so its frame e <= r. reclaim (run by frame_clock::advance) frees retired values with
// r < min(active slot frames). A reader not yet in a section is ordered after the swap and loads the new value.
// A long section holds back reclamation (memory, never correctness): sections are short.
#pragma once

#include "clock.h"

#include <atomic>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

namespace llama_sage {

class epoch {
    static constexpr uint64_t kNone = ~uint64_t(0);
    struct alignas(64) slot { std::atomic<uint64_t> active{kNone}; std::atomic<bool> taken{false}; };

public:
    epoch(frame_clock & clock, size_t max_readers);
    ~epoch();   // readers must be gone
    epoch(const epoch &) = delete;
    epoch & operator=(const epoch &) = delete;

    // A read section: values loaded while it lives stay valid. Never locks or allocates.
    class section {
    public:
        section(slot & sl, const frame_clock & clock) : sl_(&sl) {
            sl_->active.store(clock.now().v, std::memory_order_seq_cst);
        }
        section(section && o) noexcept : sl_(o.sl_) { o.sl_ = nullptr; }
        ~section() { if (sl_) { sl_->active.store(kNone, std::memory_order_release); } }
        section(const section &) = delete;
    private:
        slot * sl_;
    };

    // One per reading thread; claims a slot once. One section at a time per reader.
    class reader {
    public:
        reader(reader && o) noexcept : e_(o.e_), sl_(o.sl_) { o.sl_ = nullptr; }
        ~reader() { if (sl_) { sl_->taken.store(false, std::memory_order_release); } }
        section enter() const { return section(*sl_, e_->clock_); }
    private:
        friend class epoch;
        reader(const epoch & e, slot & sl) : e_(&e), sl_(&sl) {}
        const epoch * e_;
        slot *        sl_;
    };

    std::optional<reader> make_reader() const;   // nullopt when all slots are claimed

    // Hand a swapped-out value to be freed once no reader can hold it. Tagged with the current frame.
    void   retire(void * p, void (*free_fn)(void *));
    size_t retired_count() const;

private:
    struct retired_v { void * ptr; void (*free_fn)(void *); uint64_t frame; };
    void reclaim();

    frame_clock &            clock_;
    const size_t             nslots_;
    std::unique_ptr<slot[]>  slots_;
    mutable std::mutex       m_;   // writer/advancer only; readers never touch it
    std::vector<retired_v>   retired_;
    frame_clock::hook_id     hook_ = 0;
};

} // namespace llama_sage
