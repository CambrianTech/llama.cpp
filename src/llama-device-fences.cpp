// Continuum: the one owner of waiting on the device (llama-device-fences.h).
#include "llama-device-fences.h"

#include <algorithm>

llama_device_access llama_device_access_max(llama_device_access a, llama_device_access b) {
    return (uint8_t) a >= (uint8_t) b ? a : b;
}

llama_device_fences::llama_device_fences(uint32_t depth) : depth(std::max<uint32_t>(depth, 1)), ring(this->depth) {}

llama_device_fences::~llama_device_fences() {
    for (auto & [backend, own] : backends) {
        for (auto * event : own.ring) {
            ggml_backend_event_free(event);
        }
    }
}

void llama_device_fences::touching(const llama_seq_id * seqs, uint32_t n) {
    narrowed.assign(seqs, seqs + n);
    is_narrowed = true;
}

void llama_device_fences::submitted(ggml_backend_sched_t sched) {
    const uint64_t gen = ++submitted_gen;
    auto & slot = ring[gen % depth];
    slot.events.clear();
    slot.no_event.clear();
    const int n_backends = ggml_backend_sched_get_n_backends(sched);
    for (int i = 0; i < n_backends; ++i) {
        ggml_backend_t backend = ggml_backend_sched_get_backend(sched, i);
        auto [it, first] = backends.try_emplace(backend);
        if (first) {
            // made once per backend: a ring of `depth` events, or none when the device has no events
            ggml_backend_dev_t dev = ggml_backend_get_device(backend);
            for (uint32_t k = 0; k < depth; ++k) {
                ggml_backend_event_t event = ggml_backend_event_new(dev);
                if (event == nullptr) {
                    break;
                }
                it->second.ring.push_back(event);
            }
        }
        if (it->second.ring.size() == depth) {
            ggml_backend_event_t event = it->second.ring[gen % depth];
            ggml_backend_event_record(event, backend);
            slot.events.push_back(event);
        } else {
            slot.no_event.push_back(backend);
        }
    }
    if (is_narrowed) {
        for (const llama_seq_id seq : narrowed) {
            seq_gen[seq] = gen;
        }
        is_narrowed = false;
    } else {
        all_gen = gen;
    }
}

void llama_device_fences::wait_for(uint64_t gen) {
    if (gen <= landed_gen) {
        ++n_skips;
        return;
    }
    // a generation older than the ring holds was overwritten by a later one, which covers it (one in-order queue)
    const uint64_t oldest_kept = submitted_gen >= depth ? submitted_gen - depth + 1 : 1;
    const uint64_t target = std::max(gen, oldest_kept);
    auto & slot = ring[target % depth];
    for (auto * event : slot.events) {
        ggml_backend_event_synchronize(event);
    }
    for (auto * backend : slot.no_event) {
        ggml_backend_synchronize(backend);
    }
    landed_gen = target;
    ++n_waits;
}

void llama_device_fences::before_cpu(llama_seq_id seq, llama_device_access access) {
    if (access == llama_device_access::none) {
        ++n_skips;
        return;
    }
    const auto it = seq_gen.find(seq);
    wait_for(std::max(all_gen, it == seq_gen.end() ? uint64_t(0) : it->second));
}

void llama_device_fences::before_cpu_all(llama_device_access access) {
    if (access == llama_device_access::none) {
        ++n_skips;
        return;
    }
    wait_for(submitted_gen);
}

void llama_device_fences::synchronized() {
    landed_gen = submitted_gen;
}
