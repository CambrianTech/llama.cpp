// Linux adapter: core classes from cpu_capacity where the kernel exposes it (asymmetric ARM), else one class.
#include "host.h"

#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace llama_sage {
namespace host {

core_classes read_core_classes() {
    std::vector<long> capacity;   // per logical cpu, from /sys/devices/system/cpu/cpuN/cpu_capacity
    for (;; ) {
        std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(capacity.size()) + "/cpu_capacity");
        long v = 0;
        if (!(f >> v)) { break; }
        capacity.push_back(v);
    }
    core_classes c;
    long top = 0;
    for (long v : capacity) { if (v > top) { top = v; } }
    for (long v : capacity) { (v == top ? c.performance : c.efficiency)++; }
    if (c.performance == 0) {                                   // no capacity files: the host has one class
        c.performance = std::thread::hardware_concurrency();
    }
    return c;
}

// Linux has no QoS class; a per-thread nice or scheduling policy needs a measured value we do not have, so this does
// nothing until a measurement says what each class should ask for.
void set_thread_qos(qos) {}

} // namespace host
} // namespace llama_sage
