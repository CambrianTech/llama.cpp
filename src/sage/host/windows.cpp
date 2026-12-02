// Windows adapter: core classes from the processor efficiency class, QoS from thread power throttling (EcoQoS).
#include "host.h"

#include <windows.h>

#include <vector>

namespace llama_sage {
namespace host {

static size_t logical_in(const PROCESSOR_RELATIONSHIP & r) {
    size_t n = 0;
    for (WORD g = 0; g < r.GroupCount; g++) { n += (size_t) __popcnt64(r.GroupMask[g].Mask); }
    return n;
}

core_classes read_core_classes() {
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    std::vector<char> buf(len);
    core_classes c;
    if (len == 0 || !GetLogicalProcessorInformationEx(
            RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) buf.data(), &len)) {
        return c;
    }
    // EfficiencyClass: a higher value is a more performant class; the highest is `performance`, the rest `efficiency`.
    BYTE top = 0;
    for (DWORD off = 0; off < len;) {
        auto * p = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) (buf.data() + off);
        if (p->Processor.EfficiencyClass > top) { top = p->Processor.EfficiencyClass; }
        off += p->Size;
    }
    for (DWORD off = 0; off < len;) {
        auto * p = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) (buf.data() + off);
        (p->Processor.EfficiencyClass == top ? c.performance : c.efficiency) += logical_in(p->Processor);
        off += p->Size;
    }
    return c;
}

void set_thread_qos(qos q) {
    THREAD_POWER_THROTTLING_STATE s = {};
    s.Version     = THREAD_POWER_THROTTLING_CURRENT_VERSION;
    s.ControlMask = THREAD_POWER_THROTTLING_EXECUTION_SPEED;
    s.StateMask   = (q == qos::Utility || q == qos::Background) ? THREAD_POWER_THROTTLING_EXECUTION_SPEED : 0;   // low classes = EcoQoS
    SetThreadInformation(GetCurrentThread(), ThreadPowerThrottling, &s, sizeof(s));
}

} // namespace host
} // namespace llama_sage
