// macOS adapter: core classes from sysctl perflevels, QoS from pthread's QoS classes.
#include "host.h"

#include <pthread.h>
#include <sys/sysctl.h>

namespace llama_sage {
namespace host {

static size_t sysctl_count(const char * name) {
    int v = 0; size_t n = sizeof(v);
    return sysctlbyname(name, &v, &n, nullptr, 0) == 0 && v > 0 ? (size_t) v : 0;
}

core_classes read_core_classes() {
    core_classes c;
    c.performance = sysctl_count("hw.perflevel0.logicalcpu");   // perflevel0 = the fastest class
    c.efficiency  = sysctl_count("hw.perflevel1.logicalcpu");
    if (c.performance == 0) {                                   // an Intel Mac has one class and no perflevels
        c.performance = sysctl_count("hw.logicalcpu");
    }
    return c;
}

void set_thread_qos(qos q) {
    switch (q) {
        case qos::Interactive: pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0); break;
        case qos::Work:        pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);   break;
        case qos::Utility:     pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);          break;
        case qos::Background:  pthread_set_qos_class_self_np(QOS_CLASS_BACKGROUND, 0);       break;
    }
}

} // namespace host
} // namespace llama_sage
