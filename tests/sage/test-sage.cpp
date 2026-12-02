// llama_sage tests (src/sage/): one section per object, each in its own file (THE-FORK-ON-SAGE.md lane 2).
#include "sections.h"

#include <cstdio>

int main() {
    test_state();
    test_stream();
    test_intake();
    test_run_queue();
    test_run_queue_promote();
    test_run_queue_limit();
    test_run_queue_qos_first();
    test_run_queue_promote_within_class();
    test_workers();
    test_classes();
    test_component();
    printf("test-sage: ok\n");
    return 0;
}
