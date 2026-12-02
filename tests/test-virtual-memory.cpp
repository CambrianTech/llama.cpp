// Continuum fork (THE-FORK-ON-SAGE.md, lane 1): a memory's own cells are virtual memory. This measures the premise
// before anything relies on it: a device buffer that wraps an anonymous mapping commits only the pages that are
// written, including after the device has run work on it (Metal adds buffers to residency sets, which may wire
// every page; if it does, this test says so and the design's Metal leaf must change).
//
// what this catches: a wrapped mapping whose pages are all committed at wrap time or at first device use, which
// would make every unbound stream cost its whole window again.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mach/mach.h>
#include <sys/mman.h>

static uint64_t phys_footprint() {
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    const kern_return_t ret = task_info(mach_task_self(), TASK_VM_INFO, (task_info_t) &info, &count);
    GGML_ASSERT(ret == KERN_SUCCESS);
    return info.phys_footprint;
}

static double mib(uint64_t bytes) { return bytes / 1048576.0; }

int main() {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("MTL0");
    if (dev == nullptr) {
        printf("no Metal device: nothing to measure\n");
        return 0;
    }
    ggml_backend_dev_props props;
    ggml_backend_dev_get_props(dev, &props);
    if (!props.caps.buffer_from_host_ptr) {
        printf("MTL0 does not wrap host memory\n");
        return 1;
    }

    const size_t region = 1ull << 30;          // 1 GiB of virtual cells
    const int64_t n_touch = 256 * 1024;          // 1 MiB of f32 the graph reads and writes
    const uint64_t before_map = phys_footprint();
    void * base = mmap(nullptr, region, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    GGML_ASSERT(base != MAP_FAILED);

    ggml_backend_buffer_t buf = ggml_backend_dev_buffer_from_host_ptr(dev, base, region, region);
    GGML_ASSERT(buf != nullptr);
    const uint64_t after_wrap = phys_footprint();

    // a tensor spanning the whole region, and the graph touching only its first n_touch elements
    ggml_init_params ip = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * cells = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) (region / sizeof(float)));
    ggml_tallocr talloc = ggml_tallocr_new(buf);
    GGML_ASSERT(ggml_tallocr_alloc(&talloc, cells) == GGML_STATUS_SUCCESS);
    ggml_tensor * head = ggml_view_1d(ctx, cells, n_touch, 0);
    ggml_tensor * out = ggml_scale_inplace(ctx, head, 2.0f);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    GGML_ASSERT(backend != nullptr);
    GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    const uint64_t after_compute = phys_footprint();

    printf("region %.0f MiB, touched %.1f MiB\n", mib(region), mib(n_touch * sizeof(float)));
    printf("phys_footprint: before %.1f, after wrap %.1f (+%.1f), after device use %.1f (+%.1f) MiB\n",
           mib(before_map), mib(after_wrap), mib(after_wrap - before_map), mib(after_compute), mib(after_compute - before_map));

    ggml_backend_free(backend);
    ggml_free(ctx);
    ggml_backend_buffer_free(buf);
    munmap(base, region);

    // committed must stay far below the region: allow the touched pages, the backend's own setup and slack
    const bool virtual_ok = after_compute - before_map < region / 8;
    printf("%s\n", virtual_ok ? "virtual: only touched pages committed" : "NOT virtual: the device committed the region");
    return virtual_ok ? 0 : 1;
}
