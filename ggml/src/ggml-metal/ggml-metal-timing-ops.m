// Continuum fork: see ggml-metal-timing.h. GGML_METAL_TIMING=2: which kernels hold a step's GPU time.
//
// The step's graph is run one kernel (or one fused group) per command buffer, each waited for, and the
// GPU's own start-to-end time of each is summed by the op that leads it. A measuring mode only: it
// serializes the step, so its total is slower than the step it explains. Every buffer also carries a small
// GPU time of its own (the M5, 2026-12-04: about 2 us for an elementwise kernel on a quiet GPU, 20 to 36 us when other
// work shares it), so compare classes within one run, and read a class against the cheapest class of that run.
#import "ggml-metal-timing.h"

#import "ggml-impl.h"
#import "ggml-metal-device.h"
#import "ggml-metal-fusion.h"
#import "ggml-metal-ops.h"

#include <stdio.h>
#include <stdlib.h>

bool ggml_metal_timing_per_op(void) {
    static int on = -1;
    if (on < 0) {
        const char * v = getenv("GGML_METAL_TIMING");
        on = (v && atoi(v) == 2) ? 1 : 0;
    }
    return on == 1;
}

// Rolling sums by leading op, printed every REPORT_EVERY graphs.
enum { REPORT_EVERY = 256 };
static double op_seconds[GGML_OP_COUNT];
static long   op_kernels[GGML_OP_COUNT]; // command buffers that ran GPU work
static long   op_nodes[GGML_OP_COUNT];   // kept graph nodes those covered (more than kernels where fused)
static int    n_graphs;

static void report(void) {
    double total = 0.0;
    long   kernels = 0;
    for (int o = 0; o < GGML_OP_COUNT; ++o) {
        total   += op_seconds[o];
        kernels += op_kernels[o];
    }
    fprintf(stderr, "ggml_metal_timing: per op over %d graphs: %.3f ms and %.1f kernels a graph\n",
            n_graphs, total * 1000.0 / n_graphs, (double) kernels / n_graphs);
    for (int o = 0; o < GGML_OP_COUNT; ++o) {
        if (op_kernels[o] == 0) {
            continue;
        }
        fprintf(stderr, "ggml_metal_timing:   %-18s %7.3f ms a graph (%5.1f%%), %6.1f kernels over %6.1f nodes, %7.2f us a kernel\n",
                ggml_op_name((enum ggml_op) o), op_seconds[o] * 1000.0 / n_graphs, 100.0 * op_seconds[o] / total,
                (double) op_kernels[o] / n_graphs, (double) op_nodes[o] / n_graphs, op_seconds[o] * 1e6 / op_kernels[o]);
        op_seconds[o] = 0.0;
        op_kernels[o] = 0;
        op_nodes[o]   = 0;
    }
    n_graphs = 0;
}

int ggml_metal_timing_run_per_op(struct ggml_metal_device * dev, struct ggml_cgraph * gf, struct ggml_metal_fusion_info * finfo) {
    id<MTLCommandQueue> queue = (id<MTLCommandQueue>) ggml_metal_device_get_queue(dev);
    const int n_nodes = ggml_graph_n_nodes(gf);

    // the nodes the encoder keeps (it drops views and empty tensors, and counts a fused group in kept nodes)
    int * kept = malloc(sizeof(int) * (size_t) (n_nodes > 0 ? n_nodes : 1));
    if (kept == NULL) {
        return GGML_STATUS_ALLOC_FAILED;
    }
    int n_kept = 0;
    for (int i = 0; i < n_nodes; ++i) {
        const struct ggml_tensor * node = ggml_graph_node(gf, i);
        if (!ggml_op_is_empty(node->op) && !ggml_is_empty(node)) {
            kept[n_kept++] = i;
        }
    }

    int status = GGML_STATUS_SUCCESS;
    for (int k = 0; k < n_kept && status == GGML_STATUS_SUCCESS;) {
        @autoreleasepool {
            id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
            // the encoder sees the rest of the graph, so it fuses from this node exactly what production fuses;
            // only that one kernel goes into this buffer
            ggml_metal_op_t op = ggml_metal_op_init(dev, cmd_buf, gf, finfo, kept[k], n_nodes, false, false, 0);
            const int covered = ggml_metal_op_encode(op, 0);
            ggml_metal_op_free(op);
            [cmd_buf commit];
            [cmd_buf waitUntilCompleted];
            if (covered <= 0 || cmd_buf.status != MTLCommandBufferStatusCompleted) {
                status = GGML_STATUS_FAILED;
            } else {
                const enum ggml_op lead = ggml_graph_node(gf, kept[k])->op;
                op_seconds[lead] += cmd_buf.GPUEndTime - cmd_buf.GPUStartTime;
                op_kernels[lead] += 1;
                op_nodes[lead]   += covered;
                k += covered;
            }
        }
    }
    free(kept);

    if (status == GGML_STATUS_SUCCESS && ++n_graphs == REPORT_EVERY) {
        report();
    }
    return status;
}
