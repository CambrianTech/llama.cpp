// Continuum fork: where a decode step's time goes on Metal, measured, behind GGML_METAL_TIMING=1.
//
// A step is host encode, GPU work, and the gap between one graph's GPU end and the next graph's GPU
// start (the CPU round trip: logits back, sample, build and submit the next step). Batching amortizes
// GPU work; it cannot amortize that gap. This names each part so the per-step overhead is measured,
// not guessed (CONTINUUM-ENGINE 4.1b': about 10.8 ms of a 19 ms token is fixed per step).
#pragma once

#import <Metal/Metal.h>

#ifdef __cplusplus
extern "C" {
#endif

// The graph's host encode begins (call at graph compute entry).
void ggml_metal_timing_encode_begin(int n_nodes);
// The graph's host encode is done and committed (call after the last command buffer is committed).
void ggml_metal_timing_encode_end(void);
// The graph's command buffers have completed (call in synchronize, after their status is checked).
void ggml_metal_timing_completed(const id<MTLCommandBuffer> * bufs, int n);

// GGML_METAL_TIMING=2: which kernels hold a step's GPU time (ggml-metal-timing-ops.m). When on, the graph is
// run by ggml_metal_timing_run_per_op in place of the production encode.
struct ggml_cgraph;
struct ggml_metal_device;
struct ggml_metal_fusion_info;
bool ggml_metal_timing_per_op(void);
// ggml_status as int: this header stays free of ggml.h.
int  ggml_metal_timing_run_per_op(struct ggml_metal_device * dev, struct ggml_cgraph * gf, struct ggml_metal_fusion_info * finfo);

#ifdef __cplusplus
}
#endif
