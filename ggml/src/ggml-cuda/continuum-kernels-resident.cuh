// Continuum: the engine's kernels are resident before any memory is planned around them.
//
// Under CUDA 12+ lazy module loading, a kernel's code is loaded into device memory on its first launch. mul_mat_q runs
// only for batched prefill, so its first launch came after the KV cache had filled the GPU, and the load failed as
// "shared object initialization failed" at cudaFuncSetAttribute (the 5090, 2026-11-30 15:06Z and 23:11Z, 79 MiB free).
// Loading every module when the CUDA context is created puts the code in memory first; the free memory the engine
// reports afterwards (the model loader's per-device free line) is what is left once it is resident.
//
// The CUDA runtime offers one control for this, read once when the driver initializes, so it is set here, before the
// first CUDA call. It is how this engine starts, not a setting: it is set unconditionally.
#pragma once

void ggml_cuda_continuum_kernels_resident();
