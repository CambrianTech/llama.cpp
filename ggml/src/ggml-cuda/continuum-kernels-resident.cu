// Continuum: see continuum-kernels-resident.cuh.

#include "continuum-kernels-resident.cuh"

#include <cstdlib>

void ggml_cuda_continuum_kernels_resident() {
#if defined(_WIN32)
    _putenv_s("CUDA_MODULE_LOADING", "EAGER");
#else
    setenv("CUDA_MODULE_LOADING", "EAGER", 1);
#endif
}
