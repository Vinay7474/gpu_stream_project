// kernels.cu
// CUDA kernels compiled by nvcc.
// Linked into the faststream extension.

#include <cuda_runtime.h>

__global__ void process(char* data, int size)
{
    int idx    = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < size; i += stride)
        data[i] = data[i] + 1;
}
