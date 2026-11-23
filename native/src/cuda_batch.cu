#include <cuda_runtime.h>
#include <cstdint>
#include "../include/abi.h"

__device__ __forceinline__ double smokeSampleDensity(const SamplePoint p) {
    return static_cast<double>(p.x) * 0.125
         + static_cast<double>(p.y) * 0.25
         - static_cast<double>(p.z) * 0.0625;
}

__global__ void evaluateSamplesKernel(
    const SamplePoint* __restrict__ input,
    double* __restrict__ output,
    uint32_t count
) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) {
        return;
    }
    output[i] = smokeSampleDensity(input[i]);
}

extern "C" cudaError_t dispatchSampleBatch(
    const SamplePoint* deviceInput,
    double* deviceOutput,
    uint32_t count,
    cudaStream_t stream
) {
    if (count == 0) {
        return cudaSuccess;
    }
    constexpr uint32_t threads = 256;
    const uint32_t blocks = (count + threads - 1) / threads;
    evaluateSamplesKernel<<<blocks, threads, 0, stream>>>(deviceInput, deviceOutput, count);
    return cudaPeekAtLastError();
}
