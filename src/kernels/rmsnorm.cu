#include "adaptivecuda/rmsnorm.h"

#include <cuda_runtime.h>
#include <stdexcept>
#include <cstddef>
#include <cmath>

using namespace std;

__global__ void rmsNormKernel(
    const float* input,
    const float* gamma,
    float* output,
    int hiddenDim,
    float epsilon
)
{
    // Step 1: Allocate shared memory

    extern __shared__ float temp[];

    // Step 2: Identify thread and token

    int tid = threadIdx.x;

    int token = blockIdx.x;

    size_t offset = static_cast<size_t>(token) * hiddenDim;

    // Step 3: Calculate local sum of squares

    float localSum = 0.0f;

    for (int col = tid; col < hiddenDim; col += blockDim.x)
    {
        float value = input[offset + col];

        localSum += value * value;
    }

    // Step 4: Store partial sums

    temp[tid] = localSum;

    __syncthreads();

    // Step 5: Parallel reduction

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2)
    {
        if (tid < stride)
        {
            temp[tid] += temp[tid + stride];
        }

        __syncthreads();
    }

    // Step 6: Calculate inverse RMS

    float invRMS = rsqrtf(temp[0] / hiddenDim + epsilon);

    // Step 7: Normalize and apply gamma

    for (int col = tid; col < hiddenDim; col += blockDim.x)
    {
        output[offset + col] = input[offset + col]* invRMS * gamma[col];
    }
}

void launchRMSNormKernel(
    const float* input,
    const float* gamma,
    float* output,
    int numTokens,
    int hiddenDim,
    float epsilon,
    int threadsPerBlock
)
{
    if (numTokens <= 0 || hiddenDim <= 0)
    {
        throw invalid_argument( "Invalid RMSNorm dimensions" );
    }

    if (threadsPerBlock <= 0 || threadsPerBlock > 1024)
    {
        throw invalid_argument("Invalid threads per block");
    }

    if ((threadsPerBlock & (threadsPerBlock - 1)) != 0)
    {
        throw invalid_argument("Threads per block must be a power of two" );
    }

    if (!isfinite(epsilon) || epsilon <= 0.0f)
    {
        throw invalid_argument("Invalid epsilon");
    }

    int blocks = numTokens;

    size_t sharedMemBytes = threadsPerBlock * sizeof(float);

    rmsNormKernel<<<blocks, threadsPerBlock, sharedMemBytes>>>(
        input,
        gamma,
        output,
        hiddenDim,
        epsilon
    );

    cudaError_t error = cudaGetLastError();

    if (error != cudaSuccess)
    {
        throw runtime_error(cudaGetErrorString(error));
    }
}