#include "adaptivecuda/softmax.h"

#include <cuda_runtime.h>
#include <stdexcept>

using namespace std;

#include <math_constants.h>

__global__ void softmaxKernel(const float* input, float* output, int cols)
{
    extern __shared__ float temp[];
    int tid = threadIdx.x;
    size_t offset = size_t(blockIdx.x) * cols;

    // Inactive threads cannot increase the maximum.
    float maximum = -CUDART_INF_F;
    for (int col = tid; col < cols; col += blockDim.x)
    {
        maximum = fmaxf(maximum, input[offset + col]);
    }
    temp[tid] = maximum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2)
    {
        if (tid < stride)
        {
            temp[tid] = fmaxf(temp[tid], temp[tid + stride]);
        }
        __syncthreads();
    }
    maximum = temp[0];
    // All threads must read the maximum before reusing temp for the sum.
    __syncthreads();

    float sum = 0.0f;
    for (int col = tid; col < cols; col += blockDim.x)
    {
        float value = expf(input[offset + col] - maximum);
        output[offset + col] = value;
        sum += value;
    }
    temp[tid] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2)
    {
        if (tid < stride)
        {
            temp[tid] += temp[tid + stride];
        }
        __syncthreads();
    }

    for (int col = tid; col < cols; col += blockDim.x)
    {
        output[offset + col] /= temp[0];
    }
}

void launchSoftmaxKernel(const float* input, float* output, int rows,
    int cols, int threadsPerBlock)
{
    if (rows <= 0 || cols <= 0 || threadsPerBlock <= 0 || threadsPerBlock > 1024 ||
        (threadsPerBlock & (threadsPerBlock - 1)) != 0)
    {
        throw invalid_argument("Invalid softmax configuration");
    }
    softmaxKernel<<<rows, threadsPerBlock, threadsPerBlock * sizeof(float)>>>(
        input, output, cols);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess)
    {
        throw runtime_error(cudaGetErrorString(error));
    }
}
