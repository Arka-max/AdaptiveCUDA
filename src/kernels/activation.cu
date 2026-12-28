#include "adaptivecuda/activation.h"
#include <cuda_runtime.h>
#include <stdexcept>
#include <cmath>

using namespace std;

vector<float> cpuSiLU(const vector<float>& input)
{
    vector<float> output(input.size());
    for (size_t i = 0; i < input.size(); i++)
    {
        double x = input[i];
        output[i] = float(x * (1.0 + tanh(x / 2.0)) / 2.0);
    }
    return output;
}

__global__ void siluKernel(const float* input, float* output, int count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
    {
        // A non-positive exponent avoids overflow for large negative inputs.
        float x = input[i];
        float e = expf(-fabsf(x));
        float sigmoid = x < 0 ? e / (1 + e) : 1 / (1 + e);
        output[i] = x * sigmoid;
    }
}

__global__ void multiplyKernel(const float* a, const float* b, float* output, int count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
    {
        output[i] = a[i] * b[i];
    }
}

static int activationBlocks(int count, int threads)
{
    if (count <= 0 || threads <= 0 || threads > 1024)
    {
        throw invalid_argument("Invalid activation launch");
    }
    return 1 + (count - 1) / threads;
}

void launchSiLUKernel(const float* input, float* output, int count, int threads)
{
    int blocks = activationBlocks(count, threads);
    siluKernel<<<blocks, threads>>>(input, output, count);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess)
    {
        throw runtime_error(cudaGetErrorString(error));
    }
}

void launchMultiplyKernel(const float* a, const float* b, float* output,
    int count, int threads)
{
    int blocks = activationBlocks(count, threads);
    multiplyKernel<<<blocks, threads>>>(a, b, output, count);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess)
    {
        throw runtime_error(cudaGetErrorString(error));
    }
}
