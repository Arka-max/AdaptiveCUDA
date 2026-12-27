#include "adaptivecuda/rope.h"

#include <cuda_runtime.h>
#include <stdexcept>

using namespace std;

__global__ void ropeKernel(const float* input, float* output, int numTokens,
    int numHeads, int headDim, float theta, int startPosition)
{
    int pair = blockIdx.x * blockDim.x + threadIdx.x;
    int halfDim = headDim / 2;
    if (pair >= numTokens * numHeads * halfDim)
    {
        return;
    }

    // SmolLM2 pairs corresponding coordinates in the two halves of a head.
    int head = pair / halfDim;
    int i = pair % halfDim;
    int position = startPosition + head / numHeads;
    int index = head * headDim + i;
    float frequency = 1.0f / powf(theta, 2.0f * i / headDim);
    float angle = position * frequency;
    float c = cosf(angle);
    float s = sinf(angle);
    float first = input[index];
    float second = input[index + halfDim];
    output[index] = first * c - second * s;
    output[index + halfDim] = first * s + second * c;
}

void launchRoPEKernel(const float* input, float* output, int numTokens,
    int numHeads, int headDim, float theta, int startPosition, int threadsPerBlock)
{
    if (numTokens <= 0 || numHeads <= 0 || headDim <= 0 || headDim % 2 ||
        !isfinite(theta) || theta <= 0 || startPosition < 0 ||
        threadsPerBlock <= 0 || threadsPerBlock > 1024)
    {
        throw invalid_argument("Invalid RoPE configuration");
    }
    int pairs = numTokens * numHeads * (headDim / 2);
    int blocks = (pairs + threadsPerBlock - 1) / threadsPerBlock;
    ropeKernel<<<blocks, threadsPerBlock>>>(input, output, numTokens,
        numHeads, headDim, theta, startPosition);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess)
    {
        throw runtime_error(cudaGetErrorString(error));
    }
}
