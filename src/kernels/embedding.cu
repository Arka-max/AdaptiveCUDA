#include "adaptivecuda/embedding.h"

#include <cuda_runtime.h>
#include <stdexcept>
#include <cstddef>

using namespace std;

__global__ void embeddingKernel(const int* tokenIds,const float* embeddingMatrix,
    float* output, int hiddenDim)
{
    int tokenPosition = blockIdx.x;

    int tokenId = tokenIds[tokenPosition];

    int tid = threadIdx.x;

    for (int col = tid; col < hiddenDim; col += blockDim.x)
    {
        size_t inputIndex = static_cast<size_t>(tokenId) * hiddenDim + col;

        size_t outputIndex = static_cast<size_t>(tokenPosition) * hiddenDim + col;

        output[outputIndex] = embeddingMatrix[inputIndex];
    }
}

void launchEmbeddingKernel(const int* tokenIds,const float* embeddingMatrix,
    float* output,int numTokens,int hiddenDim,int threadsPerBlock)
{
    if (numTokens <= 0 || hiddenDim <= 0)
    {
        throw invalid_argument("Invalid embedding dimensions");
    }

    if (threadsPerBlock <= 0 || threadsPerBlock > 1024)
    {
        throw invalid_argument( "Invalid threads per block");
    }

    int blocks = numTokens;

    embeddingKernel<<<blocks, threadsPerBlock>>>(tokenIds,embeddingMatrix, output,
        hiddenDim);

    cudaError_t error = cudaGetLastError();

    if (error != cudaSuccess)
    {
        throw runtime_error(cudaGetErrorString(error));
    }
}