#include "adaptivecuda/linear.h"

#include <cuda_runtime.h>
#include <stdexcept>

using namespace std;

__global__ void naiveLinearKernel(const float* input, const float* weight, float* output,
    int numTokens, int inputDim, int outputDim)
{
    // One thread computes one output element.
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= numTokens || col >= outputDim)
    {
        return;
    }

    // Token row dotted with weight row col gives column col of X * W^T.
    float sum = 0.0f;
    for (int i = 0; i < inputDim; i++)
    {
        sum += input[row * inputDim + i] * weight[col * inputDim + i];
    }
    output[row * outputDim + col] = sum;
}

template<int TILE_SIZE>
__global__ void tiledLinearKernel(const float* input, const float* weight, float* output,
    int numTokens, int inputDim, int outputDim)
{
    __shared__ float sharedInput[TILE_SIZE][TILE_SIZE];
    __shared__ float sharedWeight[TILE_SIZE][TILE_SIZE];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row = blockIdx.y * TILE_SIZE + ty;
    int col = blockIdx.x * TILE_SIZE + tx;
    int weightRow = blockIdx.x * TILE_SIZE + ty;

    float sum = 0.0f;
    for (int start = 0; start < inputDim; start += TILE_SIZE)
    {
        // Load both tiles row-wise. Even padded threads must reach both barriers.
        int i = start + tx;
        sharedInput[ty][tx] = 0.0f;
        sharedWeight[ty][tx] = 0.0f;
        if (row < numTokens && i < inputDim)
        {
            sharedInput[ty][tx] = input[row * inputDim + i];
        }
        if (weightRow < outputDim && i < inputDim)
        {
            sharedWeight[ty][tx] = weight[weightRow * inputDim + i];
        }
        __syncthreads();

        // Read weight row tx as a column of the transposed matrix.
        for (int k = 0; k < TILE_SIZE; k++)
        {
            sum += sharedInput[ty][k] * sharedWeight[tx][k];
        }
        __syncthreads();
    }

    if (row < numTokens && col < outputDim)
    {
        output[row * outputDim + col] = sum;
    }
}

static dim3 linearGrid(int numTokens, int inputDim, int outputDim, int tileSize)
{
    if (numTokens <= 0 || inputDim <= 0 || outputDim <= 0)
    {
        throw invalid_argument("Invalid linear dimensions");
    }
    return dim3((outputDim + tileSize - 1) / tileSize,
        (numTokens + tileSize - 1) / tileSize);
}

void launchNaiveLinearKernel(const float* input, const float* weight, float* output,
    int numTokens, int inputDim, int outputDim)
{
    dim3 grid = linearGrid(numTokens, inputDim, outputDim, 16);
    naiveLinearKernel<<<grid, dim3(16, 16)>>>(input, weight, output,
        numTokens, inputDim, outputDim);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess)
    {
        throw runtime_error(cudaGetErrorString(error));
    }
}

void launchTiledLinearKernel(const float* input, const float* weight, float* output,
    int numTokens, int inputDim, int outputDim, int tileSize)
{
    if (tileSize != 8 && tileSize != 16 && tileSize != 32)
    {
        throw invalid_argument("Unsupported linear tile size");
    }
    dim3 grid = linearGrid(numTokens, inputDim, outputDim, tileSize);
    dim3 block(tileSize, tileSize);
    if (tileSize == 8)
    {
        tiledLinearKernel<8><<<grid, block>>>(input, weight, output,
            numTokens, inputDim, outputDim);
    }
    else if (tileSize == 16)
    {
        tiledLinearKernel<16><<<grid, block>>>(input, weight, output,
            numTokens, inputDim, outputDim);
    }
    else if (tileSize == 32)
    {
        tiledLinearKernel<32><<<grid, block>>>(input, weight, output,
            numTokens, inputDim, outputDim);
    }
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess)
    {
        throw runtime_error(cudaGetErrorString(error));
    }
}
