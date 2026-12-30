#include "adaptivecuda/attention.h"

#include <cuda_runtime.h>
#include <stdexcept>

using namespace std;

#include <math_constants.h>

__global__ void attentionScoresKernel(const float* q, const float* k, float* scores,
    int numTokens, int numHeads, int numKVHeads, int headDim, int past)
{
    int keys = past + numTokens;
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= numHeads * numTokens * (numTokens + past))
    {
        return;
    }

    // Scores are [query head, query position, key position].
    int col = index % keys;
    int row = (index / keys) % numTokens;
    int queryHead = index / keys / numTokens;
    if (col > past + row)
    {
        scores[index] = -CUDART_INF_F;
        return;
    }

    int kvHead = queryHead / (numHeads / numKVHeads);
    int qOffset = (row * numHeads + queryHead) * headDim;
    int kOffset = (col * numKVHeads + kvHead) * headDim;
    float sum = 0.0f;
    for (int i = 0; i < headDim; i++)
    {
        sum += q[qOffset + i] * k[kOffset + i];
    }
    scores[index] = sum / sqrtf(float(headDim));
}

__global__ void attentionOutputKernel(const float* probabilities, const float* v, float* output,
    int numTokens, int numHeads, int numKVHeads, int headDim, int past)
{
    int keys = past + numTokens;
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= numTokens * numHeads * headDim)
    {
        return;
    }

    // Writing [token, head, dimension] already concatenates the heads.
    int row = index / headDim / numHeads;
    int queryHead = (index / headDim) % numHeads;
    int kvHead = queryHead / (numHeads / numKVHeads);
    int dim = index % headDim;
    float sum = 0.0f;
    for (int col = 0; col <= past + row; col++)
    {
        int pIndex = (queryHead * numTokens + row) * keys + col;
        int vIndex = (col * numKVHeads + kvHead) * headDim + dim;
        sum += probabilities[pIndex] * v[vIndex];
    }
    output[index] = sum;
}

static void validateAttention(int numTokens, int numHeads, int numKVHeads, int headDim,
    int threadsPerBlock)
{
    if (numTokens <= 0 || numHeads <= 0 || numKVHeads <= 0 || numHeads % numKVHeads ||
        headDim <= 0 || threadsPerBlock <= 0 || threadsPerBlock > 1024)
    {
        throw invalid_argument("Invalid attention configuration");
    }
}

void launchAttentionScoresKernel(const float* q, const float* k, float* scores,
    int numTokens, int numHeads, int numKVHeads, int headDim, int threadsPerBlock, int past)
{
    if (past < 0) throw invalid_argument("Negative cached length");
    validateAttention(numTokens, numHeads, numKVHeads, headDim, threadsPerBlock);
    int elements = numHeads * numTokens * (numTokens + past);
    int blocks = (elements + threadsPerBlock - 1) / threadsPerBlock;
    attentionScoresKernel<<<blocks, threadsPerBlock>>>(q, k, scores,
        numTokens, numHeads, numKVHeads, headDim, past);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess)
    {
        throw runtime_error(cudaGetErrorString(error));
    }
}

void launchAttentionOutputKernel(const float* probabilities, const float* v, float* output,
    int numTokens, int numHeads, int numKVHeads, int headDim, int threadsPerBlock, int past)
{
    if (past < 0) throw invalid_argument("Negative cached length");
    validateAttention(numTokens, numHeads, numKVHeads, headDim, threadsPerBlock);
    int elements = numHeads * numTokens * headDim;
    int blocks = (elements + threadsPerBlock - 1) / threadsPerBlock;
    attentionOutputKernel<<<blocks, threadsPerBlock>>>(probabilities, v, output,
        numTokens, numHeads, numKVHeads, headDim, past);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess)
    {
        throw runtime_error(cudaGetErrorString(error));
    }
}
