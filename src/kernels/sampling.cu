#include "adaptivecuda/sampling.h"
#include <cuda_runtime.h>
#include <cmath>
#include <stdexcept>

using namespace std;

int cpuArgmax(const vector<float>& scores)
{
    if (scores.empty()) throw invalid_argument("Empty logits");
    int best = 0;
    for (int i = 0; i < int(scores.size()); i++)
    {
        if (!isfinite(scores[i])) throw invalid_argument("Nonfinite score");
        if (scores[i] > scores[best]) best = i;
    }
    return best;
}

__global__ void argmaxKernel(const float* scores, int count, int* result)
{
    __shared__ float values[256];
    __shared__ int indices[256];
    int tid = threadIdx.x;
    int best = count;
    for (int i = tid; i < count; i += blockDim.x)
    {
        if (!isfinite(scores[i]))
        {
            best = -1;
            break;
        }
        if (best == count || scores[i] > scores[best]) best = i;
    }
    indices[tid] = best;
    values[tid] = best >= 0 && best < count ? scores[best] : 0;
    __syncthreads();

    // -1 propagates invalid scores. Empty lanes use count and never win.
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2)
    {
        if (tid < stride)
        {
            int other = tid + stride;
            int a = indices[tid];
            int b = indices[other];
            bool higher = values[other] > values[tid];
            bool earlier = values[other] == values[tid] && b < a;
            if (b == -1 || (a != -1 && b != count && (a == count || higher || earlier)))
            {
                indices[tid] = b;
                values[tid] = values[other];
            }
        }
        __syncthreads();
    }
    if (tid == 0) *result = indices[0];
}

void launchArgmaxKernel(const float* scores, int count, int* result)
{
    if (count <= 0) throw invalid_argument("Empty logits");
    argmaxKernel<<<1, 256>>>(scores, count, result);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) throw runtime_error(cudaGetErrorString(error));
}
