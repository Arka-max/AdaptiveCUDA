#include "adaptivecuda/kernel_config.h"
#include "adaptivecuda/linear.h"
#include "adaptivecuda/activation.h"
#include "adaptivecuda/softmax.h"
#include "adaptivecuda/rmsnorm.h"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdexcept>

using namespace std;

static void validate(int threads, int rows, int cols)
{
    if ((threads != 64 && threads != 128 && threads != 256 && threads != 512)
        || rows <= 0 || cols <= 0)
    {
        throw invalid_argument("Invalid kernel dimensions or block size");
    }
}

static void checkLaunch()
{
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) throw runtime_error(cudaGetErrorString(error));
}

// All 32 lanes participate. Lanes without data supply zero or negative infinity.
// Each shuffle reads a neighbour's register, halving the distance each step.
__device__ float warpSum(float x)
{
    for (int step = 16; step > 0; step /= 2)
    {
        x += __shfl_down_sync(0xffffffff, x, step);
    }
    return x;
}

__device__ float warpMax(float x)
{
    for (int step = 16; step > 0; step /= 2)
    {
        x = fmaxf(x, __shfl_down_sync(0xffffffff, x, step));
    }
    return x;
}

__device__ float blockReduce(float x, float* partial, bool maximum)
{
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    x = maximum ? warpMax(x) : warpSum(x);
    if (lane == 0) partial[warp] = x;
    __syncthreads();
    // Warp zero combines one partial result per warp.
    if (warp == 0)
    {
        float neutral = maximum ? -CUDART_INF_F : 0.0f;
        x = lane < blockDim.x / 32 ? partial[lane] : neutral;
        x = maximum ? warpMax(x) : warpSum(x);
        if (lane == 0) partial[0] = x;
    }
    __syncthreads();
    float result = partial[0];
    __syncthreads();
    return result;
}

__global__ void gemvKernel(const float* x, const float* weight, float* y,
    int inputDim, bool warp)
{
    extern __shared__ float temp[];
    int tid = threadIdx.x;
    // One block per output. Adjacent threads read adjacent columns of W.
    size_t offset = size_t(blockIdx.x) * inputDim;
    float sum = 0;
    for (int i = tid; i < inputDim; i += blockDim.x)
    {
        sum += x[i] * weight[offset + i];
    }
    if (warp)
    {
        sum = blockReduce(sum, temp, false);
    }
    else
    {
        temp[tid] = sum;
        __syncthreads();
        for (int stride = blockDim.x / 2; stride > 0; stride /= 2)
        {
            if (tid < stride) temp[tid] += temp[tid + stride];
            __syncthreads();
        }
        sum = temp[0];
    }
    if (tid == 0) y[blockIdx.x] = sum;
}

__global__ void warpRMSNormKernel(const float* x, const float* gamma, float* y,
    int cols, float epsilon)
{
    extern __shared__ float partial[];
    size_t start = size_t(blockIdx.x) * cols;
    float sum = 0;
    for (int i = threadIdx.x; i < cols; i += blockDim.x)
    {
        float value = x[start + i];
        sum += value * value;
    }
    float scale = rsqrtf(blockReduce(sum, partial, false) / cols + epsilon);
    for (int i = threadIdx.x; i < cols; i += blockDim.x)
    {
        y[start + i] = x[start + i] * scale * gamma[i];
    }
}

__global__ void warpSoftmaxKernel(const float* x, float* y, int cols)
{
    extern __shared__ float partial[];
    size_t start = size_t(blockIdx.x) * cols;
    float maximum = -CUDART_INF_F;
    for (int i = threadIdx.x; i < cols; i += blockDim.x)
    {
        maximum = fmaxf(maximum, x[start + i]);
    }
    maximum = blockReduce(maximum, partial, true);
    float sum = 0;
    for (int i = threadIdx.x; i < cols; i += blockDim.x)
    {
        float value = expf(x[start + i] - maximum);
        y[start + i] = value;
        sum += value;
    }
    sum = blockReduce(sum, partial, false);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) y[start + i] /= sum;
}

__global__ void fusedSwiGLUKernel(const float* gate, const float* up, float* y, int count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
    {
        // Keep the activation in registers, saving one global write and read.
        float x = gate[i];
        float e = expf(-fabsf(x));
        float sigmoid = x < 0 ? e / (1 + e) : 1 / (1 + e);
        y[i] = x * sigmoid * up[i];
    }
}

KernelConfig optimizedKernels()
{
    KernelConfig config;
    config.vectorKernel = Linear::WarpGEMV;
    config.warpNorm = config.warpSoftmax = config.fused = true;
    config.threads = 128;
    return config;
}

void KernelConfig::project(const float* x, const float* weight, float* y,
    int rows, int inputDim, int outputDim) const
{
    validate(threads, rows, inputDim);
    if (outputDim <= 0) throw invalid_argument("Invalid output dimension");
    Linear kind = rows == 1 ? vectorKernel : matrix;
    if (kind == Linear::SharedGEMV || kind == Linear::WarpGEMV)
    {
        if (rows != 1) throw invalid_argument("GEMV requires one input row");
        bool warp = kind == Linear::WarpGEMV;
        int entries = warp ? threads / 32 : threads;
        gemvKernel<<<outputDim, threads, entries * sizeof(float)>>>(x, weight, y, inputDim, warp);
        checkLaunch();
    }
    else if (kind == Linear::Naive)
    {
        launchNaiveLinearKernel(x, weight, y, rows, inputDim, outputDim);
    }
    else
    {
        int tile = 8;
        if (kind == Linear::Tiled16) tile = 16;
        if (kind == Linear::Tiled32) tile = 32;
        launchTiledLinearKernel(x, weight, y, rows, inputDim, outputDim, tile);
    }
}

void KernelConfig::norm(const float* x, const float* gamma, float* y,
    int rows, int cols, float epsilon) const
{
    validate(threads, rows, cols);
    if (!warpNorm) return launchRMSNormKernel(x, gamma, y, rows, cols, epsilon, threads);
    warpRMSNormKernel<<<rows, threads, threads / 32 * sizeof(float)>>>(x, gamma, y, cols, epsilon);
    checkLaunch();
}

void KernelConfig::softmax(const float* x, float* y, int rows, int cols) const
{
    validate(threads, rows, cols);
    if (!warpSoftmax) return launchSoftmaxKernel(x, y, rows, cols, threads);
    warpSoftmaxKernel<<<rows, threads, threads / 32 * sizeof(float)>>>(x, y, cols);
    checkLaunch();
}

void KernelConfig::swiglu(const float* gate, const float* up, float* temp, float* y, int count) const
{
    validate(threads, 1, count);
    if (!fused)
    {
        launchSiLUKernel(gate, temp, count, threads);
        launchMultiplyKernel(temp, up, y, count, threads);
        return;
    }
    fusedSwiGLUKernel<<<1 + (count - 1) / threads, threads>>>(gate, up, y, count);
    checkLaunch();
}
