#include <cuda_runtime.h>
#include <stdexcept>
#include "adaptivecuda/tensor_ops.h"

using namespace std;

__global__ void addKernel(const float* A,const float* B,float* C,size_t n)
{
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n)
    {
        C[idx] = A[idx] + B[idx];
    }
}

void tensorAddAsync(Tensor& A, Tensor& B, Tensor& C)
{
    if (A.getShape() != B.getShape() || A.getShape() != C.getShape())
    {
        throw invalid_argument("Tensor shape mismatch");
    }

    size_t n = A.getNumElements();

    int threadsPerBlock = 256;

    int blocks = static_cast<int>((n + threadsPerBlock - 1) / threadsPerBlock);

    addKernel<<<blocks, threadsPerBlock>>>(A.getData(),B.getData(),C.getData(),n);

    cudaError_t status = cudaGetLastError();

    if (status != cudaSuccess)
    {
        throw runtime_error(cudaGetErrorString(status));
    }

}

void tensorAdd(Tensor& A, Tensor& B, Tensor& C)
{
    tensorAddAsync(A, B, C);
    cudaError_t status = cudaDeviceSynchronize();

    if (status != cudaSuccess)
    {
        throw runtime_error(cudaGetErrorString(status));
    }
}

__global__ void biasKernel(float* output, const float* bias, int count, int cols)
{
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) output[index] += bias[index % cols];
}

void launchBias(float* output, const float* bias, int rows, int cols)
{
    if (rows <= 0 || cols <= 0) throw invalid_argument("Invalid bias dimensions");
    int count = rows * cols;
    biasKernel<<<(count + 255) / 256, 256>>>(output, bias, count, cols);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) throw runtime_error(cudaGetErrorString(status));
}
