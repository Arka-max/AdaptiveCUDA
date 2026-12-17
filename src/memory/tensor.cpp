#include "adaptivecuda/tensor.h"
#include <cuda_runtime.h>
#include <stdexcept>

using namespace std;

Tensor::Tensor(const vector<int>& dimensions)
{
    shape = dimensions;

    numElements = 1;

    for (int dim : shape)
    {
        if (dim <= 0)
        {
            throw invalid_argument("Invalid tensor dimension");
        }

        numElements *= dim;
    }

    numBytes = numElements * sizeof(float);

    calculateStrides();

    cudaError_t status = cudaMalloc(&data, numBytes);

    if (status != cudaSuccess)
    {
        throw runtime_error(cudaGetErrorString(status));
    }
}

Tensor::~Tensor()
{
    if (data != nullptr)
    {
        cudaFree(data);
    }
}

void Tensor::calculateStrides()
{
    strides.resize(shape.size());

    size_t stride = 1;

    for (size_t i = shape.size(); i > 0; i--)
    {
        strides[i - 1] = stride;

        stride *= shape[i - 1];
    }
}

const vector<int>& Tensor::getShape() const
{
    return shape;
}

const vector<size_t>& Tensor::getStrides() const
{
    return strides;
}

size_t Tensor::getNumElements() const
{
    return numElements;
}

size_t Tensor::getNumBytes() const
{
    return numBytes;
}

float* Tensor::getData()
{
    return data;
}
void Tensor::copyFromHost(const vector<float>& hostData)
{
    if (hostData.size() != numElements)
    {
        throw invalid_argument("Tensor size mismatch");
    }

    cudaError_t status = cudaMemcpy(data,hostData.data(),numBytes,
    cudaMemcpyHostToDevice);

    if (status != cudaSuccess)
    {
        throw runtime_error(cudaGetErrorString(status));
    }
}

vector<float> Tensor::copyToHost() const
{
    vector<float> hostData(numElements);

    cudaError_t status = cudaMemcpy(hostData.data(),data,numBytes,
    cudaMemcpyDeviceToHost);

    if (status != cudaSuccess)
    {
        throw runtime_error(cudaGetErrorString(status));
    }

    return hostData;
}