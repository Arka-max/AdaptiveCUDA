#pragma once

#include <vector>
#include <cstddef>

class Tensor
{
private:

    std::vector<int> shape;
    std::vector<size_t> strides;

    size_t numElements;
    size_t numBytes;

    float* data = nullptr;

    void calculateStrides();

public:

    Tensor(const std::vector<int>& dimensions);

    ~Tensor();

    Tensor(const Tensor&) = delete;

    Tensor& operator=(const Tensor&) = delete;

    const std::vector<int>& getShape() const;

    const std::vector<size_t>& getStrides() const;

    size_t getNumElements() const;

    size_t getNumBytes() const;

    float* getData();

    void copyFromHost(const std::vector<float>& hostData);

    std::vector<float> copyToHost() const;
};