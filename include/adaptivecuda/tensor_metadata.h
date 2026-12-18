#pragma once

#include <string>
#include <vector>
#include <cstdint>
#include <cstddef>

struct TensorMetadata
{
    std::string name;

    std::string dtype;

    std::vector<int> shape;

    uint64_t startOffset = 0;

    uint64_t endOffset = 0;

    size_t getNumElements() const
    {
        size_t numElements = 1;

        for (int dim : shape)
        {
            numElements *= dim;
        }

        return numElements;
    }

    uint64_t getNumBytes() const
    {
        return endOffset - startOffset;
    }
};