#include "adaptivecuda/weight_loader.h"

#include <fstream>
#include <stdexcept>
#include <nlohmann/json.hpp>
#include<limits>
#include <cstring>

using namespace std;
using json = nlohmann::json;

using namespace std;

WeightLoader::WeightLoader(const string& path)
{
    filePath = path;

    loadHeader();
}

void WeightLoader::loadHeader()
{
    ifstream file(filePath, ios::binary);

    if (!file)
    {
        throw runtime_error("Unable to open model file");
    }

    uint64_t headerSize = 0;

    file.read(
        reinterpret_cast<char*>(&headerSize),
        sizeof(headerSize)
    );

    if (!file)
    {
        throw runtime_error("Unable to read header size");
    }

    if (headerSize == 0 || headerSize > 100000000)
    {
        throw runtime_error("Invalid header size");
    }

    string header(headerSize, '\0');

    file.read(header.data(), headerSize);

    if (!file)
    {
        throw runtime_error("Unable to read JSON header");
    }

    dataStartOffset = sizeof(headerSize) + headerSize;

    json parsedHeader = json::parse(header);

    for (const auto& [name, tensor] : parsedHeader.items())
    {
        if (name == "__metadata__")
        {
            continue;
        }

        TensorMetadata metadata;

        metadata.name = name;

        metadata.dtype =
            tensor.at("dtype").get<string>();

        metadata.shape =
            tensor.at("shape").get<vector<int>>();

        metadata.startOffset =
            tensor.at("data_offsets").at(0).get<uint64_t>();

        metadata.endOffset =
            tensor.at("data_offsets").at(1).get<uint64_t>();

        validateMetadata(metadata);

        tensors[name] = metadata;
    }
}

const string& WeightLoader::getFilePath() const
{
    return filePath;
}

uint64_t WeightLoader::getDataStartOffset() const
{
    return dataStartOffset;
}

size_t WeightLoader::getTensorCount() const
{
    return tensors.size();
}

bool WeightLoader::hasTensor(const string& name) const
{
    return tensors.find(name) != tensors.end();
}

const TensorMetadata& WeightLoader::getTensorMetadata(const string& name) const
{
    return tensors.at(name);
}

vector<float> WeightLoader::loadTensor(const string& name) const
{
    const TensorMetadata& metadata = getTensorMetadata(name);

    ifstream file(filePath, ios::binary | ios::ate);

    if (!file)
    {
        throw runtime_error("Unable to open model file");
    }

    streamoff fileSize = file.tellg();

    if (fileSize < 0 ||
        dataStartOffset > static_cast<uint64_t>(fileSize) ||
        metadata.endOffset < metadata.startOffset ||
        metadata.endOffset >
            static_cast<uint64_t>(fileSize) - dataStartOffset)
    {
        throw runtime_error("Invalid tensor offsets");
    }

    uint64_t absoluteOffset =
        dataStartOffset + metadata.startOffset;

    uint64_t numBytes = metadata.getNumBytes();

    size_t numElements = metadata.getNumElements();

    file.seekg(absoluteOffset, ios::beg);

    if (!file)
    {
        throw runtime_error("Unable to locate tensor");
    }

    vector<float> weights(numElements);

    if (numElements == 0)
    {
        return weights;
    }

    if (metadata.dtype == "F32")
    {
        file.read(reinterpret_cast<char*>(weights.data()),static_cast<streamsize>(numBytes)
        );

        if (!file)
        {
            throw runtime_error("Unable to read FP32 weights");
        }
    }
    else if (metadata.dtype == "BF16")
    {
        vector<uint16_t> bf16Weights(numElements);

        file.read(reinterpret_cast<char*>(bf16Weights.data()),
        static_cast<streamsize>(numBytes));

        if (!file)
        {
            throw runtime_error("Unable to read BF16 weights");
        }

        for (size_t i = 0; i < numElements; i++)
        {
            weights[i] = bf16ToFloat(bf16Weights[i]);
        }
    }
    else
    {
        throw runtime_error(
            "Unsupported data type: " + metadata.dtype
        );
    }

    return weights;
}

void WeightLoader::validateMetadata(const TensorMetadata& metadata) const
{
    size_t elementSize = 0;

    if (metadata.dtype == "F32")
    {
        elementSize = sizeof(float);
    }
    else if (metadata.dtype == "BF16")
    {
        elementSize = sizeof(uint16_t);
    }
    else
    {
        throw runtime_error("Unsupported data type: " + metadata.dtype);
    }

    if (metadata.endOffset < metadata.startOffset)
    {
        throw runtime_error("Invalid offsets: " + metadata.name);
    }

    size_t numElements = 1;

    for (int dim : metadata.shape)
    {
        if (dim < 0)
        {
            throw runtime_error("Negative dimension: " + metadata.name);
        }

        if (dim != 0 && numElements > numeric_limits<size_t>::max() / dim)
        {
            throw runtime_error("Tensor size overflow: " + metadata.name);
        }

        numElements *= dim;
    }

    if (numElements >
        numeric_limits<size_t>::max() / elementSize)
    {
        throw runtime_error(
            "Byte size overflow: " + metadata.name
        );
    }

    size_t expectedBytes =
        numElements * elementSize;

    uint64_t actualBytes =
        metadata.getNumBytes();

    if (expectedBytes != actualBytes)
    {
        throw runtime_error(
            "Tensor byte size mismatch: " + metadata.name
        );
    }
}

float WeightLoader::bf16ToFloat(uint16_t value)
{
    uint32_t bits = static_cast<uint32_t>(value) << 16;

    float result;

    memcpy(&result, &bits, sizeof(float));

    return result;
}