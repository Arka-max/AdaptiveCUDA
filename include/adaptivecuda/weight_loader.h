#pragma once

#include <string>
#include <unordered_map>
#include <cstdint>
#include <cstddef>
#include<vector>

#include "adaptivecuda/tensor_metadata.h"

class WeightLoader
{
private:

    std::string filePath;

    uint64_t dataStartOffset = 0;

    std::unordered_map<std::string, TensorMetadata> tensors;
    
    void loadHeader();

    void validateMetadata(const TensorMetadata& metadata) const;

    static float bf16ToFloat(uint16_t value);

public:

    WeightLoader(const std::string& path);

    const std::string& getFilePath() const;

    uint64_t getDataStartOffset() const;

    size_t getTensorCount() const;

    bool hasTensor(const std::string& name) const;

    const TensorMetadata& getTensorMetadata(const std::string& name) const;

    std::vector<float> loadTensor(const std::string& name) const;

};