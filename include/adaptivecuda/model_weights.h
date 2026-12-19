#pragma once

#include <string>
#include <unordered_map>
#include <memory>
#include <cstddef>

#include "adaptivecuda/tensor.h"
#include "adaptivecuda/weight_loader.h"

class ModelWeights
{
private:

    std::unordered_map<std::string,std::unique_ptr<Tensor>> weights;

public:

    void loadWeight(const WeightLoader& loader,const std::string& name);

    bool hasWeight(const std::string& name) const;

    Tensor& get(const std::string& name);

    size_t getWeightCount() const;

    size_t getTotalBytes() const;

    void clear();
};