#include "adaptivecuda/model_weights.h"

#include <stdexcept>
#include <utility>

using namespace std;

void ModelWeights::loadWeight(const WeightLoader& loader,const string& name)
{
    if (hasWeight(name))
    {
        return;
    }

    const TensorMetadata& metadata = loader.getTensorMetadata(name);

    vector<float> cpuWeights = loader.loadTensor(name);

    unique_ptr<Tensor> gpuTensor = make_unique<Tensor>(metadata.shape);

    gpuTensor->copyFromHost(cpuWeights);

    weights.emplace(name, std::move(gpuTensor));
}

bool ModelWeights::hasWeight(const string& name) const
{
    return weights.find(name) != weights.end();
}

Tensor& ModelWeights::get(const string& name)
{
    return *weights.at(name);
}

size_t ModelWeights::getWeightCount() const
{
    return weights.size();
}

size_t ModelWeights::getTotalBytes() const
{
    size_t totalBytes = 0;

    for (const auto& [name, tensor] : weights)
    {
        totalBytes += tensor->getNumBytes();
    }

    return totalBytes;
}

void ModelWeights::clear()
{
    weights.clear();
}