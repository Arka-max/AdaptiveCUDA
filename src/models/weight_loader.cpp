#include "adaptivecuda/weight_loader.h"

using namespace std;

WeightLoader::WeightLoader(const string& path)
{
    filePath = path;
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