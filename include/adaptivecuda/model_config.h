#pragma once
#include <string>
#include "adaptivecuda/kernel_config.h"

struct ModelConfig
{
    KernelConfig kernels;
    int hiddenDim, intermediateDim, numLayers, numHeads, numKVHeads, headDim;
    int vocabSize, maxPositionEmbeddings;
    float rmsNormEpsilon, ropeTheta;
    bool tieWordEmbeddings;

    std::string name, directory, modelType, dtype;
    bool qkvBias;
    explicit ModelConfig(const std::string& selected = "smollm2");
    int checkedLength(int numTokens) const;
};
