#pragma once
#include "adaptivecuda/kernel_config.h"

struct ModelConfig
{
    KernelConfig kernels;
    int hiddenDim, intermediateDim, numLayers, numHeads, numKVHeads, headDim;
    int vocabSize, maxPositionEmbeddings;
    float rmsNormEpsilon, ropeTheta;
    bool tieWordEmbeddings;

    ModelConfig();
    int checkedLength(int numTokens) const;
};
