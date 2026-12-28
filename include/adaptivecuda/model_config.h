#pragma once

struct ModelConfig
{
    int hiddenDim, intermediateDim, numLayers, numHeads, numKVHeads, headDim;
    int vocabSize, maxPositionEmbeddings;
    float rmsNormEpsilon, ropeTheta;
    bool tieWordEmbeddings;

    ModelConfig();
    int checkedLength(int numTokens) const;
};
