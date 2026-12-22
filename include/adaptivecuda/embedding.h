#pragma once

void launchEmbeddingKernel(
    const int* tokenIds,
    const float* embeddingMatrix,
    float* output,
    int numTokens,
    int hiddenDim,
    int threadsPerBlock = 256
);