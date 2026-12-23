#pragma once

void launchRMSNormKernel(
    const float* input,
    const float* gamma,
    float* output,
    int numTokens,
    int hiddenDim,
    float epsilon,
    int threadsPerBlock = 256
);