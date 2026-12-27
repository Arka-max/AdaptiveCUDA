#pragma once

void launchRoPEKernel(const float* input, float* output, int numTokens,
    int numHeads, int headDim, float theta, int startPosition, int threadsPerBlock);
