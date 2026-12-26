#pragma once

void launchNaiveLinearKernel(const float* input, const float* weight, float* output,
    int numTokens, int inputDim, int outputDim);

void launchTiledLinearKernel(const float* input, const float* weight, float* output,
    int numTokens, int inputDim, int outputDim, int tileSize);
