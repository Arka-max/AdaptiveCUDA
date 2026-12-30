#pragma once

void launchAttentionScoresKernel(const float* q, const float* k, float* scores,
    int numTokens, int numHeads, int numKVHeads, int headDim, int threadsPerBlock,
    int past = 0);

void launchAttentionOutputKernel(const float* probabilities, const float* v, float* output,
    int numTokens, int numHeads, int numKVHeads, int headDim, int threadsPerBlock,
    int past = 0);
