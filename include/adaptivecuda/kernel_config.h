#pragma once

enum class Linear { Naive, Tiled8, Tiled16, Tiled32, SharedGEMV, WarpGEMV };

struct KernelConfig
{
    Linear matrix = Linear::Tiled8;
    Linear vectorKernel = Linear::Tiled8;
    bool warpNorm = false;
    bool warpSoftmax = false;
    bool fused = false;
    int threads = 256;

    void project(const float* x, const float* weight, float* y,
        int rows, int inputDim, int outputDim) const;
    void norm(const float* x, const float* gamma, float* y,
        int rows, int cols, float epsilon) const;
    void softmax(const float* x, float* y, int rows, int cols) const;
    void swiglu(const float* gate, const float* up, float* temp, float* y, int count) const;
};

KernelConfig optimizedKernels();
bool benchmarkKernels();
