#pragma once
#include <vector>

std::vector<float> cpuSiLU(const std::vector<float>& input);
void launchSiLUKernel(const float* input, float* output, int count, int threads = 256);
void launchMultiplyKernel(const float* a, const float* b, float* output,
    int count, int threads = 256);
