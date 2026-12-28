#pragma once
#include <vector>

int cpuArgmax(const std::vector<float>& scores);
void launchArgmaxKernel(const float* scores, int count, int* result);
