#pragma once

void launchSoftmaxKernel(const float* input, float* output, int rows,
    int cols, int threadsPerBlock);
