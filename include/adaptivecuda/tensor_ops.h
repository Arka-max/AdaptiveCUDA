#pragma once

#include "adaptivecuda/tensor.h"

void tensorAdd(Tensor& A, Tensor& B, Tensor& C);
void tensorAddAsync(Tensor& A, Tensor& B, Tensor& C);

void launchBias(float* output, const float* bias, int rows, int cols);
