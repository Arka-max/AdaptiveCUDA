#include <cstdio>
#include <cuda_runtime.h>
#include "adaptivecuda/hello.h"

__global__ void helloKernel()
{
    printf("Hello from AdaptiveCUDA GPU!\n");
}

void launchHello()
{
    helloKernel<<<1, 1>>>();

    cudaDeviceSynchronize();
}