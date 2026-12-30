cmake_minimum_required(VERSION 3.24)

project(AdaptiveCUDA LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_ARCHITECTURES 120)

find_package(CUDAToolkit REQUIRED)

add_executable(AdaptiveCUDA
    main.cpp
    src/kernels/hello.cu
    src/memory/tensor.cpp
    src/memory/kv_cache.cpp
    src/kernels/tensor_ops.cu
    src/models/weight_loader.cpp
    src/models/model_weights.cpp
    src/models/token_loader.cpp
    src/kernels/embedding.cu
    src/kernels/rmsnorm.cu
    src/kernels/linear.cu
    src/kernels/optimized.cu
    src/models/kernel_benchmark.cpp
    src/kernels/rope.cu
    src/kernels/attention.cu
    src/kernels/softmax.cu
    src/kernels/activation.cu
    src/models/model_config.cpp
    src/models/transformer_layer.cpp
    src/models/model.cpp
    src/kernels/sampling.cu
    src/models/generation.cpp
)

target_include_directories(AdaptiveCUDA PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/third_party
)

target_link_libraries(AdaptiveCUDA PRIVATE CUDA::cudart CUDA::cublas)
