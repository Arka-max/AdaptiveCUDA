#pragma once
#include <cuda_runtime.h>
#include "adaptivecuda/transformer_layer.h"

struct Workspace
{
    LayerBuffers layer;
    Tensor first, second;
    std::unique_ptr<int, decltype(&cudaFree)> ids{nullptr, cudaFree};
    Workspace(const ModelConfig& config, int n, int past);
};

struct Model
{
    ModelConfig config;
    ModelWeights weights;
    std::vector<LayerWeights> layers;

    std::unique_ptr<Workspace> decode;
    double peakUsedMiB = 0;
    explicit Model(const std::string& selected = "smollm2");
    void forward(const std::vector<int>& ids, Tensor& logits, bool inspect = false,
        KVCache* cache = nullptr);
};

double freeMemoryMiB();
bool testModel(bool inspect);
