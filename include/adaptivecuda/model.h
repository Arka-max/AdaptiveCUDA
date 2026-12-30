#pragma once
#include "adaptivecuda/transformer_layer.h"

struct Model
{
    ModelConfig config;
    ModelWeights weights;
    std::vector<LayerWeights> layers;

    Model();
    void forward(const std::vector<int>& ids, Tensor& logits, bool inspect = false,
        KVCache* cache = nullptr);
};

double freeMemoryMiB();
bool testModel(bool inspect);
