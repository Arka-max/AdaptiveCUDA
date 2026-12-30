#pragma once
#include "adaptivecuda/kv_cache.h"

#include "adaptivecuda/model_config.h"
#include "adaptivecuda/model_weights.h"

// ModelWeights owns the tensors. These references avoid lookups during inference.
struct LayerWeights
{
    Tensor &inputNorm, &q, &k, &v, &o, &postNorm, &gate, &up, &down;
    Tensor *qBias = nullptr, *kBias = nullptr, *vBias = nullptr;
};

struct LayerBuffers
{
    int numTokens;
    Tensor norm, q, k, v, scores, probabilities, context, attention;
    Tensor residual, gate, up, activated, product, down;

    LayerBuffers(const ModelConfig& config, int tokens, int past = 0);
};

Tensor& checkedWeight(ModelWeights& weights, const WeightLoader& loader,
    const std::string& name, const std::vector<int>& shape);

LayerWeights loadLayer(ModelWeights& weights, const WeightLoader& loader,
    const ModelConfig& config, int layerIndex, bool inspect = false);

void decoderLayer(const ModelConfig& config, const LayerWeights& weights,
    LayerBuffers& buffers, Tensor& input, Tensor& output, KVCache* cache = nullptr,
    int layerIndex = 0);
