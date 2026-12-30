#pragma once
#include "adaptivecuda/model_config.h"
#include "adaptivecuda/tensor.h"
#include <memory>

class KVCache
{
    int layers, capacity, heads, dim;
    int length = 0;
    size_t bytes;
    std::unique_ptr<Tensor> keys, values;

public:
    KVCache(const ModelConfig& config, int maxLength);
    size_t offset(int layer, int position) const;
    float* key(int layer);
    float* value(int layer);
    void append(int layer, Tensor& k, Tensor& v);
    void advance(int count);
    void reset();
    void clear();
    int size() const;
    int limit() const;
    size_t memoryBytes() const;
    void check(const ModelConfig& config, int count) const;
};
