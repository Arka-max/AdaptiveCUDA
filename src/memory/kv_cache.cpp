#include "adaptivecuda/kv_cache.h"
#include <cuda_runtime.h>
#include <stdexcept>
#include <cstdint>

using namespace std;

static void checkCache(cudaError_t error)
{
    if (error != cudaSuccess) throw runtime_error(cudaGetErrorString(error));
}

KVCache::KVCache(const ModelConfig& config, int maxLength)
    : layers(config.numLayers), capacity(config.checkedLength(maxLength)),
      heads(config.numKVHeads), dim(config.headDim)
{
    vector<int> shape = {layers, capacity, heads, dim};
    bytes = 2 * sizeof(float);
    for (int axis : shape)
    {
        if (axis <= 0 || bytes > SIZE_MAX / axis) throw overflow_error("Invalid cache shape");
        bytes *= axis;
    }
    size_t available, total;
    checkCache(cudaMemGetInfo(&available, &total));
    // Reserve room for the largest prefill, including both attention matrices.
    size_t n = capacity;
    size_t scratch = sizeof(float) * (n * (8 * config.hiddenDim + 2 * heads * dim +
        4 * config.intermediateDim + 1) + 2 * n * n * config.numHeads + config.vocabSize);
    if (bytes > available || scratch > available - bytes)
    {
        throw runtime_error("Insufficient GPU memory for cache and prefill");
    }
    keys = make_unique<Tensor>(shape);
    values = make_unique<Tensor>(shape);
}

size_t KVCache::offset(int layer, int position) const
{
    if (!keys || layer < 0 || layer >= layers || position < 0 || position >= capacity)
    {
        throw out_of_range("Invalid cache layer or position");
    }
    // Each layer owns capacity consecutive rows of [KV head, coordinate].
    return (size_t(layer) * capacity + position) * heads * dim;
}

float* KVCache::key(int layer)
{
    size_t start = offset(layer, 0);
    return keys->getData() + start;
}

float* KVCache::value(int layer)
{
    size_t start = offset(layer, 0);
    return values->getData() + start;
}

void KVCache::check(const ModelConfig& config, int count) const
{
    if (!keys || config.numLayers != layers || config.numKVHeads != heads ||
        config.headDim != dim || count <= 0 || count > capacity - length)
    {
        throw invalid_argument("Incompatible or full KV cache");
    }
}

void KVCache::append(int layer, Tensor& k, Tensor& v)
{
    size_t start = offset(layer, length);
    size_t width = size_t(heads) * dim;
    if (k.getShape() != v.getShape() || k.getShape().size() != 2 ||
        k.getShape()[1] != width || k.getShape()[0] > capacity - length)
    {
        throw invalid_argument("Invalid cache append");
    }
    checkCache(cudaMemcpyAsync(keys->getData() + start, k.getData(), k.getNumBytes(),
        cudaMemcpyDeviceToDevice));
    checkCache(cudaMemcpyAsync(values->getData() + start, v.getData(), v.getNumBytes(),
        cudaMemcpyDeviceToDevice));
}

void KVCache::advance(int count)
{
    if (!keys || count <= 0 || count > capacity - length) throw out_of_range("Cache full");
    length += count;
}

void KVCache::reset() { length = 0; }
int KVCache::size() const { return length; }
int KVCache::limit() const { return capacity; }
size_t KVCache::memoryBytes() const { return bytes; }

void KVCache::clear()
{
    keys.reset();
    values.reset();
    length = capacity = 0;
    bytes = 0;
}
