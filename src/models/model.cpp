#include "adaptivecuda/model.h"
#include "adaptivecuda/embedding.h"
#include "adaptivecuda/linear.h"
#include "adaptivecuda/rmsnorm.h"
#include "adaptivecuda/token_loader.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <stdexcept>

using namespace std;

static void checkModelCuda(cudaError_t status)
{
    if (status != cudaSuccess)
    {
        throw runtime_error(cudaGetErrorString(status));
    }
}

double freeMemoryMiB()
{
    size_t available, total;
    checkModelCuda(cudaMemGetInfo(&available, &total));
    return available / 1048576.0;
}

Model::Model()
{
    WeightLoader loader("models/smollm2-135m/model.safetensors");
    vector<int> shape = {config.vocabSize, config.hiddenDim};
    checkedWeight(weights, loader, "model.embed_tokens.weight", shape);
    for (int i = 0; i < config.numLayers; i++)
    {
        layers.push_back(loadLayer(weights, loader, config, i));
    }
    checkedWeight(weights, loader, "model.norm.weight", {config.hiddenDim});
    if (loader.hasTensor("lm_head.bias"))
    {
        throw runtime_error("Unsupported LM head bias");
    }
    if (!config.tieWordEmbeddings)
    {
        checkedWeight(weights, loader, "lm_head.weight", shape);
    }
}

// Only verification mode copies intermediate tensors to the host.
static void snapshot(const string& name, Tensor& tensor)
{
    auto values = tensor.copyToHost();
    for (float value : values)
    {
        if (!isfinite(value)) throw runtime_error("Nonfinite " + name);
    }
    ofstream file("build/" + name + ".bin", ios::binary);
    file.write(reinterpret_cast<const char*>(values.data()), tensor.getNumBytes());
    if (!file) throw runtime_error("Cannot write " + name);
}

void Model::forward(const vector<int>& ids, Tensor& logits, bool inspect, KVCache* cache)
{
    if (ids.size() > 2048 || logits.getShape() != vector<int>{1, config.vocabSize})
    {
        throw invalid_argument("Invalid context or logits shape");
    }
    int n = config.checkedLength(int(ids.size()));
    int hidden = config.hiddenDim;
    for (int id : ids)
    {
        if (id < 0 || id >= config.vocabSize) throw invalid_argument("Invalid input ID");
    }

    if (cache) cache->check(config, n);
    LayerBuffers buffers(config, n, cache ? cache->size() : 0);
    Tensor first({n, hidden}), second({n, hidden});
    Tensor* input = &first;
    Tensor* output = &second;
    int* raw = nullptr;
    checkModelCuda(cudaMalloc(&raw, n * sizeof(int)));
    unique_ptr<int, decltype(&cudaFree)> deviceIds(raw, cudaFree);
    checkModelCuda(cudaMemcpy(raw, ids.data(), n * sizeof(int), cudaMemcpyHostToDevice));
    Tensor& embedding = weights.get("model.embed_tokens.weight");
    launchEmbeddingKernel(raw, embedding.getData(), input->getData(), n, hidden);
    for (int i = 0; i < config.numLayers; i++)
    {
        decoderLayer(config, layers[i], buffers, *input, *output, cache, i);
        // Swap pointers, without copying any hidden states.
        swap(input, output);
        if (inspect && (i == 0 || i == config.numLayers / 2 || i == config.numLayers - 1))
        {
            snapshot("hidden" + to_string(i), *input);
        }
    }

    launchRMSNormKernel(input->getData(), weights.get("model.norm.weight").getData(),
        output->getData(), n, hidden, config.rmsNormEpsilon);
    if (inspect) snapshot("final_norm", *output);

    // Only the final position predicts the next token. Tied weights share storage.
    Tensor& head = config.tieWordEmbeddings ? embedding : weights.get("lm_head.weight");
    const float* last = output->getData() + (n - 1) * hidden;
    launchTiledLinearKernel(last, head.getData(), logits.getData(), 1, hidden,
        config.vocabSize, 8);
    if (inspect) snapshot("logits", logits);
    // Commit the new positions once, after all layers have written their rows.
    if (cache)
    {
        checkModelCuda(cudaDeviceSynchronize());
        cache->advance(n);
    }
}

bool testModel(bool inspect)
{
    try
    {
        cout << setprecision(8) << "Free MiB before " << freeMemoryMiB() << endl;
        {
            Model model;
            const auto& config = model.config;
            TokenLoader tokens("data/input_tokens.json", config.vocabSize);
            size_t bytes = model.weights.getTotalBytes();
            cout << "Loaded " << model.weights.getWeightCount() << " tensors, "
                 << bytes / sizeof(float) << " parameters, " << bytes / 1048576.0
                 << " MiB, free " << freeMemoryMiB() << " MiB" << endl;
            Tensor logits({1, config.vocabSize});
            model.forward(tokens.getTokenIds(), logits, inspect);
            auto scores = logits.copyToHost();
            for (float score : scores)
            {
                if (!isfinite(score)) throw runtime_error("Nonfinite logits");
            }
            cout << tokens.getPrompt() << " IDs ";
            for (int id : tokens.getTokenIds()) cout << id << " ";
            cout << "layers " << model.layers.size() << " hidden [" << tokens.getTokenCount()
                 << "," << config.hiddenDim << "] logits [1," << scores.size() << "]" << endl;
            vector<int> order(scores.size());
            iota(order.begin(), order.end(), 0);
            int count = min(5, config.vocabSize);
            partial_sort(order.begin(), order.begin() + count, order.end(),
                [&](int a, int b) { return scores[a] > scores[b]; });
            cout << "First logits ";
            for (int i = 0; i < count; i++) cout << scores[i] << " ";
            cout << endl << "Top IDs and raw logits ";
            for (int i = 0; i < count; i++) cout << order[i] << "=" << scores[order[i]] << " ";
            cout << endl;
        }
        cout << "Free MiB after cleanup " << freeMemoryMiB() << endl;
        return true;
    }
    catch (const exception& error)
    {
        cerr << error.what() << endl;
        return false;
    }
}
