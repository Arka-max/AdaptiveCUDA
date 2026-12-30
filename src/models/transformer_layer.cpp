#include "adaptivecuda/transformer_layer.h"
#include "adaptivecuda/tensor_ops.h"
#include "adaptivecuda/rmsnorm.h"
#include "adaptivecuda/linear.h"
#include "adaptivecuda/rope.h"
#include "adaptivecuda/attention.h"
#include "adaptivecuda/softmax.h"
#include "adaptivecuda/activation.h"
#include <iostream>
#include <stdexcept>

using namespace std;

LayerBuffers::LayerBuffers(const ModelConfig& config, int tokens, int past)
    : numTokens(config.checkedLength(tokens)),
      norm({numTokens, config.hiddenDim}),
      q({numTokens, config.hiddenDim}),
      k({numTokens, config.numKVHeads * config.headDim}),
      v({numTokens, config.numKVHeads * config.headDim}),
      scores({config.numHeads, numTokens, config.checkedLength(numTokens + past)}),
      probabilities({config.numHeads, numTokens, config.checkedLength(numTokens + past)}),
      context({numTokens, config.hiddenDim}),
      attention({numTokens, config.hiddenDim}),
      residual({numTokens, config.hiddenDim}),
      gate({numTokens, config.intermediateDim}),
      up({numTokens, config.intermediateDim}),
      activated({numTokens, config.intermediateDim}),
      product({numTokens, config.intermediateDim}),
      down({numTokens, config.hiddenDim})
{
}

Tensor& checkedWeight(ModelWeights& weights, const WeightLoader& loader,
    const string& name, const vector<int>& shape)
{
    if (loader.getTensorMetadata(name).shape != shape)
    {
        throw runtime_error("Unexpected shape: " + name);
    }
    weights.loadWeight(loader, name);
    return weights.get(name);
}

LayerWeights loadLayer(ModelWeights& weights, const WeightLoader& loader,
    const ModelConfig& config, int layerIndex, bool inspect)
{
    if (layerIndex < 0 || layerIndex >= config.numLayers)
    {
        throw invalid_argument("Invalid decoder layer index");
    }
    string prefix = "model.layers." + to_string(layerIndex) + ".";
    int hidden = config.hiddenDim;
    int kv = config.numKVHeads * config.headDim;
    int intermediate = config.intermediateDim;
    for (string name : {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
        "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"})
    {
        if (loader.hasTensor(prefix + name + ".bias"))
        {
            throw runtime_error("Unexpected projection bias: " + name);
        }
    }
    LayerWeights layer = {
        checkedWeight(weights, loader, prefix + "input_layernorm.weight", {hidden}),
        checkedWeight(weights, loader, prefix + "self_attn.q_proj.weight", {hidden, hidden}),
        checkedWeight(weights, loader, prefix + "self_attn.k_proj.weight", {kv, hidden}),
        checkedWeight(weights, loader, prefix + "self_attn.v_proj.weight", {kv, hidden}),
        checkedWeight(weights, loader, prefix + "self_attn.o_proj.weight", {hidden, hidden}),
        checkedWeight(weights, loader, prefix + "post_attention_layernorm.weight", {hidden}),
        checkedWeight(weights, loader, prefix + "mlp.gate_proj.weight", {intermediate, hidden}),
        checkedWeight(weights, loader, prefix + "mlp.up_proj.weight", {intermediate, hidden}),
        checkedWeight(weights, loader, prefix + "mlp.down_proj.weight", {hidden, intermediate})
    };
    if (inspect)
    {
        for (string name : {"post_attention_layernorm", "mlp.gate_proj",
            "mlp.up_proj", "mlp.down_proj"})
        {
            string key = prefix + name + ".weight";
            Tensor& tensor = weights.get(key);
            cout << key << " shape ";
            for (int dim : tensor.getShape())
            {
                cout << dim << " ";
            }
            cout << tensor.getNumElements() << " parameters, " << tensor.getNumBytes()
                 << " GPU bytes, sample ";
            vector<float> values = tensor.copyToHost();
            for (size_t i = 0; i < 5 && i < values.size(); i++)
            {
                cout << values[i] << " ";
            }
            cout << endl;
        }
    }
    return layer;
}

void decoderLayer(const ModelConfig& config, const LayerWeights& w,
    LayerBuffers& b, Tensor& input, Tensor& output, KVCache* cache, int layerIndex)
{
    int past = cache ? cache->size() : 0;
    int n = b.numTokens;
    int hidden = config.hiddenDim;
    int heads = config.numHeads;
    int kvHeads = config.numKVHeads;
    int dim = config.headDim;
    int intermediate = config.intermediateDim;
    if (input.getShape() != vector<int>{n, hidden} || output.getShape() != input.getShape())
    {
        throw invalid_argument("Invalid decoder input or output");
    }

    launchRMSNormKernel(input.getData(), w.inputNorm.getData(), b.norm.getData(),
        n, hidden, config.rmsNormEpsilon);
    launchTiledLinearKernel(b.norm.getData(), w.q.getData(), b.q.getData(),
        n, hidden, hidden, 8);
    launchTiledLinearKernel(b.norm.getData(), w.k.getData(), b.k.getData(),
        n, hidden, kvHeads * dim, 8);
    launchTiledLinearKernel(b.norm.getData(), w.v.getData(), b.v.getData(),
        n, hidden, kvHeads * dim, 8);

    // Each RoPE thread reads both members of its pair before writing either one.
    launchRoPEKernel(b.q.getData(), b.q.getData(), n, heads, dim, config.ropeTheta, past, 256);
    launchRoPEKernel(b.k.getData(), b.k.getData(), n, kvHeads, dim, config.ropeTheta, past, 256);
    // Cache rotated keys and unrotated values, never queries.
    if (cache) cache->append(layerIndex, b.k, b.v);
    float* keys = cache ? cache->key(layerIndex) : b.k.getData();
    float* values = cache ? cache->value(layerIndex) : b.v.getData();
    launchAttentionScoresKernel(b.q.getData(), keys, b.scores.getData(),
        n, heads, kvHeads, dim, 256, past);
    launchSoftmaxKernel(b.scores.getData(), b.probabilities.getData(), heads * n, past + n, 256);
    launchAttentionOutputKernel(b.probabilities.getData(), values, b.context.getData(),
        n, heads, kvHeads, dim, 256, past);
    launchTiledLinearKernel(b.context.getData(), w.o.getData(), b.attention.getData(),
        n, hidden, hidden, 8);
    tensorAdd(input, b.attention, b.residual);

    // The original normalized input is no longer needed. Preserve residual for the skip.
    launchRMSNormKernel(b.residual.getData(), w.postNorm.getData(), b.norm.getData(),
        n, hidden, config.rmsNormEpsilon);
    launchTiledLinearKernel(b.norm.getData(), w.gate.getData(), b.gate.getData(),
        n, hidden, intermediate, 8);
    launchTiledLinearKernel(b.norm.getData(), w.up.getData(), b.up.getData(),
        n, hidden, intermediate, 8);
    launchSiLUKernel(b.gate.getData(), b.activated.getData(), n * intermediate);
    launchMultiplyKernel(b.activated.getData(), b.up.getData(), b.product.getData(),
        n * intermediate);
    launchTiledLinearKernel(b.product.getData(), w.down.getData(), b.down.getData(),
        n, intermediate, hidden, 8);
    tensorAdd(b.residual, b.down, output);
}
