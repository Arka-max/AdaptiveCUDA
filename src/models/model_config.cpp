#include "adaptivecuda/model_config.h"
#include <nlohmann/json.hpp>
#include <fstream>
#include <filesystem>
#include <iostream>
#include "adaptivecuda/model_registry.h"
#include <cmath>
#include <stdexcept>

using namespace std;

static nlohmann::json registry()
{
    ifstream file("models/registry.json");
    nlohmann::json entries;
    file >> entries;
    return entries;
}

void listModels()
{
    auto entries = registry();
    for (auto it = entries.begin(); it != entries.end(); ++it)
    {
        string path = it.value().at("directory");
        bool present = true;
        for (string file : {"config.json", "generation_config.json", "model.safetensors",
            "tokenizer.json", "tokenizer_config.json"})
        {
            present &= filesystem::is_regular_file(path + "/" + file);
        }
        cout << it.key() << " " << it.value().at("repo") << " " << path
             << (present ? " files present" : " missing files") << endl;
    }
}

ModelConfig::ModelConfig(const string& selected) : name(selected)
{
    auto entry = registry().at(name);
    directory = entry.at("directory");
    if (filesystem::exists(directory + "/model.safetensors.index.json"))
    {
        throw invalid_argument("Sharded checkpoints are unsupported");
    }
    ifstream file(directory + "/config.json");
    if (!file) throw runtime_error("Missing configuration for " + name);
    nlohmann::json config;
    file >> config;
    modelType = config.at("model_type");
    string architecture = config.at("architectures").at(0);
    qkvBias = modelType == "qwen2";
    if (architecture != entry.at("architecture") ||
        !(qkvBias ? architecture == "Qwen2ForCausalLM" :
        modelType == "llama" && architecture == "LlamaForCausalLM"))
    {
        throw invalid_argument("Unsupported architecture: " + architecture);
    }
    dtype = config.value("dtype", config.value("torch_dtype", ""));
    if (dtype != "bfloat16" && dtype != "float32")
    {
        throw invalid_argument("Expected BF16 or FP32 checkpoint, got " + dtype);
    }
    hiddenDim = config.at("hidden_size");
    intermediateDim = config.at("intermediate_size");
    numLayers = config.at("num_hidden_layers");
    numHeads = config.at("num_attention_heads");
    numKVHeads = config.at("num_key_value_heads");
    vocabSize = config.at("vocab_size");
    maxPositionEmbeddings = config.at("max_position_embeddings");
    rmsNormEpsilon = config.at("rms_norm_eps");
    ropeTheta = config.at("rope_theta");
    tieWordEmbeddings = config.at("tie_word_embeddings");

    if (hiddenDim <= 0 || intermediateDim <= 0 || numLayers <= 0 ||
        numHeads <= 0 || numKVHeads <= 0 || hiddenDim % numHeads ||
        numHeads % numKVHeads || vocabSize <= 0 || maxPositionEmbeddings <= 0 ||
        !isfinite(rmsNormEpsilon) || rmsNormEpsilon <= 0 ||
        !isfinite(ropeTheta) || ropeTheta <= 0)
    {
        throw invalid_argument("Invalid model dimensions or constants");
    }
    // The existing projection kernels use signed 32-bit element indices.
    if (numHeads > 256 || hiddenDim > 32768 || intermediateDim > 65536 ||
        numLayers > 1024 || int64_t(hiddenDim) * vocabSize > INT32_MAX ||
        int64_t(hiddenDim) * intermediateDim > INT32_MAX)
    {
        throw invalid_argument("Dimensions exceed kernel indexing limits");
    }
    for (string field : {"bos_token_id", "eos_token_id"})
    {
        auto ids = config.at(field);
        if (ids.empty() || !(ids.is_array() || ids.is_number_integer()))
            throw invalid_argument("Invalid " + field);
        for (const auto& id : ids)
        {
            if (!id.is_number_integer() || id < 0 || id >= vocabSize)
                throw invalid_argument("Invalid " + field);
        }
    }
    if (!config["rope_scaling"].is_null() || config.value("use_sliding_window", false))
    {
        throw invalid_argument("Scaled RoPE (including Llama 3) and sliding windows unsupported");
    }
    headDim = hiddenDim / numHeads;
    if (headDim % 2 || config.value("head_dim", headDim) != headDim ||
        config.at("hidden_act") != "silu" || config.value("attention_bias", qkvBias) != qkvBias ||
        config.value("mlp_bias", false) || config.value("rope_interleaved", false))
    {
        throw invalid_argument("Unsupported head layout, activation, bias or RoPE convention");
    }
}

int ModelConfig::checkedLength(int numTokens) const
{
    // Materialized scores and probabilities each grow as heads * tokens squared.
    if (numTokens <= 0 || numTokens > maxPositionEmbeddings || numTokens > 2048)
    {
        throw invalid_argument("Invalid length (explicit attention limit 2048 tokens)");
    }
    return numTokens;
}
