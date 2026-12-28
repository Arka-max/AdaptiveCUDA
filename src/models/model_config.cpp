#include "adaptivecuda/model_config.h"
#include <nlohmann/json.hpp>
#include <fstream>
#include <cmath>
#include <stdexcept>

using namespace std;

ModelConfig::ModelConfig()
{
    ifstream file("models/smollm2-135m/config.json");
    nlohmann::json config;
    file >> config;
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
    headDim = hiddenDim / numHeads;
    if (headDim % 2 || config.value("head_dim", headDim) != headDim ||
        config.at("hidden_act") != "silu" || config.value("attention_bias", false) ||
        config.value("mlp_bias", false) || config.value("rope_interleaved", false) ||
        !config.at("rope_scaling").is_null())
    {
        throw invalid_argument("Expected bias-free SiLU and unscaled rotate-half RoPE");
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
