#include "adaptivecuda/token_loader.h"

#include <fstream>
#include <stdexcept>
#include <nlohmann/json.hpp>

using namespace std;
using json = nlohmann::json;

TokenLoader::TokenLoader(const string& filePath,int vocabSize)
{
    ifstream file(filePath);

    if (!file.is_open())
    {
        throw runtime_error("Unable to open token file");
    }

    json data;

    file >> data;

    prompt = data.at("prompt").get<string>();

    const json& ids = data.at("token_ids");

    if (!ids.is_array() || ids.empty())
    {
        throw runtime_error("Invalid or empty token array");
    }

    const json& count = data.at("num_tokens");

    if (!count.is_number_integer() || count != ids.size())
    {
        throw runtime_error("Token count mismatch");
    }

    if (vocabSize <= 0)
    {
        throw invalid_argument("Invalid vocabulary size");
    }

    for (const auto& id : ids)
    {
        if (!id.is_number_integer())
        {
            throw runtime_error("Token ID must be an integer");
        }

        if (id < 0 || id >= vocabSize)
        {
            throw runtime_error("Token ID out of vocabulary range");
        }

        tokenIds.push_back(id.get<int>());
    }
}

const string& TokenLoader::getPrompt() const
{
    return prompt;
}

const vector<int>& TokenLoader::getTokenIds() const
{
    return tokenIds;
}

size_t TokenLoader::getTokenCount() const
{
    return tokenIds.size();
}