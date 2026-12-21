#pragma once

#include <string>
#include <vector>

class TokenLoader
{
private:
    std::string prompt;
    std::vector<int> tokenIds;

public:
    explicit TokenLoader(const std::string& filePath, int vocabSize);

    const std::string& getPrompt() const;

    const std::vector<int>& getTokenIds() const;

    size_t getTokenCount() const;
};