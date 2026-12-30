#include "adaptivecuda/generation.h"
#include "adaptivecuda/model.h"
#include "adaptivecuda/sampling.h"
#include "adaptivecuda/token_loader.h"
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>

using namespace std;
using json = nlohmann::json;
using Clock = chrono::steady_clock;

static double elapsed(Clock::time_point start)
{
    return chrono::duration<double, milli>(Clock::now() - start).count();
}

static void checkGeneration(cudaError_t error)
{
    if (error != cudaSuccess) throw runtime_error(cudaGetErrorString(error));
}

// Reuse the integer result and timing events for the lifetime of the session.
struct Sampler
{
    int* selected = nullptr;
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;

    void initialize()
    {
        checkGeneration(cudaMalloc(&selected, sizeof(int)));
        checkGeneration(cudaEventCreate(&start));
        checkGeneration(cudaEventCreate(&stop));
    }

    ~Sampler()
    {
        if (selected) cudaFree(selected);
        if (start) cudaEventDestroy(start);
        if (stop) cudaEventDestroy(stop);
    }

    int select(Tensor& logits)
    {
        int id;
        int count = int(logits.getNumElements());
        launchArgmaxKernel(logits.getData(), count, selected);
        checkGeneration(cudaMemcpy(&id, selected, sizeof(int), cudaMemcpyDeviceToHost));
        if (id < 0 || id >= count) throw runtime_error("Invalid logits or prediction");
        return id;
    }
};

bool testArgmax()
{
    Sampler sampler;
    sampler.initialize();
    vector<float> odd(1031, -100);
    odd[257] = odd[1024] = -1;
    for (const auto& scores : vector<vector<float>>{{-5}, {-4, -1, -1}, odd, {2, 7, 3}})
    {
        Tensor logits({int(scores.size())});
        logits.copyFromHost(scores);
        if (cpuArgmax(scores) != sampler.select(logits)) return false;
    }
    return true;
}

static vector<int> stopTokens(const string& directory, int vocabSize)
{
    vector<int> ids;
    for (string name : {"config", "generation_config"})
    {
        ifstream file(directory + "/" + name + ".json");
        json config;
        file >> config;
        // The checkpoint may declare one EOS ID or an array.
        for (const auto& id : config.at("eos_token_id"))
        {
            if (!id.is_number_integer() || id < 0 || id >= vocabSize)
            {
                throw invalid_argument("Invalid EOS token");
            }
            int token = id.get<int>();
            if (find(ids.begin(), ids.end(), token) == ids.end())
            {
                ids.push_back(token);
            }
        }
    }
    return ids;
}

static void comparePrefix(Model& model, const vector<int>& ids, Tensor& cached, int step)
{
    Tensor reference({1, model.config.vocabSize});
    model.forward(ids, reference);
    auto a = reference.copyToHost();
    auto b = cached.copyToHost();
    double maximum = 0, total = 0;
    int mismatches = 0;
    for (size_t i = 0; i < a.size(); i++)
    {
        double error = abs(double(a[i]) - b[i]);
        if (!isfinite(error) || error > 0.0005 + 0.0005 * abs(a[i])) mismatches++;
        maximum = max(maximum, error);
        total += error;
    }
    int expected = cpuArgmax(a);
    int actual = cpuArgmax(b);
    cerr << "Prefix " << ids.size() << " step " << step << " max " << maximum
         << " mean " << total / a.size() << " mismatches " << mismatches << endl;
    if (mismatches || expected != actual)
    {
        cerr << "Top IDs " << expected << " vs " << actual << " reference logits "
             << a[expected] << "," << a[actual] << " cached " << b[expected]
             << "," << b[actual] << endl;
        throw runtime_error("Cached prefix mismatch");
    }
}

bool testCache()
{
    Model model;
    const auto& c = model.config;
    KVCache cache(c, 32);
    size_t width = size_t(c.numKVHeads) * c.headDim;
    if (cache.size() || cache.memoryBytes() != 2 * 32 * width * c.numLayers * sizeof(float)
        || cache.offset(1, 2) != 34 * width) return false;
    try { cache.offset(c.numLayers, 0); return false; }
    catch (const out_of_range&) {}
    try { cache.check(c, 33); return false; }
    catch (const invalid_argument&) {}

    Tensor logits({1, c.vocabSize});
    for (int length : {1, 4, 16, 4})
    {
        cache.reset();
        vector<int> ids(length);
        for (int i = 0; i < length; i++) ids[i] = 50 + i;
        model.forward(ids, logits, false, &cache);
        vector<float> before(width), after(width);
        checkGeneration(cudaMemcpy(before.data(), cache.key(1), width * sizeof(float),
            cudaMemcpyDeviceToHost));
        for (int step = 0; step < 4; step++)
        {
            if (cache.size() != int(ids.size())) return false;
            comparePrefix(model, ids, logits, step);
            ids.push_back(cpuArgmax(logits.copyToHost()));
            model.forward({ids.back()}, logits, false, &cache);
        }
        checkGeneration(cudaMemcpy(after.data(), cache.key(1), width * sizeof(float),
            cudaMemcpyDeviceToHost));
        if (before != after) return false;
    }
    cache.clear();
    return cache.size() == 0 && cache.memoryBytes() == 0;
}

static json generate(Model& model, Sampler& sampler, const vector<int>& prompt,
    int maxNewTokens, const vector<int>& eos, KVCache* cache, bool verify = false, bool fixed = false)
{
    int limit = min(2048, model.config.maxPositionEmbeddings);
    int vocab = model.config.vocabSize;
    if (cache)
    {
        cache->reset();
        limit = min(limit, cache->limit());
    }
    if (prompt.empty() || prompt.size() > size_t(limit) || maxNewTokens < 0)
    {
        throw invalid_argument("Empty prompt, invalid token budget or context too long");
    }
    for (int id : prompt)
    {
        if (id < 0 || id >= vocab) throw invalid_argument("Invalid prompt ID");
    }

    model.peakUsedMiB = 0;
    auto begin = Clock::now();
    auto previous = begin;
    vector<int> ids = prompt;
    Tensor logits({1, vocab});
    vector<double> latency;
    vector<float> gpu;
    string reason = "max_tokens";
    double prefill = 0;

    for (int step = 0; step < maxNewTokens; step++)
    {
        if (ids.size() >= size_t(limit))
        {
            reason = "context";
            break;
        }
        checkGeneration(cudaEventRecord(sampler.start));
        if (cache && step > 0)
        {
            model.forward({ids.back()}, logits, false, cache);
        }
        else
        {
            model.forward(ids, logits, false, cache);
        }
        if (verify && cache) comparePrefix(model, ids, logits, step);
        if (step == 0)
        {
            checkGeneration(cudaDeviceSynchronize());
            prefill = elapsed(begin);
        }
        int id = sampler.select(logits);
        checkGeneration(cudaEventRecord(sampler.stop));
        checkGeneration(cudaEventSynchronize(sampler.stop));
        float ms;
        checkGeneration(cudaEventElapsedTime(&ms, sampler.start, sampler.stop));
        gpu.push_back(ms);
        ids.push_back(id);
        auto now = Clock::now();
        latency.push_back(chrono::duration<double, milli>(now - previous).count());
        previous = now;
        if (verify && cpuArgmax(logits.copyToHost()) != id)
        {
            throw runtime_error("CPU/GPU argmax mismatch");
        }
        if (!fixed && find(eos.begin(), eos.end(), id) != eos.end())
        {
            reason = "eos";
            break;
        }
    }
    double total = elapsed(begin);
    vector<int> generated(ids.begin() + prompt.size(), ids.end());
    json report = {{"ids", generated}, {"reason", reason}, {"input", prompt.size()},
        {"generated", generated.size()}, {"total_ms", total}, {"prefill_ms", prefill},
        {"ttft_ms", latency.empty() ? 0 : latency.front()}, {"steps_ms", latency},
        {"gpu_ms", gpu}, {"tokens_s", generated.size() * 1000.0 / total},
        {"free_mib", freeMemoryMiB()}};
    if (latency.size() > 1)
    {
        latency.erase(latency.begin());
        sort(latency.begin(), latency.end());
        size_t n = latency.size();
        report["mean_ms"] = accumulate(latency.begin(), latency.end(), 0.0) / n;
        report["median_ms"] = (latency[(n - 1) / 2] + latency[n / 2]) / 2;
        report["p95_ms"] = latency[size_t(ceil(0.95 * n)) - 1];
    }
    report["peak_used_mib"] = model.peakUsedMiB;
    report["cache_length"] = cache ? cache->size() : 0;
    report["occupied_bytes"] = cache ? cache->memoryBytes() / cache->limit() * cache->size() : 0;
    return report;
}

int runGeneration(bool benchmark, int argc, char** argv)
{
    try
    {
        string selected = "smollm2";
        bool optimized = false;
        bool cached = false;
        int capacity = 256;
        for (int i = 2; i < argc; i += 2)
        {
            if (i + 1 == argc) throw invalid_argument("Missing option value");
            string option = argv[i], value = argv[i + 1];
            if (option == "--cache" && (value == "on" || value == "off")) cached = value == "on";
            else if (option == "--kernels" && (value == "baseline" || value == "optimized"))
            {
                optimized = value == "optimized";
            }
            else if (option == "--model") selected = value;
            else if (option == "--capacity") capacity = stoi(value);
            else throw invalid_argument("Invalid generation option: " + option);
        }
        auto begin = Clock::now();
        double before = freeMemoryMiB();
        Model model(selected);
        if (optimized) model.config.kernels = optimizedKernels();
        double load = elapsed(begin);
        auto allocation = Clock::now();
        unique_ptr<KVCache> cache;
        if (cached) cache = make_unique<KVCache>(model.config, capacity);
        double allocationMs = elapsed(allocation);
        Sampler sampler;
        sampler.initialize();
        auto eos = stopTokens(model.config.directory, model.config.vocabSize);
        int limit = min(2048, model.config.maxPositionEmbeddings);
        if (cache) limit = cache->limit();
        cout << json{{"model", selected}, {"layers", model.config.numLayers},
            {"kv_heads", model.config.numKVHeads}, {"head_dim", model.config.headDim},
            {"cache_bytes", cache ? cache->memoryBytes() : 0}, {"allocation_ms", allocationMs},
            {"load_ms", load}, {"limit", limit}, {"eos", eos},
            {"free_before_mib", before}, {"free_loaded_mib", freeMemoryMiB()},
            {"weights_mib", model.weights.getTotalBytes() / 1048576.0}} << endl;
        if (benchmark)
        {
            TokenLoader tokens("data/input_tokens.json", model.config.vocabSize);
            for (int trial = 0; trial < 4; trial++)
            {
                auto result = generate(model, sampler, tokens.getTokenIds(), 10, eos, cache.get());
                result["trial"] = trial;
                cout << result << endl;
            }
            return 0;
        }

        // One JSON request per line keeps the model alive across prompts.
        string line;
        while (getline(cin, line))
        {
            try
            {
                json request = json::parse(line);
                if (request.value("unload", false))
                {
                    checkGeneration(cudaDeviceSynchronize());
                    cache.reset();
                    model.decode.reset();
                    model.layers.clear();
                    model.weights.clear();
                    cout << json{{"free_unloaded_mib", freeMemoryMiB()}} << endl;
                    break;
                }
                vector<int> ids;
                if (!request.at("ids").is_array()) throw invalid_argument("Expected ID array");
                for (const auto& id : request.at("ids"))
                {
                    if (!id.is_number_integer() || id < 0 || id >= model.config.vocabSize)
                    {
                        throw invalid_argument("Invalid token ID");
                    }
                    ids.push_back(id.get<int>());
                }
                if (request.value("snapshot", false))
                {
                    Tensor logits({1, model.config.vocabSize});
                    model.forward(ids, logits, true);
                    cout << json{{"snapshot", true}} << endl;
                    continue;
                }
                const auto& budget = request.at("max_new_tokens");
                if (!budget.is_number_integer() || budget < 0 || budget > 2147483647)
                {
                    throw invalid_argument("Invalid token budget");
                }
                cout << generate(model, sampler, ids, budget.get<int>(), eos,
                    cache.get(), request.value("verify", false), request.value("fixed", false)) << endl;
            }
            catch (const exception& error)
            {
                cout << json{{"error", error.what()}} << endl;
            }
        }
        return 0;
    }
    catch (const exception& error)
    {
        cerr << error.what() << endl;
        return 1;
    }
}
