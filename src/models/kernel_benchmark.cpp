#include "adaptivecuda/model.h"
#include "adaptivecuda/activation.h"
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace std;

// Existing independent CPU references in main.cpp.
vector<float> cpuLinearProjection(const vector<float>&, const vector<float>&, int, int, int);
vector<float> cpuRMSNorm(const vector<float>&, const vector<float>&, int, int, float);
vector<float> cpuSoftmax(const vector<float>&, int, int);
bool validProbabilities(const vector<float>&, int, bool);

static void checkBlas(cublasStatus_t status)
{
    if (status != CUBLAS_STATUS_SUCCESS) throw runtime_error("cuBLAS failed");
}

static void checkEvent(cudaError_t status)
{
    if (status != cudaSuccess) throw runtime_error(cudaGetErrorString(status));
}

struct Measurements
{
    ofstream csv{"build/kernels.csv"};
    cublasHandle_t handle = nullptr;
    cudaEvent_t start = nullptr, stop = nullptr;
    bool passed = true;

    void initialize()
    {
        if (!csv) throw runtime_error("Cannot open kernel report");
        csv << "model_name,operation_name,kernel_name,num_tokens,input_dimension,"
            << "output_dimension,sequence_length,threads_per_block,tile_size,shared_memory_bytes,"
            << "median_latency_us,minimum_latency_us,maximum_latency_us,maximum_absolute_error,"
            << "correctness_status\n";
        checkBlas(cublasCreate(&handle));
        checkBlas(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH));
        checkEvent(cudaEventCreate(&start));
        checkEvent(cudaEventCreate(&stop));
    }

    ~Measurements()
    {
        if (handle) cublasDestroy(handle);
        if (start) cudaEventDestroy(start);
        if (stop) cudaEventDestroy(stop);
    }

    void measure(string operation, string name, int rows, int cols, int threads,
        int tile, int shared, Tensor& output, const vector<float>& expected,
        const function<void()>& launch)
    {
        for (int i = 0; i < 5; i++) launch();
        auto actual = output.copyToHost();
        bool valid = actual.size() == expected.size();
        float error = 0;
        for (size_t i = 0; valid && i < actual.size(); i++)
        {
            float difference = abs(actual[i] - expected[i]);
            error = max(error, difference);
            valid = isfinite(difference) && difference <= 1e-4f * (1 + abs(expected[i]));
        }
        if (operation == "softmax") valid &= validProbabilities(actual, cols, true);
        passed &= valid;
        vector<float> times;
        for (int trial = 0; trial < 5; trial++)
        {
            checkEvent(cudaEventRecord(start));
            for (int i = 0; i < 20; i++) launch();
            checkEvent(cudaEventRecord(stop));
            checkEvent(cudaEventSynchronize(stop));
            float ms;
            checkEvent(cudaEventElapsedTime(&ms, start, stop));
            times.push_back(ms * 1000 / 20);
        }
        sort(times.begin(), times.end());
        csv << "smollm2," << operation << "," << name << "," << rows << "," << cols
            << "," << actual.size() / rows << "," << (operation == "softmax" ? cols : rows)
            << "," << threads << "," << tile << "," << shared << "," << times[2]
            << "," << times.front() << "," << times.back() << "," << error
            << "," << (valid ? "PASS" : "FAIL") << endl;
        if (!valid) cerr << operation << " " << name << " error " << error << endl;
    }
};

static vector<float> samples(int count)
{
    vector<float> values(count);
    for (int i = 0; i < count; i++) values[i] = (i % 37 - 18) / 32.0f;
    return values;
}

static void projections(Measurements& m, string name, Tensor& weight, int rows)
{
    int cols = weight.getShape()[1];
    int outputs = weight.getShape()[0];
    Tensor x({rows, cols}), y({rows, outputs});
    auto input = samples(rows * cols);
    x.copyFromHost(input);
    auto expected = cpuLinearProjection(input, weight.copyToHost(), rows, cols, outputs);
    KernelConfig config;
    auto launch = [&]() {
        config.project(x.getData(), weight.getData(), y.getData(), rows, cols, outputs);
    };
    for (int tile : {0, 8, 16, 32})
    {
        Linear kind = Linear::Naive;
        if (tile == 8) kind = Linear::Tiled8;
        if (tile == 16) kind = Linear::Tiled16;
        if (tile == 32) kind = Linear::Tiled32;
        config.matrix = config.vectorKernel = kind;
        m.measure(name, tile ? "tiled" : "naive", rows, cols, tile ? tile * tile : 256,
            tile, 8 * tile * tile, y, expected, launch);
    }
    if (rows == 1)
    {
        for (int threads : {64, 128, 256, 512})
        {
            config.threads = threads;
            config.vectorKernel = Linear::SharedGEMV;
            m.measure(name, "shared", rows, cols, threads, 0, threads * 4, y, expected, launch);
            config.vectorKernel = Linear::WarpGEMV;
            m.measure(name, "warp", rows, cols, threads, 0, threads / 8, y, expected, launch);
        }
    }
    // Column-major cuBLAS sees row-major W as W^T. Compute Y^T = W X^T.
    m.measure(name, "cuBLAS", rows, cols, 0, 0, 0, y, expected, [&]() {
        float alpha = 1, beta = 0;
        checkBlas(cublasSgemm(m.handle, CUBLAS_OP_T, CUBLAS_OP_N, outputs, rows, cols,
            &alpha, weight.getData(), cols, x.getData(), cols, &beta, y.getData(), outputs));
    });
}

bool benchmarkKernels()
{
    Measurements m;
    m.initialize();
    Model model;
    auto& layer = model.layers[0];
    for (int rows : {1, 4})
    {
        projections(m, "query", layer.q, rows);
        projections(m, "key", layer.k, rows);
        projections(m, "value", layer.v, rows);
        projections(m, "output", layer.o, rows);
        projections(m, "gate", layer.gate, rows);
        projections(m, "up", layer.up, rows);
        projections(m, "down", layer.down, rows);
    }
    projections(m, "logits", model.weights.get("model.embed_tokens.weight"), 1);
    for (int cols : {4, 8, 16, 32, 64, 128, 256, 512, 1031})
    {
        Tensor x({cols, cols}), y({cols, cols});
        auto values = samples(cols * cols);
        for (int i = 0; i < cols * cols; i++)
        {
            if (i % cols > i / cols) values[i] = -numeric_limits<float>::infinity();
        }
        x.copyFromHost(values);
        auto expected = cpuSoftmax(values, cols, cols);
        for (int threads : {64, 128, 256, 512})
        {
            for (bool warp : {false, true})
            {
                KernelConfig config;
                config.threads = threads;
                config.warpSoftmax = warp;
                m.measure("softmax", warp ? "warp" : "shared", cols, cols, threads, 0,
                    warp ? threads / 8 : threads * 4, y, expected, [&]() {
                        config.softmax(x.getData(), y.getData(), cols, cols);
                    });
            }
        }
    }
    int hidden = model.config.hiddenDim;
    int count = model.config.intermediateDim;
    float epsilon = model.config.rmsNormEpsilon;
    Tensor x({hidden}), y({hidden}), gate({count}), up({count}), temp({count}), product({count});
    x.copyFromHost(samples(hidden));
    auto norm = cpuRMSNorm(samples(hidden), layer.inputNorm.copyToHost(), 1, hidden, epsilon);
    auto values = samples(count);
    gate.copyFromHost(values);
    reverse(values.begin(), values.end());
    up.copyFromHost(values);
    auto expected = cpuSiLU(samples(count));
    for (int i = 0; i < count; i++) expected[i] *= values[i];
    for (int threads : {64, 128, 256, 512})
    {
        for (bool warp : {false, true})
        {
            KernelConfig config;
            config.threads = threads;
            config.warpNorm = config.fused = warp;
            m.measure("rmsnorm", warp ? "warp" : "shared", 1, hidden, threads, 0,
                warp ? threads / 8 : threads * 4, y, norm, [&]() {
                    config.norm(x.getData(), layer.inputNorm.getData(), y.getData(), 1, hidden, epsilon);
                });
            m.measure("swiglu", warp ? "fused" : "separate", 1, count, threads, 0,
                0, product, expected, [&]() {
                    config.swiglu(gate.getData(), up.getData(), temp.getData(), product.getData(), count);
                });
        }
    }
    cout << "build/kernels.csv " << (m.passed ? "PASS" : "FAIL") << endl;
    return m.passed;
}
