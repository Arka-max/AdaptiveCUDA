#include <iostream>
#include <vector>
#include <stdexcept>

#include "adaptivecuda/tensor.h"
#include "adaptivecuda/tensor_ops.h"
#include "adaptivecuda/weight_loader.h"
#include "adaptivecuda/model_weights.h"
#include <cuda_runtime.h>
#include <iomanip>
#include <cmath>
#include "adaptivecuda/token_loader.h"
#include "adaptivecuda/embedding.h"
#include <memory>
#include <limits>
#include <algorithm>
#include <fstream>
#include <nlohmann/json.hpp>
#include "adaptivecuda/rmsnorm.h"
#include "adaptivecuda/linear.h"
#include "adaptivecuda/rope.h"
#include "adaptivecuda/attention.h"
#include "adaptivecuda/softmax.h"
#include <functional>
#include "adaptivecuda/activation.h"
#include "adaptivecuda/transformer_layer.h"
#include "adaptivecuda/model.h"
#include "adaptivecuda/generation.h"
#include "adaptivecuda/model_registry.h"

using namespace std;

using json = nlohmann::json;

bool testBasicAddition()
{
    Tensor A({2, 3});
    Tensor B({2, 3});
    Tensor C({2, 3});

    A.copyFromHost({1, 2, 3, 4, 5, 6});
    B.copyFromHost({10, 20, 30, 40, 50, 60});

    tensorAdd(A, B, C);

    vector<float> expected = {11, 22, 33, 44, 55, 66};

    return C.copyToHost() == expected;
}

bool testLargeTensor()
{
    Tensor A({1024, 1024});
    Tensor B({1024, 1024});
    Tensor C({1024, 1024});

    size_t n = A.getNumElements();

    vector<float> valuesA(n, 2.0f);
    vector<float> valuesB(n, 3.0f);

    A.copyFromHost(valuesA);
    B.copyFromHost(valuesB);

    tensorAdd(A, B, C);

    vector<float> result = C.copyToHost();

    for (float value : result)
    {
        if (value != 5.0f)
        {
            return false;
        }
    }

    return true;
}

bool testShapeMismatch()
{
    Tensor A({2, 3});
    Tensor B({3, 2});
    Tensor C({2, 3});

    try
    {
        tensorAdd(A, B, C);
    }
    catch (const invalid_argument&)
    {
        return true;
    }

    return false;
}

bool testDataSizeMismatch()
{
    Tensor A({2, 3});

    try
    {
        A.copyFromHost({1, 2, 3});
    }
    catch (const invalid_argument&)
    {
        return true;
    }

    return false;
}

bool testWeightLoader()
{
    try
    {
        WeightLoader loader("models/test_weights.safetensors");

        cout << "\nWeightLoader Test" << endl;
        cout << "----------------------" << endl;

        cout << "File path: "
             << loader.getFilePath() << endl;

        cout << "Total tensors: "
             << loader.getTensorCount() << endl;

        cout << "Data start offset: "
             << loader.getDataStartOffset() << endl;

        if (loader.getTensorCount() != 3)
        {
            return false;
        }

        if (loader.getDataStartOffset() != 248)
        {
            return false;
        }

        vector<string> names = {
            "q_proj.weight",
            "k_proj.weight",
            "v_proj.weight"
        };

        for (const string& name : names)
        {
            if (!loader.hasTensor(name))
            {
                return false;
            }

            const TensorMetadata& metadata =
                loader.getTensorMetadata(name);

            cout << "\nTensor: " << metadata.name << endl;

            cout << "Data type: "
                 << metadata.dtype << endl;

            cout << "Shape: ";

            for (int dim : metadata.shape)
            {
                cout << dim << " ";
            }

            cout << endl;

            cout << "Start offset: "
                 << metadata.startOffset << endl;

            cout << "End offset: "
                 << metadata.endOffset << endl;

            cout << "Total elements: "
                 << metadata.getNumElements() << endl;

            cout << "Total bytes: "
                 << metadata.getNumBytes() << endl;
        }

        const TensorMetadata& q =
            loader.getTensorMetadata("q_proj.weight");

        const TensorMetadata& k =
            loader.getTensorMetadata("k_proj.weight");

        const TensorMetadata& v =
            loader.getTensorMetadata("v_proj.weight");

        return
            q.dtype == "F32" &&
            q.shape == vector<int>{2, 3} &&
            q.startOffset == 0 &&
            q.endOffset == 24 &&

            k.dtype == "F32" &&
            k.shape == vector<int>{2, 2} &&
            k.startOffset == 24 &&
            k.endOffset == 40 &&

            v.dtype == "F32" &&
            v.shape == vector<int>{3, 2} &&
            v.startOffset == 40 &&
            v.endOffset == 64;
    }
    catch (const exception& e)
    {
        cout << "Error: " << e.what() << endl;

        return false;
    }
}

bool testWeightExtraction()
{
    try
    {
        WeightLoader loader(
            "models/test_weights.safetensors"
        );

        vector<float> q =
            loader.loadTensor("q_proj.weight");

        vector<float> k =
            loader.loadTensor("k_proj.weight");

        vector<float> v =
            loader.loadTensor("v_proj.weight");

        cout << "\nExtracted Weights" << endl;
        cout << "----------------------" << endl;

        cout << "Query weights: ";

        for (float value : q)
        {
            cout << value << " ";
        }

        cout << endl;

        cout << "Key weights: ";

        for (float value : k)
        {
            cout << value << " ";
        }

        cout << endl;

        cout << "Value weights: ";

        for (float value : v)
        {
            cout << value << " ";
        }

        cout << endl;

        return
            q == vector<float>{1, 2, 3, 4, 5, 6} &&
            k == vector<float>{7, 8, 9, 10} &&
            v == vector<float>{11, 12, 13, 14, 15, 16};
    }
    catch (const exception& e)
    {
        cout << "Error: " << e.what() << endl;

        return false;
    }
}

bool testMissingFile()
{
    try
    {
        WeightLoader loader("models/missing_model.safetensors");

        return false;
    }
    catch (const runtime_error& e)
    {
        cout << "Expected error: " << e.what() << endl;

        return string(e.what()) == "Unable to open model file";
    }
}

bool testMissingTensor()
{
    try
    {
        WeightLoader loader("models/test_weights.safetensors");

        if (loader.hasTensor("o_proj.weight"))
        {
            return false;
        }

        loader.loadTensor("o_proj.weight");

        return false;
    }
    catch (const out_of_range& e)
    {
        cout << "Expected error: "<< e.what() << endl;

        return true;
    }
    catch (const exception& e)
    {
        cout << "Unexpected error: "<< e.what() << endl;

        return false;
    }
}

bool testInvalidWeights(
    const string& path,
    const string& expectedError
)
{
    try
    {
        WeightLoader loader(path);

        return false;
    }
    catch (const runtime_error& e)
    {
        cout << "Detected error: "
             << e.what() << endl;

        return string(e.what()) == expectedError;
    }
    catch (const exception& e)
    {
        cout << "Unexpected error: "
             << e.what() << endl;

        return false;
    }
}

bool testGPUWeightTransfer()
{
    try
    {
        WeightLoader loader("models/test_weights.safetensors" );

        vector<string> names = {"q_proj.weight","k_proj.weight","v_proj.weight"};

        cout << "\nGPU Weight Transfer Test" << endl;
        cout << "------------------------" << endl;

        for (const string& name : names)
        {
            const TensorMetadata& metadata = loader.getTensorMetadata(name);

            vector<float> cpuWeights = loader.loadTensor(name);

            Tensor gpuTensor(metadata.shape);

            gpuTensor.copyFromHost(cpuWeights);

            vector<float> result = gpuTensor.copyToHost();

            cout << "\nTensor: " << name << endl;

            cout << "Shape: ";

            for (int dim : gpuTensor.getShape())
            {
                cout << dim << " ";
            }

            cout << endl;

            cout << "GPU elements: "
                 << gpuTensor.getNumElements()
                 << endl;

            cout << "GPU memory: "
                 << gpuTensor.getNumBytes()
                 << " bytes" << endl;

            cout << "CPU weights: ";

            for (float value : cpuWeights)
            {
                cout << value << " ";
            }

            cout << endl;

            cout << "GPU readback: ";

            for (float value : result)
            {
                cout << value << " ";
            }

            cout << endl;

            if (cpuWeights != result)
            {
                return false;
            }

            cout << "Transfer successful!" << endl;
        }

        return true;
    }
    catch (const exception& e)
    {
        cout << "Error: " << e.what() << endl;

        return false;
    }
}

bool testPersistentGPUWeights()
{
    try
    {
        WeightLoader loader("models/test_weights.safetensors");

        ModelWeights modelWeights;

        cout << "\nPersistent GPU Weight Test" << endl;
        cout << "----------------------------" << endl;

        modelWeights.loadWeight(loader, "q_proj.weight");

        cout << "After loading Query: "
             << modelWeights.getTotalBytes()
             << " bytes" << endl;

        modelWeights.loadWeight(loader, "k_proj.weight");

        cout << "After loading Key: "
             << modelWeights.getTotalBytes()
             << " bytes" << endl;

        modelWeights.loadWeight(loader, "v_proj.weight");

        cout << "After loading Value: "
             << modelWeights.getTotalBytes()
             << " bytes" << endl;

        if (modelWeights.getWeightCount() != 3)
        {
            return false;
        }

        if (modelWeights.getTotalBytes() != 64)
        {
            return false;
        }

        Tensor& query =
            modelWeights.get("q_proj.weight");

        Tensor& key =
            modelWeights.get("k_proj.weight");

        Tensor& value =
            modelWeights.get("v_proj.weight");

        vector<float> q = query.copyToHost();
        vector<float> k = key.copyToHost();
        vector<float> v = value.copyToHost();

        if (q != vector<float>{1, 2, 3, 4, 5, 6})
        {
            return false;
        }

        if (k != vector<float>{7, 8, 9, 10})
        {
            return false;
        }

        if (v != vector<float>{11, 12, 13, 14, 15, 16})
        {
            return false;
        }

        cout << "All numerical weights verified." << endl;

        float* originalAddress = query.getData();

        modelWeights.loadWeight(loader, "q_proj.weight");

        if (modelWeights.getWeightCount() != 3 || modelWeights.getTotalBytes() != 64)
        {
            return false;
        }

        if (modelWeights.get("q_proj.weight").getData()!= originalAddress)
        {
            return false;
        }

        cout << "Duplicate loading test passed." << endl;

        modelWeights.clear();

        cout << "After clearing weights: "
             << modelWeights.getTotalBytes()
             << " bytes" << endl;

        return modelWeights.getWeightCount() == 0 &&
               modelWeights.getTotalBytes() == 0;
    }
    catch (const exception& e)
    {
        cout << "Error: " << e.what() << endl;

        return false;
    }
}

void printGPUMemory()
{
    size_t freeMemory = 0;
    size_t totalMemory = 0;

    cudaError_t status =
        cudaMemGetInfo(&freeMemory, &totalMemory);

    if (status != cudaSuccess)
    {
        throw runtime_error(
            cudaGetErrorString(status)
        );
    }

    size_t usedMemory = totalMemory - freeMemory;

    double totalMiB =
        totalMemory / (1024.0 * 1024.0);

    double freeMiB =
        freeMemory / (1024.0 * 1024.0);

    double usedMiB =
        usedMemory / (1024.0 * 1024.0);

    double usage =
        static_cast<double>(usedMemory)
        / totalMemory * 100.0;

    cout << fixed << setprecision(2);

    cout << "Total GPU memory: "
         << totalMiB << " MiB" << endl;

    cout << "Free GPU memory: "
         << freeMiB << " MiB" << endl;

    cout << "Used GPU memory: "
         << usedMiB << " MiB" << endl;

    cout << "Memory usage: "
         << usage << "%" << endl;
}

bool testGPUMemoryUsage()
{
    try
    {
        WeightLoader loader(
            "models/test_weights.safetensors"
        );

        ModelWeights modelWeights;

        cout << "\nGPU Memory Monitoring" << endl;
        cout << "------------------------" << endl;

        cout << "\nBefore loading weights:" << endl;

        printGPUMemory();

        modelWeights.loadWeight(loader, "q_proj.weight");
        modelWeights.loadWeight(loader, "k_proj.weight");
        modelWeights.loadWeight(loader, "v_proj.weight");

        cout << "\nAfter loading weights:" << endl;

        printGPUMemory();

        cout << "Model weight storage: "
             << modelWeights.getTotalBytes()
             << " bytes" << endl;

        if (modelWeights.getTotalBytes() != 64)
        {
            return false;
        }

        modelWeights.clear();

        cout << "\nAfter clearing weights:" << endl;

        printGPUMemory();

        cout << "Model weight storage: "
             << modelWeights.getTotalBytes()
             << " bytes" << endl;

        return modelWeights.getTotalBytes() == 0;
    }
    catch (const exception& e)
    {
        cout << "Error: " << e.what() << endl;

        return false;
    }
}

bool testPretrainedWeights()
{
    try
    {
        WeightLoader loader(
            "models/smollm2-135m/model.safetensors"
        );

        cout << "\nPretrained Model Weight Test" << endl;
        cout << "----------------------------" << endl;

        cout << "Total tensors: "
             << loader.getTensorCount() << endl;

        cout << "Data start offset: "
             << loader.getDataStartOffset() << endl;

        vector<string> names = {
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.v_proj.weight"
        };

        vector<vector<int>> expectedShapes = {
            {576, 576},
            {192, 576},
            {192, 576}
        };

        for (size_t i = 0; i < names.size(); i++)
        {
            const string& name = names[i];

            if (!loader.hasTensor(name))
            {
                cout << "Missing tensor: "
                     << name << endl;

                return false;
            }

            const TensorMetadata& metadata =
                loader.getTensorMetadata(name);

            if (metadata.shape != expectedShapes[i])
            {
                cout << "Unexpected shape: "
                     << name << endl;

                return false;
            }

            if (metadata.dtype != "BF16")
            {
                cout << "Unexpected data type: "
                     << metadata.dtype << endl;

                return false;
            }

            vector<float> weights =
                loader.loadTensor(name);

            cout << "\nTensor: " << name << endl;

            cout << "Original dtype: "
                 << metadata.dtype << endl;

            cout << "Shape: ";

            for (int dim : metadata.shape)
            {
                cout << dim << " ";
            }

            cout << endl;

            cout << "Total parameters: "
                 << weights.size() << endl;

            cout << "Original storage: "
                 << metadata.getNumBytes()
                 << " bytes" << endl;

            cout << "Converted storage: "
                 << weights.size() * sizeof(float)
                 << " bytes" << endl;

            if (weights.size() != metadata.getNumElements())
            {
                return false;
            }

            cout << "First 10 weights: " << endl;

            cout << fixed << setprecision(8);

            for (size_t j = 0;
                 j < 10 && j < weights.size();
                 j++)
            {
                cout << weights[j] << " ";
            }

            cout << endl;

            for (float value : weights)
            {
                if (!isfinite(value))
                {
                    cout << "Invalid numerical value detected!"
                         << endl;

                    return false;
                }
            }
        }

        return true;
    }
    catch (const exception& e)
    {
        cout << "Error: " << e.what() << endl;

        return false;
    }
}

bool testPretrainedGPUWeights()
{
    try
    {
        WeightLoader loader(
            "models/smollm2-135m/model.safetensors"
        );

        ModelWeights modelWeights;

        vector<string> names = {
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.v_proj.weight"
        };

        cout << "\nPretrained GPU Weight Test" << endl;
        cout << "----------------------------" << endl;

        cout << "\nBefore loading weights:" << endl;

        printGPUMemory();

        for (const string& name : names)
        {
            modelWeights.loadWeight(loader, name);

            cout << "\nLoaded: " << name << endl;

            cout << "Current weight count: "
                 << modelWeights.getWeightCount()
                 << endl;

            cout << "Current GPU tensor storage: "
                 << modelWeights.getTotalBytes()
                 << " bytes" << endl;
        }

        cout << "\nAfter loading weights:" << endl;

        printGPUMemory();

        if (modelWeights.getWeightCount() != 3)
        {
            return false;
        }

        if (modelWeights.getTotalBytes() != 2211840)
        {
            return false;
        }

        size_t totalParameters = 0;

        for (const string& name : names)
        {
            Tensor& gpuTensor = modelWeights.get(name);

            vector<float> cpuWeights =
                loader.loadTensor(name);

            vector<float> gpuWeights =
                gpuTensor.copyToHost();

            if (cpuWeights != gpuWeights)
            {
                cout << "Weight mismatch: "
                     << name << endl;

                return false;
            }

            totalParameters += gpuTensor.getNumElements();

            cout << "\nVerified: " << name << endl;

            cout << "Parameters: "
                 << gpuTensor.getNumElements()
                 << endl;

            cout << "GPU storage: "
                 << gpuTensor.getNumBytes()
                 << " bytes" << endl;

            cout << "GPU address: "
                 << gpuTensor.getData()
                 << endl;
        }

        cout << "\nTotal parameters verified: "
             << totalParameters << endl;

        cout << "Total GPU tensor storage: "
             << modelWeights.getTotalBytes()
             << " bytes" << endl;

        if (totalParameters != 552960)
        {
            return false;
        }

        modelWeights.clear();

        cout << "\nAfter clearing weights:" << endl;

        printGPUMemory();

        return modelWeights.getWeightCount() == 0 &&
               modelWeights.getTotalBytes() == 0;
    }
    catch (const exception& e)
    {
        cout << "Error: " << e.what() << endl;

        return false;
    }
}

bool testTokenLoader()
{
    try
    {
        int vocabSize = 49152;

        TokenLoader loader(
            "data/input_tokens.json",
            vocabSize
        );

        cout << "\nTokenLoader Test" << endl;
        cout << "----------------------------" << endl;

        cout << "Original prompt: "<< loader.getPrompt() << endl;

        cout << "Token count: "<< loader.getTokenCount() << endl;

        const vector<int>& tokenIds =loader.getTokenIds();

        cout << "Token IDs: ";

        for (int id : tokenIds)
        {
            cout << id << " ";
        }

        cout << endl;

        cout << "Vocabulary size: " << vocabSize << endl;

        cout << "Token storage: " << tokenIds.size() * sizeof(int)<< " bytes" << endl;

        vector<int> expected = {57, 2606, 39971, 4895};

        return
            loader.getPrompt() == "I love CUDA" &&
            loader.getTokenCount() == 4 &&
            tokenIds == expected;
    }
    catch (const exception& e)
    {
        cout << "Error: " << e.what() << endl;

        return false;
    }
}

bool testInvalidTokens(
    const string& filePath,
    const string& expectedError
)
{
    try
    {
        TokenLoader loader(filePath, 49152);

        return false;
    }
    catch (const runtime_error& e)
    {
        cout << "Detected error: "
             << e.what() << endl;

        return string(e.what()) == expectedError;
    }
    catch (const exception& e)
    {
        cout << "Unexpected error: "
             << e.what() << endl;

        return false;
    }
}

bool testEmbeddingMatrix()
{
    try
    {
        WeightLoader loader("models/smollm2-135m/model.safetensors");

        string name = "model.embed_tokens.weight";

        cout << "\nEmbedding Matrix Test" << endl;
        cout << "----------------------------" << endl;

        if (!loader.hasTensor(name))
        {
            cout << "Embedding matrix not found" << endl;
            return false;
        }

        const TensorMetadata& metadata = loader.getTensorMetadata(name);

        cout << "Tensor name: " << metadata.name << endl;

        cout << "Data type: "  << metadata.dtype << endl;

        cout << "Shape: ";

        for (int dim : metadata.shape)
        {
            cout << dim << " ";
        }

        cout << endl;

        cout << "Total parameters: " << metadata.getNumElements() << endl;

        cout << "Original storage: " << metadata.getNumBytes()  << " bytes" << endl;

        cout << "Original storage: " << metadata.getNumBytes() / (1024.0 * 1024.0)
             << " MiB" << endl;

        if (metadata.shape != vector<int>{49152, 576} || metadata.dtype != "BF16")
        {
            return false;
        }

        vector<float> embeddings =  loader.loadTensor(name);

        cout << "Converted elements: " << embeddings.size() << endl;

        cout << "Converted storage: " << embeddings.size() * sizeof(float)
             << " bytes" << endl;

        cout << "Converted storage: " << embeddings.size() * sizeof(float) / (1024.0 * 1024.0)
             << " MiB" << endl;

        cout << "\nFirst 10 embedding values:" << endl;

        for (int i = 0; i < 10; i++)
        {
            cout << embeddings.at(i) << " ";
        }

        cout << endl;

        return
            metadata.getNumElements() == 28311552 &&
            metadata.getNumBytes() == 56623104 &&
            embeddings.size() == 28311552;
    }
    catch (const exception& e)
    {
        cout << "Error: " << e.what() << endl;

        return false;
    }
}

bool testGPUEmbeddingMatrix()
{
    try
    {
        WeightLoader loader("models/smollm2-135m/model.safetensors");

        ModelWeights weights;

        string name = "model.embed_tokens.weight";

        cout << "\nGPU Embedding Matrix Test" << endl;
        cout << "----------------------------" << endl;

        weights.loadWeight(loader, name);

        if (!weights.hasWeight(name))
        {
            return false;
        }

        Tensor& embeddingMatrix = weights.get(name);

        cout << "Loaded tensor: " << name << endl;

        cout << "Shape: ";

        for (int dim : embeddingMatrix.getShape())
        {
            cout << dim << " ";
        }

        cout << endl;

        cout << "Total parameters: "
             << embeddingMatrix.getNumElements()
             << endl;

        cout << "GPU storage: "
             << embeddingMatrix.getNumBytes()
             << " bytes" << endl;

        cout << "GPU storage: "
             << embeddingMatrix.getNumBytes()
                / (1024.0 * 1024.0)
             << " MiB" << endl;

        cout << "GPU address: "
             << embeddingMatrix.getData()
             << endl;

        cout << "Total loaded weights: "
             << weights.getWeightCount()
             << endl;

        return
            embeddingMatrix.getShape()
                == vector<int>{49152, 576} &&
            embeddingMatrix.getNumElements()
                == 28311552 &&
            embeddingMatrix.getNumBytes()
                == 113246208 &&
            embeddingMatrix.getData() != nullptr &&
            weights.getWeightCount() == 1;
    }
    catch (const exception& e)
    {
        cout << "Error: " << e.what() << endl;

        return false;
    }
}

bool testEmbeddingVerification()
{
    try
    {
        WeightLoader loader(
            "models/smollm2-135m/model.safetensors"
        );

        ModelWeights weights;

        string name = "model.embed_tokens.weight";

        cout << "\nEmbedding Verification Test" << endl;
        cout << "----------------------------" << endl;

        vector<float> cpuEmbeddings =
            loader.loadTensor(name);

        weights.loadWeight(loader, name);

        Tensor& gpuTensor = weights.get(name);

        vector<float> gpuEmbeddings =
            gpuTensor.copyToHost();

        cout << "CPU elements: "
             << cpuEmbeddings.size() << endl;

        cout << "GPU elements: "
             << gpuEmbeddings.size() << endl;

        if (cpuEmbeddings.size() != gpuEmbeddings.size() ||
            cpuEmbeddings.size() != 28311552)
        {
            return false;
        }

        size_t mismatches = 0;

        for (size_t i = 0; i < cpuEmbeddings.size(); i++)
        {
            if (cpuEmbeddings[i] != gpuEmbeddings[i])
            {
                mismatches++;
            }
        }

        cout << "Total mismatches: "
             << mismatches << endl;

        int tokenId = 57;
        int hiddenDim = 576;

        int offset = tokenId * hiddenDim;

        cout << "\nToken ID: " << tokenId << endl;
        cout << "Starting offset: " << offset << endl;

        cout << "\nFirst 10 CPU embedding values:" << endl;

        for (int i = 0; i < 10; i++)
        {
            cout << cpuEmbeddings[offset + i] << " ";
        }

        cout << endl;

        cout << "\nFirst 10 GPU embedding values:" << endl;

        for (int i = 0; i < 10; i++)
        {
            cout << gpuEmbeddings[offset + i] << " ";
        }

        cout << endl;

        size_t storage = weights.getTotalBytes();

        cout << "\nGPU weight storage: "
             << storage / (1024.0 * 1024.0)
             << " MiB" << endl;

        weights.clear();

        cout << "After clearing weights: "
             << weights.getTotalBytes()
             << " bytes" << endl;

        return
            mismatches == 0 &&
            storage == 113246208 &&
            weights.getTotalBytes() == 0;
    }
    catch (const exception& e)
    {
        cout << "Error: " << e.what() << endl;

        return false;
    }
}

bool testGPUTokenTransfer()
{
    int* d_tokenIds = nullptr;

    try
    {
        TokenLoader loader("data/input_tokens.json",49152);

        const vector<int>& h_tokenIds =loader.getTokenIds();

        size_t tokenCount = h_tokenIds.size();

        size_t bytes = tokenCount * sizeof(int);

        cout << "\nGPU Token Transfer Test" << endl;
        cout << "----------------------------" << endl;

        cout << "Token count: "<< tokenCount << endl;

        cout << "Memory required: " << bytes << " bytes" << endl;

        vector<int> readback(tokenCount);

        if (cudaMalloc(&d_tokenIds, bytes)!= cudaSuccess)
        {
            throw runtime_error( "GPU token allocation failed");
        }

        if (cudaMemcpy(d_tokenIds,h_tokenIds.data(), bytes, cudaMemcpyHostToDevice
            ) != cudaSuccess)
        {
            throw runtime_error("Token transfer to GPU failed");
        }

        cout << "GPU address: "<< d_tokenIds << endl;

        if (cudaMemcpy(readback.data(),d_tokenIds,bytes,cudaMemcpyDeviceToHost
            ) != cudaSuccess)
        {
            throw runtime_error("Token readback failed");
        }

        cout << "CPU token IDs: ";

        for (int id : h_tokenIds)
        {
            cout << id << " ";
        }

        cout << endl;

        cout << "GPU token IDs: ";

        for (int id : readback)
        {
            cout << id << " ";
        }

        cout << endl;

        cudaFree(d_tokenIds);

        return h_tokenIds == readback;
    }
    catch (const exception& e)
    {
        if (d_tokenIds != nullptr)
        {
            cudaFree(d_tokenIds);
        }

        cout << "Error: " << e.what() << endl;

        return false;
    }
}

vector<float> cpuEmbeddingLookup(const vector<int>& tokenIds,const vector<float>& embeddingMatrix,
    int hiddenDim)
{
    size_t numTokens = tokenIds.size();

    vector<float> output(numTokens * hiddenDim);

    for (size_t i = 0; i < numTokens; i++)
    {
        int tokenId = tokenIds[i];

        for (int j = 0; j < hiddenDim; j++)
        {
            size_t inputIndex =static_cast<size_t>(tokenId)* hiddenDim + j;

            size_t outputIndex =i * hiddenDim + j;

            output[outputIndex] =embeddingMatrix.at(inputIndex);
        }
    }

    return output;
}

double benchmarkEmbeddingKernel(const int* d_tokenIds,const float* d_embeddingMatrix,
    float* d_output,int numTokens,int hiddenDim,int threadsPerBlock)
{
    const int warmupRuns = 20;
    const int benchmarkRuns = 1000;

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;

    auto check = [](cudaError_t error)
    {
        if (error != cudaSuccess)
        {
            throw runtime_error(cudaGetErrorString(error));
        }
    };

    try
    {
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&stop));

        // Warm-up runs

        for (int i = 0; i < warmupRuns; i++)
        {
            launchEmbeddingKernel(d_tokenIds, d_embeddingMatrix, d_output,numTokens,
                hiddenDim,threadsPerBlock);
        }

        check(cudaDeviceSynchronize());

        // Start timing

        check(cudaEventRecord(start));

        for (int i = 0; i < benchmarkRuns; i++)
        {
            launchEmbeddingKernel(d_tokenIds, d_embeddingMatrix, d_output,numTokens,
                hiddenDim,threadsPerBlock);
        }

        // Stop timing

        check(cudaEventRecord(stop));

        check(cudaEventSynchronize(stop));

        float totalTimeMs = 0.0f;

        check(cudaEventElapsedTime(&totalTimeMs, start,stop));

        double averageTimeUs = (totalTimeMs * 1000.0) / benchmarkRuns;

        cudaEventDestroy(start);
        cudaEventDestroy(stop);

        return averageTimeUs;
    }
    catch (...)
    {
        if (start != nullptr)
        {
            cudaEventDestroy(start);
        }

        if (stop != nullptr)
        {
            cudaEventDestroy(stop);
        }

        throw;
    }
}

bool testEmbeddingLookup()
{
    try
    {
        cout << "\nCUDA Embedding Lookup Test" << endl;
        cout << "----------------------------" << endl;

        // Step 1: Load input tokens

        TokenLoader tokenLoader("data/input_tokens.json",49152);

        const vector<int>& tokenIds =  tokenLoader.getTokenIds();

        if (tokenIds.size() > numeric_limits<int>::max())
        {
            throw runtime_error("Too many tokens");
        }

        int numTokens = static_cast<int>(tokenIds.size());

        // Step 2: Load pretrained weights

        WeightLoader weightLoader("models/smollm2-135m/model.safetensors");

        ModelWeights weights;

        string name = "model.embed_tokens.weight";

        weights.loadWeight(weightLoader, name);

        Tensor& embeddingMatrix = weights.get(name);

        if (embeddingMatrix.getShape() != vector<int>{49152, 576})
        {
            throw runtime_error("Unexpected embedding matrix shape");
        }

        int hiddenDim = embeddingMatrix.getShape()[1];

        // Step 3: Create output tensor

        Tensor output({numTokens, hiddenDim});

        // Step 4: Allocate GPU memory for token IDs

        int* rawTokenIds = nullptr;

        size_t bytes =tokenIds.size() * sizeof(int);

        if (cudaMalloc(&rawTokenIds, bytes)
            != cudaSuccess)
        {
            throw runtime_error("Token allocation failed");
        }

        unique_ptr<int, decltype(&cudaFree)> d_tokenIds(rawTokenIds, cudaFree);

        // Step 5: Transfer token IDs to GPU

        if (cudaMemcpy(d_tokenIds.get(),tokenIds.data(), bytes,cudaMemcpyHostToDevice
            ) != cudaSuccess)
        {
            throw runtime_error("Token transfer failed");
        }

        // Step 6: Launch our custom CUDA kernel

        launchEmbeddingKernel(d_tokenIds.get(),embeddingMatrix.getData(),output.getData(),
            numTokens,hiddenDim );

        cudaError_t error = cudaDeviceSynchronize();

        if (error != cudaSuccess)
        {
            throw runtime_error(cudaGetErrorString(error));
        }

        // Step 7: Retrieve output for inspection

        vector<float> result = output.copyToHost();

        

        vector<float> cpuWeights =  weightLoader.loadTensor(name);

        vector<float> cpuResult =
            cpuEmbeddingLookup(
                tokenIds,
                cpuWeights,
                hiddenDim
            );

        vector<int> configurations = {64, 128, 256, 512, 576};

        double bestTime = numeric_limits<double>::max();

        int bestThreads = 0;

        bool allConfigurationsPassed = true;

        int trials = 5;

        cout << "\nEmbedding Kernel Configuration Benchmark"
            << endl;

        cout << "------------------------------------------"
            << endl;

        for (int threads : configurations)
        {
            vector<double> timings;

            // Clear previous output to detect missing writes

            cudaError_t resetError = cudaMemset(
                output.getData(),
                0xFF,
                output.getNumBytes()
            );

            if (resetError != cudaSuccess)
            {
                throw runtime_error(
                    cudaGetErrorString(resetError)
                );
            }

            for (int trial = 0; trial < trials; trial++)
            {
                double time = benchmarkEmbeddingKernel(
                    d_tokenIds.get(),
                    embeddingMatrix.getData(),
                    output.getData(),
                    numTokens,
                    hiddenDim,
                    threads
                );

                timings.push_back(time);
            }

            vector<float> gpuResult =
                output.copyToHost();

            bool correct = (gpuResult == cpuResult);

            if (!correct)
            {
                allConfigurationsPassed = false;
            }

            sort(timings.begin(), timings.end());

            double medianTime =
                timings[timings.size() / 2];

            double minTime = timings.front();

            double maxTime = timings.back();

            cout << fixed << setprecision(4);

            cout << "Threads: " << threads
                << " | Median: " << medianTime << " us"
                << " | Min: " << minTime << " us"
                << " | Max: " << maxTime << " us"
                << " | " << (correct ? "PASS" : "FAIL")
                << endl;

            if (correct && medianTime < bestTime)
            {
                bestTime = medianTime;

                bestThreads = threads;
            }
        }

        if (bestThreads == 0)
        {
            throw runtime_error(
                "No valid embedding configuration"
            );
        }

        cout << "\nBest configuration: "
            << bestThreads
            << " threads per block" << endl;

        cout << "Best median execution time: "
            << bestTime
            << " us" << endl;

        if (cpuResult.size() != result.size())
        {
            cout << "Output size mismatch!" << endl;

            return false;
        }

        size_t mismatches = 0;

        for (size_t i = 0; i < cpuResult.size(); i++)
        {
            if (cpuResult[i] != result[i])
            {
                if (mismatches < 5)
                {
                    cout << "Mismatch at index: "
                        << i << endl;

                    cout << "CPU value: "
                        << cpuResult[i] << endl;

                    cout << "GPU value: "
                        << result[i] << endl;
                }

                mismatches++;
            }
        }

        cout << "\nEmbedding Correctness Verification"
            << endl;

        cout << "----------------------------" << endl;

        cout << "CPU elements: "
            << cpuResult.size() << endl;

        cout << "GPU elements: "
            << result.size() << endl;

        cout << "Total comparisons: "
            << cpuResult.size() << endl;

        cout << "Total mismatches: "
            << mismatches << endl;

        cout << "Prompt: "
             << tokenLoader.getPrompt() << endl;

        cout << "Number of tokens: "
             << numTokens << endl;

        cout << "Hidden dimension: "
             << hiddenDim << endl;

        cout << "Output shape: "
             << numTokens << " x "
             << hiddenDim << endl;

        cout << "Output elements: "
             << output.getNumElements() << endl;

        cout << "Output memory: "
             << output.getNumBytes()
             << " bytes" << endl;

        cout << fixed << setprecision(8);

        for (int i = 0; i < numTokens; i++)
        {
            cout << "\nToken position: "<< i << endl;

            cout << "Token ID: " << tokenIds[i] << endl;

            cout << "First 10 embedding values:" << endl;

            for (int j = 0; j < 10; j++)
            {
                size_t index =static_cast<size_t>(i)* hiddenDim + j;

                cout << result.at(index) << " ";
            }

            cout << endl;
        }

            return  output.getShape() == vector<int>{numTokens, hiddenDim} &&
                    result.size() == static_cast<size_t>(numTokens) * hiddenDim &&
                    mismatches == 0 && allConfigurationsPassed;
    }
    catch (const exception& e)
    {
        cout << "Error: " << e.what() << endl;

        return false;
    }
}

vector<float> cpuRMSNorm(const vector<float>& input,const vector<float>& gamma,
    int numTokens, int hiddenDim,  float epsilon)
{
    if (numTokens <= 0 || hiddenDim <= 0)
    {
        throw invalid_argument("Invalid RMSNorm dimensions");
    }

    if (input.size() != static_cast<size_t>(numTokens) * hiddenDim)
    {
        throw invalid_argument( "Invalid input size");
    }

    if (gamma.size() != static_cast<size_t>(hiddenDim))
    {
        throw invalid_argument( "Invalid gamma size");
    }

    if (!isfinite(epsilon) || epsilon <= 0.0f)
    {
        throw invalid_argument("Invalid epsilon");
    }

    vector<float> output(input.size());

    for (int token = 0; token < numTokens; token++)
    {
        size_t offset =static_cast<size_t>(token) * hiddenDim;

        double sum = 0.0;

        // Step 1: Sum of squares

        for (int col = 0; col < hiddenDim; col++)
        {
            double value = input[offset + col];

            sum += value * value;
        }

        // Step 2: Calculate mean

        double mean = sum / hiddenDim;

        // Step 3: Calculate RMS

        double rms = sqrt(mean + epsilon);

        // Step 4: Normalize and apply gamma

        for (int col = 0; col < hiddenDim; col++)
        {
            output[offset + col] = static_cast<float>( (input[offset + col] / rms)
                    * gamma[col]);
        }
    }

    return output;
}

bool testRMSNormWeights()
{
    try
    {
        cout << "\nRMSNorm Weight Test" << endl;
        cout << "----------------------------" << endl;

        // Step 1: Read model configuration

        ifstream configFile("models/smollm2-135m/config.json" );

        if (!configFile.is_open())
        {
            throw runtime_error("Unable to open model configuration");
        }

        json config;

        configFile >> config;

        int hiddenDim = config.at("hidden_size").get<int>();

        float epsilon = config.at("rms_norm_eps").get<float>();

        cout << "Hidden dimension: " << hiddenDim << endl;

        cout << "Epsilon: " << scientific << epsilon << defaultfloat << endl;

        // Step 2: Load pretrained RMSNorm weights

        WeightLoader loader("models/smollm2-135m/model.safetensors" );

        string name = "model.layers.0.input_layernorm.weight";

        if (!loader.hasTensor(name))
        {
            throw runtime_error( "RMSNorm weights not found" );
        }

        // Step 3: Retrieve metadata

        const TensorMetadata& metadata = loader.getTensorMetadata(name);

        cout << "\nTensor name: "<< metadata.name << endl;

        cout << "Original dtype: "<< metadata.dtype << endl;

        cout << "Shape: ";

        for (int dim : metadata.shape)
        {
            cout << dim << " ";
        }

        cout << endl;

        cout << "Total parameters: "<< metadata.getNumElements()<< endl;

        cout << "Original storage: "<< metadata.getNumBytes()<< " bytes" << endl;

        // Step 4: Extract numerical gamma values

        vector<float> gamma = loader.loadTensor(name);

        cout << "Converted storage: " << gamma.size() * sizeof(float)
         << " bytes" << endl;

        // Step 5: Validate the extracted data

        if (hiddenDim != 576 || metadata.shape != vector<int>{hiddenDim} ||
            gamma.size() != static_cast<size_t>(hiddenDim) ||
            !isfinite(epsilon) ||  epsilon <= 0.0f)
        {
            return false;
        }

        for (float value : gamma)
        {
            if (!isfinite(value))
            {
                return false;
            }
        }

        // Step 6: Print sample weights

        cout << "\nFirst 10 Gamma values:" << endl;

        cout << fixed << setprecision(8);

        for (int i = 0; i < 10; i++)
        {
            cout << gamma[i] << " ";
        }

        cout << endl;

        return true;
    }
    catch (const exception& e)
    {
        cout << "Error: " << e.what() << endl;

        return false;
    }
}

bool testCPURMSNorm()
{
    try
    {
        cout << "\nCPU RMSNorm Test" << endl;
        cout << "----------------------------" << endl;

        // Step 1: Read model configuration

        ifstream configFile("models/smollm2-135m/config.json");

        if (!configFile.is_open())
        {
            throw runtime_error("Unable to open model configuration");
        }

        json config;

        configFile >> config;

        int hiddenDim =
            config.at("hidden_size").get<int>();

        int vocabSize =
            config.at("vocab_size").get<int>();

        float epsilon =
            config.at("rms_norm_eps").get<float>();

        // Step 2: Load token IDs

        TokenLoader tokenLoader( "data/input_tokens.json",vocabSize);

        const vector<int>& tokenIds =tokenLoader.getTokenIds();

        int numTokens = static_cast<int>(tokenIds.size());

        // Step 3: Load pretrained weights

        WeightLoader loader("models/smollm2-135m/model.safetensors");

        string embeddingName = "model.embed_tokens.weight";

        string rmsNormName = "model.layers.0.input_layernorm.weight";

        if (loader.getTensorMetadata(embeddingName).shape
            != vector<int>{vocabSize, hiddenDim} ||
            loader.getTensorMetadata(rmsNormName).shape
            != vector<int>{hiddenDim})
        {
            throw runtime_error( "Unexpected model weight shape");
        }

        vector<float> embeddingWeights = loader.loadTensor(embeddingName);

        vector<float> gamma =loader.loadTensor(rmsNormName);

        // Step 4: Perform embedding lookup

        vector<float> input =
            cpuEmbeddingLookup( tokenIds, embeddingWeights, hiddenDim);

        // Step 5: Apply RMSNorm

        vector<float> output =
            cpuRMSNorm(
                input,
                gamma,
                numTokens,
                hiddenDim,
                epsilon
            );

        // Step 6: Display results

        cout << "Prompt: "
             << tokenLoader.getPrompt() << endl;

        cout << "Number of tokens: "
             << numTokens << endl;

        cout << "Hidden dimension: "
             << hiddenDim << endl;

        cout << "Gamma elements: "
             << gamma.size() << endl;

        cout << "Input elements: "
             << input.size() << endl;

        cout << "Output elements: "
             << output.size() << endl;

        cout << "Output shape: "
             << numTokens << " x "
             << hiddenDim << endl;

        cout << fixed << setprecision(8);

        for (int token = 0; token < numTokens; token++)
        {
            size_t offset =
                static_cast<size_t>(token) * hiddenDim;

            cout << "\nToken ID: "
                 << tokenIds[token] << endl;

            cout << "Before RMSNorm:" << endl;

            for (int col = 0; col < 5; col++)
            {
                cout << input.at(offset + col)
                     << " ";
            }

            cout << endl;

            cout << "After RMSNorm:" << endl;

            for (int col = 0; col < 5; col++)
            {
                cout << output.at(offset + col)
                     << " ";
            }

            cout << endl;
        }

        // Step 7: Validate output

        if (input.size() != output.size())
        {
            return false;
        }

        for (float value : output)
        {
            if (!isfinite(value))
            {
                return false;
            }
        }

        return true;
    }
    catch (const exception& e)
    {
        cout << "Error: " << e.what() << endl;

        return false;
    }
}

double benchmarkRMSNormKernel(
    const float* input,
    const float* gamma,
    float* output,
    int numTokens,
    int hiddenDim,
    float epsilon,
    int threadsPerBlock
)
{
    const int warmupRuns = 20;
    const int benchmarkRuns = 1000;

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;

    auto check = [](cudaError_t error)
    {
        if (error != cudaSuccess)
        {
            throw runtime_error(
                cudaGetErrorString(error)
            );
        }
    };

    try
    {
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&stop));

        // Step 1: Warm-up executions

        for (int i = 0; i < warmupRuns; i++)
        {
            launchRMSNormKernel(
                input,
                gamma,
                output,
                numTokens,
                hiddenDim,
                epsilon,
                threadsPerBlock
            );
        }

        check(cudaDeviceSynchronize());

        // Step 2: Start timing

        check(cudaEventRecord(start));

        // Step 3: Benchmark executions

        for (int i = 0; i < benchmarkRuns; i++)
        {
            launchRMSNormKernel(
                input,
                gamma,
                output,
                numTokens,
                hiddenDim,
                epsilon,
                threadsPerBlock
            );
        }

        // Step 4: Stop timing

        check(cudaEventRecord(stop));

        check(cudaEventSynchronize(stop));

        // Step 5: Calculate execution time

        float totalTimeMs = 0.0f;

        check(cudaEventElapsedTime(
            &totalTimeMs,
            start,
            stop
        ));

        double averageTimeUs =
            (totalTimeMs * 1000.0) / benchmarkRuns;

        // Step 6: Release CUDA events

        cudaEventDestroy(start);
        cudaEventDestroy(stop);

        return averageTimeUs;
    }
    catch (...)
    {
        if (start != nullptr)
        {
            cudaEventDestroy(start);
        }

        if (stop != nullptr)
        {
            cudaEventDestroy(stop);
        }

        throw;
    }
}

bool testGPURMSNorm()
{
    try
    {
        cout << "\nGPU RMSNorm Pipeline Test" << endl;
        cout << "----------------------------" << endl;

        // Step 1: Read model configuration

        ifstream configFile("models/smollm2-135m/config.json");

        if (!configFile.is_open())
        {
            throw runtime_error("Unable to open model configuration");
        }

        json config;

        configFile >> config;

        int hiddenDim = config.at("hidden_size").get<int>();

        int vocabSize = config.at("vocab_size").get<int>();

        float epsilon = config.at("rms_norm_eps").get<float>();

        // Step 2: Load token IDs

        TokenLoader tokenLoader("data/input_tokens.json", vocabSize);

        const vector<int>& tokenIds = tokenLoader.getTokenIds();

        int numTokens = static_cast<int>(tokenIds.size());

        // Step 3: Load pretrained weights

        WeightLoader loader("models/smollm2-135m/model.safetensors");

        ModelWeights weights;

        string embeddingName = "model.embed_tokens.weight";

        string rmsNormName = "model.layers.0.input_layernorm.weight";

        weights.loadWeight(loader, embeddingName);

        weights.loadWeight(loader, rmsNormName);

        Tensor& embeddingMatrix = weights.get(embeddingName);

        Tensor& gamma = weights.get(rmsNormName);

        if (embeddingMatrix.getShape() != vector<int>{vocabSize, hiddenDim} ||
            gamma.getShape() != vector<int>{hiddenDim})
        {
            throw runtime_error("Invalid model weight dimensions");
        }

        // Step 4: Allocate intermediate GPU tensors

        Tensor embeddingOutput({numTokens, hiddenDim});

        Tensor rmsNormOutput({numTokens, hiddenDim});

        // Step 5: Allocate GPU token IDs

        int* rawTokenIds = nullptr;

        size_t bytes = tokenIds.size() * sizeof(int);

        if (cudaMalloc(&rawTokenIds, bytes)!= cudaSuccess)
        {
            throw runtime_error("GPU token allocation failed");
        }

        unique_ptr<int, decltype(&cudaFree)> d_tokenIds(rawTokenIds, cudaFree);

        // Step 6: Transfer token IDs

        if (cudaMemcpy(
                d_tokenIds.get(),
                tokenIds.data(),
                bytes,
                cudaMemcpyHostToDevice
            ) != cudaSuccess)
        {
            throw runtime_error("Token transfer failed");
        }

        // Step 7: Launch embedding kernel

        launchEmbeddingKernel(
            d_tokenIds.get(),
            embeddingMatrix.getData(),
            embeddingOutput.getData(),
            numTokens,
            hiddenDim,
            256
        );

        // Step 8: Launch RMSNorm kernel

        launchRMSNormKernel(
            embeddingOutput.getData(),
            gamma.getData(),
            rmsNormOutput.getData(),
            numTokens,
            hiddenDim,
            epsilon,
            256
        );

        // Step 9: Wait for GPU execution

        cudaError_t error = cudaDeviceSynchronize();

        if (error != cudaSuccess)
        {
            throw runtime_error(
                cudaGetErrorString(error)
            );
        }

        // Step 10: Copy results for inspection

        vector<float> before = embeddingOutput.copyToHost();

        vector<float> after = rmsNormOutput.copyToHost();

        // Load CPU reference weights

        vector<float> cpuEmbeddingWeights =  loader.loadTensor(embeddingName);

        vector<float> cpuGamma = loader.loadTensor(rmsNormName);

        // CPU embedding lookup

        vector<float> cpuInput = cpuEmbeddingLookup( tokenIds, cpuEmbeddingWeights,
                hiddenDim);

        // CPU RMSNorm calculation

        vector<float> cpuResult =
            cpuRMSNorm(
                cpuInput,
                cpuGamma,
                numTokens,
                hiddenDim,
                epsilon
            );

        // Validate tensor sizes and embedding lookup

        if (cpuResult.size() != after.size())
        {
            throw runtime_error("CPU and GPU output size mismatch");
        }

        if (cpuInput != before)
        {
            throw runtime_error("CPU and GPU embedding mismatch");
        }

        // Numerical verification

        double atol = 1e-6;
        double rtol = 1e-5;

        vector<int> configurations = {
            64, 128, 256, 512
        };

        double bestTime = numeric_limits<double>::max();

        int bestThreads = 0;

        bool allConfigurationsPassed = true;

        int trials = 5;

        cout << "\nRMSNorm Kernel Configuration Benchmark"
            << endl;

        cout << "------------------------------------------"
            << endl;

        for (int threads : configurations)
        {
            vector<double> timings;

            // Reset output memory

            cudaError_t resetError = cudaMemset(
                rmsNormOutput.getData(),
                0xFF,
                rmsNormOutput.getNumBytes()
            );

            if (resetError != cudaSuccess)
            {
                throw runtime_error(
                    cudaGetErrorString(resetError)
                );
            }

            // Benchmark each configuration

            for (int trial = 0; trial < trials; trial++)
            {
                double time = benchmarkRMSNormKernel(
                    embeddingOutput.getData(),
                    gamma.getData(),
                    rmsNormOutput.getData(),
                    numTokens,
                    hiddenDim,
                    epsilon,
                    threads
                );

                timings.push_back(time);
            }

            // Retrieve GPU results

            vector<float> gpuResult =
                rmsNormOutput.copyToHost();

            bool correct =
                gpuResult.size() == cpuResult.size();

            double configurationMaxError = 0.0;

            // Verify numerical correctness

            if (correct)
            {
                for (size_t i = 0; i < cpuResult.size(); i++)
                {
                    double cpuValue = cpuResult[i];

                    double gpuValue = gpuResult[i];

                    if (!isfinite(cpuValue) ||
                        !isfinite(gpuValue))
                    {
                        correct = false;
                        break;
                    }

                    double error =
                        abs(cpuValue - gpuValue);

                    double tolerance =
                        atol + rtol * abs(cpuValue);

                    configurationMaxError =
                        max(configurationMaxError, error);

                    if (error > tolerance)
                    {
                        correct = false;
                    }
                }
            }

            if (!correct)
            {
                allConfigurationsPassed = false;
            }

            // Calculate timing statistics

            sort(timings.begin(), timings.end());

            double medianTime =
                timings[timings.size() / 2];

            double minTime = timings.front();

            double maxTime = timings.back();

            size_t sharedMemory =
                threads * sizeof(float);

            // Display results

            cout << fixed << setprecision(4);

            cout << "Threads: " << threads
                << " | Shared: " << sharedMemory << " B"
                << " | Median: " << medianTime << " us"
                << " | Min: " << minTime << " us"
                << " | Max: " << maxTime << " us"
                << " | Error: " << scientific
                << configurationMaxError
                << " | " << (correct ? "PASS" : "FAIL")
                << endl;

            // Select fastest valid configuration

            if (correct && medianTime < bestTime)
            {
                bestTime = medianTime;

                bestThreads = threads;
            }
        }

        if (bestThreads == 0)
        {
            throw runtime_error(
                "No valid RMSNorm configuration"
            );
        }

        cout << fixed << setprecision(4);

        cout << "\nBest RMSNorm configuration: "
            << bestThreads
            << " threads per block" << endl;

        cout << "Best median execution time: "
            << bestTime << " us" << endl;

        double maxError = 0.0;
        double totalError = 0.0;

        size_t mismatches = 0;

        for (size_t i = 0; i < cpuResult.size(); i++)
        {
            double cpuValue = cpuResult[i];

            double gpuValue = after[i];

            if (!isfinite(cpuValue) || !isfinite(gpuValue))
            {
                throw runtime_error(
                    "Non-finite RMSNorm result"
                );
            }

            double error = abs(cpuValue - gpuValue);

            double tolerance = atol + rtol * abs(cpuValue);

            totalError += error;

            if (error > maxError)
            {
                maxError = error;
            }

            if (error > tolerance)
            {
                if (mismatches < 5)
                {
                    cout << "Mismatch at index: "
                        << i << endl;

                    cout << "CPU: "
                        << cpuValue << endl;

                    cout << "GPU: "
                        << gpuValue << endl;

                    cout << "Error: "
                        << error << endl;
                }

                mismatches++;
            }
        }

        double meanError =
            totalError / cpuResult.size();

        cout << "\nRMSNorm Correctness Verification"
            << endl;

        cout << "----------------------------" << endl;

        cout << "CPU elements: "
            << cpuResult.size() << endl;

        cout << "GPU elements: "
            << after.size() << endl;

        cout << "Total comparisons: "
            << cpuResult.size() << endl;

        cout << scientific << setprecision(8);

        cout << "Maximum absolute error: "
            << maxError << endl;

        cout << "Mean absolute error: "
            << meanError << endl;

        cout << "Absolute tolerance: "
            << atol << endl;

        cout << "Relative tolerance: "
            << rtol << endl;

        cout << defaultfloat;

        cout << "Total mismatches: "
            << mismatches << endl;

        cout << "Prompt: "
             << tokenLoader.getPrompt() << endl;

        cout << "Number of tokens: "
             << numTokens << endl;

        cout << "Hidden dimension: "
             << hiddenDim << endl;

        cout << "Loaded GPU weights: "
             << weights.getWeightCount() << endl;

        cout << "Embedding output elements: "
             << embeddingOutput.getNumElements()
             << endl;

        cout << "RMSNorm output elements: "
             << rmsNormOutput.getNumElements()
             << endl;

        cout << "Embedding GPU address: "
             << embeddingOutput.getData() << endl;

        cout << "RMSNorm GPU address: "
             << rmsNormOutput.getData() << endl;

        cout << fixed << setprecision(8);

        for (int token = 0; token < numTokens; token++)
        {
            size_t offset =
                static_cast<size_t>(token) * hiddenDim;

            cout << "\nToken ID: "
                 << tokenIds[token] << endl;

            cout << "Before RMSNorm:" << endl;

            for (int col = 0; col < 5; col++)
            {
                cout << before.at(offset + col)
                     << " ";
            }

            cout << endl;

            cout << "After RMSNorm:" << endl;

            for (int col = 0; col < 5; col++)
            {
                cout << after.at(offset + col)
                     << " ";
            }

            cout << endl;
        }

        // Step 11: Basic validation

        for (float value : after)
        {
            if (!isfinite(value))
            {
                return false;
            }
        }

        return
            before.size() == after.size() && weights.getWeightCount() == 2 &&
            rmsNormOutput.getShape() == vector<int>{numTokens, hiddenDim} &&
            mismatches == 0 && allConfigurationsPassed;
    }
    catch (const exception& e)
    {
        cout << "Error: " << e.what() << endl;

        return false;
    }
}

// Week 2 Day 5
vector<float> cpuLinearProjection(const vector<float>& input, const vector<float>& weight,
    int numTokens, int inputDim, int outputDim)
{
    if (numTokens <= 0 || inputDim <= 0 || outputDim <= 0 ||
        input.size() != size_t(numTokens) * inputDim ||
        weight.size() != size_t(outputDim) * inputDim)
    {
        throw invalid_argument("Invalid linear projection shape");
    }

    vector<float> output(size_t(numTokens) * outputDim);
    for (int row = 0; row < numTokens; row++)
    {
        for (int col = 0; col < outputDim; col++)
        {
            // W is stored as [outputDim, inputDim]. Its rows are columns of W^T.
            double sum = 0.0;
            for (int i = 0; i < inputDim; i++)
            {
                sum += double(input[row * inputDim + i]) * weight[col * inputDim + i];
            }
            output[row * outputDim + col] = float(sum);
        }
    }
    return output;
}

void checkCuda(cudaError_t error)
{
    if (error != cudaSuccess)
    {
        throw runtime_error(cudaGetErrorString(error));
    }
}

bool compareResults(const string& name, const vector<float>& expected,
    const vector<float>& actual, bool maskedScores = false)
{
    if (expected.empty() || expected.size() != actual.size())
    {
        throw runtime_error("Result size mismatch for " + name);
    }

    double total = 0.0;
    double maximum = 0.0;
    int mismatches = 0;
    size_t count = 0;
    for (size_t i = 0; i < expected.size(); i++)
    {
        if (maskedScores && expected[i] == -numeric_limits<float>::infinity()
            && actual[i] == expected[i])
        {
            continue;
        }
        if (!isfinite(expected[i]) || !isfinite(actual[i]))
        {
            mismatches++;
            continue;
        }
        double error = abs(double(expected[i]) - actual[i]);
        maximum = max(maximum, error);
        total += error;
        count++;
        if (error > 0.0001 + 0.0001 * abs(expected[i]))
        {
            mismatches++;
        }
    }
    bool passed = count > 0 && mismatches == 0;
    cout << name << scientific << setprecision(4) << " max=" << maximum
         << " mean=" << total / max(size_t(1), count) << " mismatches=" << mismatches
         << (passed ? " PASS" : " FAIL") << defaultfloat << endl;
    return passed;
}

// The callback contains only launches. Copies and comparisons happen outside timing.
double benchmarkKernel(const function<void()>& launch, int runs = 1000)
{
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    vector<double> times;
    try
    {
        checkCuda(cudaEventCreate(&start));
        checkCuda(cudaEventCreate(&stop));
        for (int trial = 0; trial < 5; trial++)
        {
            for (int i = 0; i < 20; i++)
            {
                launch();
            }
            checkCuda(cudaDeviceSynchronize());
            checkCuda(cudaEventRecord(start));
            for (int i = 0; i < runs; i++)
            {
                launch();
            }
            checkCuda(cudaEventRecord(stop));
            checkCuda(cudaEventSynchronize(stop));
            float milliseconds = 0;
            checkCuda(cudaEventElapsedTime(&milliseconds, start, stop));
            times.push_back(milliseconds * 1000.0 / runs);
        }
    }
    catch (...)
    {
        if (start) cudaEventDestroy(start);
        if (stop) cudaEventDestroy(stop);
        throw;
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    sort(times.begin(), times.end());
    cout << "  us median/min/max " << times[2] << "/" << times.front()
         << "/" << times.back() << endl;
    return times[2];
}

bool testGPULinearProjection(const string& name, Tensor& input, Tensor& weight,
    Tensor& output, const vector<float>& expected, bool benchmark)
{
    int numTokens = input.getShape().at(0);
    int inputDim = input.getShape().at(1);
    int outputDim = weight.getShape().at(0);
    if (input.getShape().size() != 2 ||
        weight.getShape() != vector<int>{outputDim, inputDim} ||
        output.getShape() != vector<int>{numTokens, outputDim})
    {
        throw invalid_argument("Incompatible GPU linear shapes");
    }
    cout << name << " input [" << numTokens << "," << inputDim << "] weight ["
         << outputDim << "," << inputDim << "] output [" << numTokens
         << "," << outputDim << "]" << endl;

    bool passed = true;
    double best = numeric_limits<double>::infinity();
    string winner = "none";
    for (int tile : {0, 8, 16, 32})
    {
        string label = "naive 16x16";
        int threads = 256;
        if (tile != 0)
        {
            label = "tiled " + to_string(tile) + "x" + to_string(tile);
            threads = tile * tile;
        }
        auto launch = [&]()
        {
            if (tile == 0)
            {
                launchNaiveLinearKernel(input.getData(), weight.getData(),
                    output.getData(), numTokens, inputDim, outputDim);
            }
            else
            {
                launchTiledLinearKernel(input.getData(), weight.getData(),
                    output.getData(), numTokens, inputDim, outputDim, tile);
            }
        };
        launch();
        cout << threads << " threads shared=" << 2 * tile * tile * sizeof(float) << " B ";
        bool valid = compareResults(label, expected, output.copyToHost());
        passed &= valid;
        if (benchmark && valid)
        {
            double time = benchmarkKernel(launch);
            if (time < best)
            {
                best = time;
                winner = label;
            }
        }
    }
    if (benchmark)
    {
        cout << "Best " << name << " " << winner << " " << best << " us" << endl;
    }
    return passed;
}

bool testCPULinearProjection()
{
    vector<float> input = {1, 2, 3, 4, 5, 6};
    vector<float> weight = {1, 0, -1, 2, 1, 0};
    vector<float> expected = {-2, 4, -2, 13};
    bool passed = compareResults("CPU manual", expected,
        cpuLinearProjection(input, weight, 2, 3, 2));
    Tensor x({2, 3}), w({2, 3}), y({2, 2});
    x.copyFromHost(input);
    w.copyFromHost(weight);
    passed &= testGPULinearProjection("Manual", x, w, y, expected, false);

    try
    {
        cpuLinearProjection(input, weight, 2, 4, 2);
        return false;
    }
    catch (const invalid_argument&) {}
    try
    {
        testGPULinearProjection("Invalid", x, y, y, expected, false);
        return false;
    }
    catch (const invalid_argument&) {}
    cout << "Invalid linear shapes PASS" << endl;

    input.resize(35 * 37);
    weight.resize(19 * 37);
    for (int i = 0; i < int(input.size()); i++)
    {
        input[i] = (i % 23 - 11) / 13.0f;
    }
    for (int i = 0; i < int(weight.size()); i++)
    {
        weight[i] = (i % 17 - 8) / 9.0f;
    }
    Tensor a({35, 37}), b({19, 37}), c({35, 19});
    a.copyFromHost(input);
    b.copyFromHost(weight);
    passed &= testGPULinearProjection("Rectangular", a, b, c,
        cpuLinearProjection(input, weight, 35, 37, 19), false);
    return passed;
}

Tensor& loadProjection(const WeightLoader& loader, ModelWeights& weights,
    const string& projection, int outputDim, int inputDim)
{
    string name = "model.layers.0.self_attn." + projection + "_proj.weight";
    if (loader.getTensorMetadata(name).shape != vector<int>{outputDim, inputDim})
    {
        throw runtime_error("Unexpected weight shape for " + name);
    }
    weights.loadWeight(loader, name);
    Tensor& weight = weights.get(name);
    vector<float> values = weight.copyToHost();
    cout << name << " [" << outputDim << "," << inputDim << "] "
         << weight.getNumElements() << " parameters, GPU " << weight.getNumBytes()
         << " bytes, first values ";
    for (size_t i = 0; i < 5 && i < values.size(); i++)
    {
        cout << values[i] << " ";
    }
    cout << endl;
    return weight;
}

bool testAttentionHeadLayout(int numHeads, int numKVHeads, int headDim)
{
    if (numKVHeads <= 0 || numHeads <= 0 || numHeads % numKVHeads || headDim <= 0)
    {
        throw invalid_argument("Invalid grouped-query layout");
    }
    cout << "Query to KV head mapping ";
    for (int queryHead = 0; queryHead < numHeads; queryHead++)
    {
        int kvHead = queryHead / (numHeads / numKVHeads);
        cout << queryHead << "->" << kvHead << " ";
        if (kvHead != queryHead * numKVHeads / numHeads)
        {
            return false;
        }
    }
    cout << "headDim=" << headDim << endl;
    return true;
}

// Week 2 Day 6
vector<float> cpuRoPE(const vector<float>& input, int numTokens, int numHeads,
    int headDim, float theta, int startPosition)
{
    vector<float> output(input.size());
    int halfDim = headDim / 2;
    for (int token = 0; token < numTokens; token++)
    {
        for (int head = 0; head < numHeads; head++)
        {
            int offset = (token * numHeads + head) * headDim;
            for (int i = 0; i < halfDim; i++)
            {
                double frequency = 1.0 / pow(double(theta), 2.0 * i / headDim);
                double angle = (token + startPosition) * frequency;
                double first = input[offset + i];
                double second = input[offset + i + halfDim];
                output[offset + i] = float(first * cos(angle) - second * sin(angle));
                output[offset + i + halfDim] = float(first * sin(angle) + second * cos(angle));
            }
        }
    }
    return output;
}

vector<float> cpuAttentionScores(const vector<float>& q, const vector<float>& k,
    int numTokens, int numHeads, int numKVHeads, int headDim)
{
    // Future entries retain -infinity, so exp(score - maximum) will be zero.
    vector<float> scores(size_t(numHeads) * numTokens * numTokens,
        -numeric_limits<float>::infinity());
    for (int head = 0; head < numHeads; head++)
    {
        int kvHead = head / (numHeads / numKVHeads);
        for (int row = 0; row < numTokens; row++)
        {
            for (int col = 0; col <= row; col++)
            {
                double sum = 0.0;
                for (int i = 0; i < headDim; i++)
                {
                    float query = q[(row * numHeads + head) * headDim + i];
                    float key = k[(col * numKVHeads + kvHead) * headDim + i];
                    sum += double(query) * key;
                }
                scores[(head * numTokens + row) * numTokens + col] =
                    float(sum / sqrt(double(headDim)));
            }
        }
    }
    return scores;
}

vector<float> cpuSoftmax(const vector<float>& scores, int rows, int cols)
{
    vector<float> probabilities(scores.size());
    for (int row = 0; row < rows; row++)
    {
        int offset = row * cols;
        double maximum = scores[offset];
        for (int col = 1; col < cols; col++)
        {
            maximum = max(maximum, double(scores[offset + col]));
        }
        double sum = 0.0;
        for (int col = 0; col < cols; col++)
        {
            sum += exp(scores[offset + col] - maximum);
        }
        for (int col = 0; col < cols; col++)
        {
            probabilities[offset + col] = float(exp(scores[offset + col] - maximum) / sum);
        }
    }
    return probabilities;
}

vector<float> cpuAttentionOutput(const vector<float>& probabilities, const vector<float>& v,
    int numTokens, int numHeads, int numKVHeads, int headDim)
{
    vector<float> output(size_t(numTokens) * numHeads * headDim);
    for (int token = 0; token < numTokens; token++)
    {
        for (int head = 0; head < numHeads; head++)
        {
            int kvHead = head / (numHeads / numKVHeads);
            for (int i = 0; i < headDim; i++)
            {
                double sum = 0.0;
                for (int col = 0; col < numTokens; col++)
                {
                    float probability = probabilities[(head * numTokens + token) * numTokens + col];
                    sum += double(probability) * v[(col * numKVHeads + kvHead) * headDim + i];
                }
                output[(token * numHeads + head) * headDim + i] = float(sum);
            }
        }
    }
    return output;
}

bool validProbabilities(const vector<float>& probabilities, int cols, bool causal)
{
    for (size_t row = 0; row < probabilities.size() / cols; row++)
    {
        double sum = 0.0;
        for (int col = 0; col < cols; col++)
        {
            float p = probabilities[row * cols + col];
            if (!isfinite(p) || p < 0 || (causal && col > int(row % cols) && p != 0))
            {
                return false;
            }
            sum += p;
        }
        if (abs(sum - 1.0) > 1e-5)
        {
            return false;
        }
    }
    return true;
}

bool testRoPE()
{
    // With theta=16 and headDim=4 the two angles at position 1 are 1 and 0.25.
    vector<float> input = {1, 0, 0, 1};
    vector<float> rotated = {0.54030231f, -0.24740396f, 0.84147098f, 0.96891242f};
    Tensor x({1, 4}), y({1, 4});
    x.copyFromHost(input);
    bool passed = true;
    for (int position : {0, 1})
    {
        const vector<float>& expected = position == 0 ? input : rotated;
        passed &= compareResults("CPU RoPE", expected, cpuRoPE(input, 1, 1, 4, 16, position));
        launchRoPEKernel(x.getData(), y.getData(), 1, 1, 4, 16, position, 64);
        passed &= compareResults("GPU RoPE", expected, y.copyToHost());
    }
    return passed;
}

bool testSoftmax()
{
    vector<float> input(2 * 1031);
    for (int i = 0; i < int(input.size()); i++)
    {
        input[i] = (i < 1031 ? 10000.0f : -10000.0f) + i % 11;
    }
    Tensor x({2, 1031}), y({2, 1031});
    x.copyFromHost(input);
    vector<float> expected = cpuSoftmax(input, 2, 1031);
    bool passed = validProbabilities(expected, 1031, false);
    for (int threads : {64, 128, 256, 512})
    {
        launchSoftmaxKernel(x.getData(), y.getData(), 2, 1031, threads);
        vector<float> actual = y.copyToHost();
        passed &= validProbabilities(actual, 1031, false);
        passed &= compareResults("Long softmax", expected, actual);
    }
    return passed;
}

bool testCausalMask(int numTokens)
{
    // Equal logits give prefix averages. Two query heads share each value head.
    vector<float> queries(numTokens * 4, 1.0f);
    vector<float> keys(numTokens * 2, 2.0f);
    vector<float> values;
    vector<float> expected;
    for (int i = 1; i <= numTokens; i++)
    {
        values.push_back(float(i));
        values.push_back(float(10 * i));
        float mean = (i + 1) / 2.0f;
        expected.insert(expected.end(), {mean, mean, 10 * mean, 10 * mean});
    }
    Tensor q({numTokens, 4}), k({numTokens, 2}), v({numTokens, 2});
    Tensor scores({4, numTokens, numTokens}), probabilities({4, numTokens, numTokens});
    Tensor output({numTokens, 4});
    q.copyFromHost(queries);
    k.copyFromHost(keys);
    v.copyFromHost(values);
    launchAttentionScoresKernel(q.getData(), k.getData(), scores.getData(),
        numTokens, 4, 2, 1, 64);
    launchSoftmaxKernel(scores.getData(), probabilities.getData(), 4 * numTokens, numTokens, 64);
    launchAttentionOutputKernel(probabilities.getData(), v.getData(), output.getData(),
        numTokens, 4, 2, 1, 64);

    vector<float> cpuScores = cpuAttentionScores(queries, keys, numTokens, 4, 2, 1);
    vector<float> cpuP = cpuSoftmax(cpuScores, 4 * numTokens, numTokens);
    bool passed = compareResults("Masked scores", cpuScores, scores.copyToHost(), true);
    passed &= validProbabilities(probabilities.copyToHost(), numTokens, true);
    passed &= compareResults("Causal softmax", cpuP, probabilities.copyToHost());
    passed &= compareResults("CPU prefix means", expected,
        cpuAttentionOutput(cpuP, values, numTokens, 4, 2, 1));
    passed &= compareResults("GPU prefix means", expected, output.copyToHost());
    return passed;
}

bool benchmarkAttention(const string& name, const function<void(int)>& launch,
    Tensor& output, const vector<float>& expected, bool masked = false,
    int softmaxCols = 0, bool fullPipeline = false)
{
    double best = numeric_limits<double>::infinity();
    int winner = 0;
    bool passed = true;
    for (int threads : {64, 128, 256, 512})
    {
        launch(threads);
        vector<float> actual = output.copyToHost();
        cout << threads << " threads ";
        if (!fullPipeline)
        {
            size_t sharedBytes = softmaxCols ? threads * sizeof(float) : 0;
            cout << "shared=" << sharedBytes << " B ";
        }
        bool valid = compareResults(name, expected, actual, masked);
        if (softmaxCols && !validProbabilities(actual, softmaxCols, true))
        {
            cout << "Probability checks FAIL" << endl;
            valid = false;
        }
        passed &= valid;
        if (valid)
        {
            double time = benchmarkKernel([&]() { launch(threads); });
            if (time < best)
            {
                best = time;
                winner = threads;
            }
        }
    }
    cout << "Best " << name << " " << winner << " threads " << best << " us" << endl;
    return passed;
}

static bool writeReference = false;

bool testDecoderLayer(const WeightLoader& loader, ModelWeights& weights, Tensor& embedded,
    const vector<float>& cpuEmbedded, const vector<float>& cpuAttention)
{
    vector<float> values = {-1000, -2, 0, 1, 1000};
    Tensor a({5}), b({5}), result({5});
    a.copyFromHost(values);
    b.copyFromHost({1, 2, 3, 4, 5});
    tensorAdd(a, b, result);
    bool passed = compareResults("Residual", {-999, 0, 3, 5, 1005}, result.copyToHost());
    launchMultiplyKernel(a.getData(), b.getData(), result.getData(), 5);
    passed &= compareResults("Multiply", {-1000, -4, 0, 4, 5000}, result.copyToHost());
    launchSiLUKernel(a.getData(), result.getData(), 5);
    passed &= compareResults("SiLU", cpuSiLU(values), result.copyToHost());

    ModelConfig config;
    int n = embedded.getShape()[0];
    int hidden = config.hiddenDim;
    int intermediate = config.intermediateDim;
    LayerWeights layer = loadLayer(weights, loader, config, 0, true);
    LayerBuffers buffers(config, n);
    Tensor output({n, hidden});
    decoderLayer(config, layer, buffers, embedded, output);

    vector<float> residual(cpuEmbedded.size());
    for (size_t i = 0; i < residual.size(); i++)
    {
        residual[i] = cpuEmbedded[i] + cpuAttention[i];
    }
    string prefix = "model.layers.0.";
    auto norm = cpuRMSNorm(residual, loader.loadTensor(prefix + "post_attention_layernorm.weight"),
        n, hidden, config.rmsNormEpsilon);
    auto gate = cpuLinearProjection(norm, loader.loadTensor(prefix + "mlp.gate_proj.weight"),
        n, hidden, intermediate);
    auto up = cpuLinearProjection(norm, loader.loadTensor(prefix + "mlp.up_proj.weight"),
        n, hidden, intermediate);
    auto activated = cpuSiLU(gate);
    vector<float> product(gate.size());
    for (size_t i = 0; i < product.size(); i++)
    {
        product[i] = activated[i] * up[i];
    }
    auto down = cpuLinearProjection(product, loader.loadTensor(prefix + "mlp.down_proj.weight"),
        n, intermediate, hidden);
    vector<float> expected(residual.size());
    for (size_t i = 0; i < expected.size(); i++)
    {
        expected[i] = residual[i] + down[i];
    }
    passed &= compareResults("residual", residual, buffers.residual.copyToHost());
    passed &= compareResults("norm", norm, buffers.norm.copyToHost());
    passed &= compareResults("gate", gate, buffers.gate.copyToHost());
    passed &= compareResults("up", up, buffers.up.copyToHost());
    passed &= compareResults("activated", activated, buffers.activated.copyToHost());
    passed &= compareResults("product", product, buffers.product.copyToHost());
    passed &= compareResults("down", down, buffers.down.copyToHost());
    auto actual = output.copyToHost();
    passed &= compareResults("Decoder layer", expected, actual);
    if (writeReference)
    {
        ofstream file("build/layer.bin", ios::binary);
        file.write(reinterpret_cast<const char*>(actual.data()), actual.size() * sizeof(float));
        if (!file) throw runtime_error("Cannot export layer");
    }

    int count = n * intermediate;
    cout << "SiLU 256 threads, elements " << count << endl;
    benchmarkKernel([&]() {
        launchSiLUKernel(buffers.gate.getData(), buffers.activated.getData(), count);
    });
    cout << "Multiply 256 threads, elements " << count << endl;
    benchmarkKernel([&]() {
        launchMultiplyKernel(buffers.activated.getData(), buffers.up.getData(),
            buffers.product.getData(), count);
    });
    cout << "Decoder 8x8 linear, 256 threads, output elements " << n * hidden << endl;
    benchmarkKernel([&]() {
        decoderLayer(config, layer, buffers, embedded, output);
    }, 20);
    return passed;
}

bool testCompleteAttentionPipeline()
{
    ifstream configFile("models/smollm2-135m/config.json");
    json config;
    configFile >> config;
    int hiddenDim = config.at("hidden_size");
    int vocabSize = config.at("vocab_size");
    int numHeads = config.at("num_attention_heads");
    int numKVHeads = config.at("num_key_value_heads");
    float epsilon = config.at("rms_norm_eps");
    if (numHeads <= 0 || hiddenDim % numHeads != 0)
    {
        throw invalid_argument("Invalid head dimensions");
    }
    int headDim = hiddenDim / numHeads;
    bool passed = testAttentionHeadLayout(numHeads, numKVHeads, headDim);
    int kvDim = numKVHeads * headDim;

    TokenLoader tokens("data/input_tokens.json", vocabSize);
    int numTokens = int(tokens.getTokenCount());
    WeightLoader loader("models/smollm2-135m/model.safetensors");
    ModelWeights weights;
    string embeddingName = "model.embed_tokens.weight";
    string gammaName = "model.layers.0.input_layernorm.weight";
    weights.loadWeight(loader, embeddingName);
    weights.loadWeight(loader, gammaName);
    Tensor& embedding = weights.get(embeddingName);
    Tensor& gamma = weights.get(gammaName);
    if (embedding.getShape() != vector<int>{vocabSize, hiddenDim} ||
        gamma.getShape() != vector<int>{hiddenDim})
    {
        throw runtime_error("Invalid embedding or gamma shape");
    }

    int* rawIds = nullptr;
    checkCuda(cudaMalloc(&rawIds, numTokens * sizeof(int)));
    unique_ptr<int, decltype(&cudaFree)> ids(rawIds, cudaFree);
    checkCuda(cudaMemcpy(ids.get(), tokens.getTokenIds().data(),
        numTokens * sizeof(int), cudaMemcpyHostToDevice));

    Tensor embedded({numTokens, hiddenDim}), normalized({numTokens, hiddenDim});
    launchEmbeddingKernel(ids.get(), embedding.getData(), embedded.getData(),
        numTokens, hiddenDim);
    launchRMSNormKernel(embedded.getData(), gamma.getData(), normalized.getData(),
        numTokens, hiddenDim, epsilon);

    vector<float> cpuEmbedded = cpuEmbeddingLookup(tokens.getTokenIds(),
        loader.loadTensor(embeddingName), hiddenDim);
    vector<float> cpuNormalized = cpuRMSNorm(cpuEmbedded, loader.loadTensor(gammaName),
        numTokens, hiddenDim, epsilon);
    passed &= compareResults("Embedding", cpuEmbedded, embedded.copyToHost());
    passed &= compareResults("RMSNorm", cpuNormalized, normalized.copyToHost());

    // Each contiguous group of headDim columns is one head. No reshape copy.
    Tensor& qWeight = loadProjection(loader, weights, "q", hiddenDim, hiddenDim);
    Tensor q({numTokens, hiddenDim});
    vector<float> cpuQ = cpuLinearProjection(cpuNormalized,
        loader.loadTensor("model.layers.0.self_attn.q_proj.weight"), numTokens, hiddenDim, hiddenDim);
    passed &= testGPULinearProjection("Q", normalized, qWeight, q, cpuQ, true);

    Tensor& kWeight = loadProjection(loader, weights, "k", kvDim, hiddenDim);
    Tensor k({numTokens, kvDim});
    vector<float> cpuK = cpuLinearProjection(cpuNormalized,
        loader.loadTensor("model.layers.0.self_attn.k_proj.weight"), numTokens, hiddenDim, kvDim);
    passed &= testGPULinearProjection("K", normalized, kWeight, k, cpuK, true);

    Tensor& vWeight = loadProjection(loader, weights, "v", kvDim, hiddenDim);
    Tensor v({numTokens, kvDim});
    vector<float> cpuV = cpuLinearProjection(cpuNormalized,
        loader.loadTensor("model.layers.0.self_attn.v_proj.weight"), numTokens, hiddenDim, kvDim);
    passed &= testGPULinearProjection("V", normalized, vWeight, v, cpuV, true);

    // Day 6: keep the original projections intact for repeated measurements.
    if (config.value("rope_interleaved", false) || !config.at("rope_scaling").is_null()
        || headDim % 2 || config.value("attention_bias", false))
    {
        throw runtime_error("Expected unscaled rotate-half attention without bias");
    }
    float theta = config.at("rope_theta");
    Tensor rotatedQ({numTokens, numHeads, headDim});
    Tensor rotatedK({numTokens, numKVHeads, headDim});
    Tensor scores({numHeads, numTokens, numTokens});
    Tensor probabilities({numHeads, numTokens, numTokens});
    Tensor context({numTokens, hiddenDim}), projected({numTokens, hiddenDim});
    Tensor& oWeight = loadProjection(loader, weights, "o", hiddenDim, hiddenDim);

    vector<float> cpuRotatedQ = cpuRoPE(cpuQ, numTokens, numHeads, headDim, theta, 0);
    vector<float> cpuRotatedK = cpuRoPE(cpuK, numTokens, numKVHeads, headDim, theta, 0);
    vector<float> cpuScores = cpuAttentionScores(cpuRotatedQ, cpuRotatedK,
        numTokens, numHeads, numKVHeads, headDim);
    vector<float> cpuP = cpuSoftmax(cpuScores, numHeads * numTokens, numTokens);
    passed &= validProbabilities(cpuP, numTokens, true);
    vector<float> cpuContext = cpuAttentionOutput(cpuP, cpuV,
        numTokens, numHeads, numKVHeads, headDim);
    vector<float> cpuProjected = cpuLinearProjection(cpuContext,
        loader.loadTensor("model.layers.0.self_attn.o_proj.weight"),
        numTokens, hiddenDim, hiddenDim);

    auto rotateQ = [&](int threads)
    {
        launchRoPEKernel(q.getData(), rotatedQ.getData(), numTokens,
            numHeads, headDim, theta, 0, threads);
    };
    auto rotateK = [&](int threads)
    {
        launchRoPEKernel(k.getData(), rotatedK.getData(), numTokens,
            numKVHeads, headDim, theta, 0, threads);
    };
    auto calculateScores = [&](int threads)
    {
        launchAttentionScoresKernel(rotatedQ.getData(), rotatedK.getData(),
            scores.getData(), numTokens, numHeads, numKVHeads, headDim, threads);
    };
    auto softmax = [&](int threads)
    {
        launchSoftmaxKernel(scores.getData(), probabilities.getData(),
            numHeads * numTokens, numTokens, threads);
    };
    auto attentionOutput = [&](int threads)
    {
        launchAttentionOutputKernel(probabilities.getData(), v.getData(),
            context.getData(), numTokens, numHeads, numKVHeads, headDim, threads);
    };

    passed &= benchmarkAttention("RoPE Q", rotateQ, rotatedQ, cpuRotatedQ);
    passed &= benchmarkAttention("RoPE K", rotateK, rotatedK, cpuRotatedK);
    passed &= benchmarkAttention("Scores", calculateScores, scores, cpuScores, true);
    passed &= benchmarkAttention("Softmax", softmax, probabilities, cpuP, false, numTokens);
    passed &= benchmarkAttention("Attention output", attentionOutput, context, cpuContext);
    passed &= testGPULinearProjection("O", context, oWeight, projected, cpuProjected, true);

    // Fixed linear tiles keep pipeline measurements independent of benchmark winners.
    auto pipeline = [&](int threads)
    {
        launchEmbeddingKernel(ids.get(), embedding.getData(), embedded.getData(),
            numTokens, hiddenDim, threads);
        launchRMSNormKernel(embedded.getData(), gamma.getData(), normalized.getData(),
            numTokens, hiddenDim, epsilon, threads);
        launchTiledLinearKernel(normalized.getData(), qWeight.getData(), q.getData(),
            numTokens, hiddenDim, hiddenDim, 16);
        launchTiledLinearKernel(normalized.getData(), kWeight.getData(), k.getData(),
            numTokens, hiddenDim, kvDim, 16);
        launchTiledLinearKernel(normalized.getData(), vWeight.getData(), v.getData(),
            numTokens, hiddenDim, kvDim, 16);
        rotateQ(threads);
        rotateK(threads);
        calculateScores(threads);
        softmax(threads);
        attentionOutput(threads);
        launchTiledLinearKernel(context.getData(), oWeight.getData(), projected.getData(),
            numTokens, hiddenDim, hiddenDim, 16);
    };
    cout << "Pipeline: linear 16x16 shared=2048 B, RMSNorm and softmax shared=4 B/thread" << endl;
    passed &= benchmarkAttention("Pipeline", pipeline, projected, cpuProjected, false, 0, true);
    passed &= testDecoderLayer(loader, weights, embedded, cpuEmbedded, cpuProjected);
    return passed;
}

bool testLayerZero()
{
    try
    {
        bool passed = testCPULinearProjection();
        passed &= testRoPE();
        passed &= testSoftmax();
        passed &= testCausalMask(1);
        passed &= testCausalMask(4);
        passed &= testCausalMask(7);
        passed &= testCompleteAttentionPipeline();
        return passed;
    }
    catch (const exception& error)
    {
        cerr << "Layer zero test failed: " << error.what() << endl;
        return false;
    }
}

int main(int argc, char** argv)
{
    writeReference = argc == 2 && string(argv[1]) == "--verify-layer";
    string mode = argc > 1 ? argv[1] : "--test";
    if (mode == "--list-models")
    {
        listModels();
        return 0;
    }
    if (mode == "--kernel-benchmark") return benchmarkKernels() ? 0 : 1;
    if (mode == "--generate" || mode == "--benchmark")
    {
        return runGeneration(mode == "--benchmark", argc, argv);
    }
    if (argc > 2 || (mode != "--test" && mode != "--verify-model" && !writeReference))
    {
        cerr << "Use --test, --verify-layer, --verify-model, --generate or --benchmark" << endl;
        return 1;
    }
    if (argc == 2 && string(argv[1]) == "--verify-model")
    {
        return testModel(true) ? 0 : 1;
    }
    cout << "AdaptiveCUDA Component Tests" << endl;
    cout << "----------------------------" << endl;

    bool test1 = testBasicAddition();
    bool test2 = testLargeTensor();
    bool test3 = testShapeMismatch();
    bool test4 = testDataSizeMismatch();
    bool test5 = testWeightLoader();
    bool test6 = testWeightExtraction();
    bool test7 = testMissingFile();
    bool test8 = testMissingTensor();
    bool test9 = testInvalidWeights("models/invalid_shape.safetensors",
    "Negative dimension: test.weight");

    bool test10 = testInvalidWeights("models/invalid_offsets.safetensors",
    "Invalid offsets: test.weight");

    bool test11 = testInvalidWeights("models/invalid_size.safetensors",
    "Tensor byte size mismatch: test.weight");

    bool test12 = testInvalidWeights("models/unsupported_dtype.safetensors",
    "Unsupported data type: F16");
    
    bool test13 = testGPUWeightTransfer();

    bool test14 = testPersistentGPUWeights();

    bool test15 = testGPUMemoryUsage();

    bool test16 = testPretrainedWeights();

    bool test17 = testPretrainedGPUWeights();

    bool test18 = testTokenLoader();

    bool test19 = testInvalidTokens(
    "data/negative_token.json",
    "Token ID out of vocabulary range"
    );

    bool test20 = testInvalidTokens(
        "data/out_of_range_token.json",
        "Token ID out of vocabulary range"
    );

    bool test21 = testInvalidTokens(
        "data/empty_tokens.json",
        "Invalid or empty token array"
    );

    bool test22 = testInvalidTokens(
        "data/invalid_count.json",
        "Token count mismatch"
    );

    bool test23 = testInvalidTokens(
        "data/invalid_token_type.json",
        "Token ID must be an integer"
    );

    bool test24 = testEmbeddingMatrix();

    bool test25 = testGPUEmbeddingMatrix();

    bool test26 = testEmbeddingVerification();

    bool test27 = testGPUTokenTransfer();

    bool test28 = testEmbeddingLookup();

    bool test29 = testRMSNormWeights();

    bool test30 = testCPURMSNorm();

    bool test31 = testGPURMSNorm();
    bool test32 = testLayerZero();
    bool test33 = testModel(false);
    bool test34 = testArgmax();
    bool cachePassed = testCache();

    cout << "\nTest Results" << endl;
    cout << "----------------------------" << endl;

    cout << "Basic addition: "
         << (test1 ? "PASSED" : "FAILED") << endl;

    cout << "Large tensor addition: "
         << (test2 ? "PASSED" : "FAILED") << endl;

    cout << "Shape mismatch detection: "
         << (test3 ? "PASSED" : "FAILED") << endl;

    cout << "Data size mismatch detection: "
         << (test4 ? "PASSED" : "FAILED") << endl;

    cout << "WeightLoader test: "
         << (test5 ? "PASSED" : "FAILED") << endl;

    cout << "Weight extraction: "
         << (test6 ? "PASSED" : "FAILED") << endl;

    cout << "Missing file detection: "
         << (test7 ? "PASSED" : "FAILED") << endl;

    cout << "Missing tensor detection: "
         << (test8 ? "PASSED" : "FAILED") << endl;
    
    cout << "Negative dimension detection: "
     << (test9 ? "PASSED" : "FAILED") << endl;

    cout << "Invalid offset detection: "
     << (test10 ? "PASSED" : "FAILED") << endl;

    cout << "Invalid byte size detection: "
     << (test11 ? "PASSED" : "FAILED") << endl;

    cout << "Unsupported dtype detection: "
     << (test12 ? "PASSED" : "FAILED") << endl;

    cout << "GPU weight transfer: "
     << (test13 ? "PASSED" : "FAILED") << endl;

    cout << "Persistent GPU weights: "
     << (test14 ? "PASSED" : "FAILED")
     << endl;
    
    cout << "Pretrained weight extraction: "
     << (test16 ? "PASSED" : "FAILED")
     << endl;
    
    cout << "Pretrained GPU weight transfer: "
     << (test17 ? "PASSED" : "FAILED")
     << endl;

    cout << "TokenLoader test: "
     << (test18 ? "PASSED" : "FAILED") << endl;

    cout << "Negative token detection: "
     << (test19 ? "PASSED" : "FAILED") << endl;

    cout << "Out of range token detection: "
     << (test20 ? "PASSED" : "FAILED") << endl;

    cout << "Empty token detection: "
     << (test21 ? "PASSED" : "FAILED") << endl;

    cout << "Token count mismatch detection: "
     << (test22 ? "PASSED" : "FAILED") << endl;

    cout << "Invalid token type detection: "
     << (test23 ? "PASSED" : "FAILED") << endl;
    
    cout << "Embedding matrix test: "
     << (test24 ? "PASSED" : "FAILED") << endl;

    cout << "GPU embedding matrix test: "
     << (test25 ? "PASSED" : "FAILED") << endl;

    cout << "Embedding verification test: "
     << (test26 ? "PASSED" : "FAILED") << endl;

    cout << "GPU token transfer: "
     << (test27 ? "PASSED" : "FAILED") << endl;

    cout << "CUDA embedding lookup: "
     << (test28 ? "PASSED" : "FAILED") << endl;

    cout << "RMSNorm weight extraction: "
     << (test29 ? "PASSED" : "FAILED") << endl;

    cout << "CPU RMSNorm test: "
     << (test30 ? "PASSED" : "FAILED") << endl;

    cout << "GPU RMSNorm pipeline test: "
     << (test31 ? "PASSED" : "FAILED") << endl;

    cout << "Layer zero attention: " << (test32 ? "PASSED" : "FAILED") << endl;

    cout << "Model forward: " << (test33 ? "PASSED" : "FAILED") << endl;
    cout << "Greedy argmax: " << (test34 ? "PASSED" : "FAILED") << endl;
    cout << "KV cache: " << (cachePassed ? "PASSED" : "FAILED") << endl;
    if (cachePassed && test34 && test33 && test32 && test1 && test2 && test3 && test4 &&
    test5 && test6 && test7 && test8 &&
    test9 && test10 && test11 && test12 &&
    test13 && test14 && test15 && test16 &&
    test17 && test18 && test19 && test20 &&
    test21 && test22 && test23 && test24 && test25 && test26 &&test27 && test28 
    &&test29 &&test30 && test31)  
    {
        cout << "All component tests passed." << endl;
        return 0;
    }

    cout << "Some component tests failed." << endl;

    return 1;
}
