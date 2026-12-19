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

using namespace std;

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

int main()
{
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

    if (test1 && test2 && test3 && test4 &&
    test5 && test6 && test7 && test8 &&
    test9 && test10 && test11 && test12 && test13 && test14 && test15 && test16 &&
    test17)
    {
        cout << "All component tests passed." << endl;
        return 0;
    }

    cout << "Some component tests failed." << endl;

    return 1;
}