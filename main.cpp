#include <iostream>
#include <vector>
#include <stdexcept>

#include "adaptivecuda/tensor.h"
#include "adaptivecuda/tensor_ops.h"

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

int main()
{
    cout << "AdaptiveCUDA Component Tests" << endl;
    cout << "----------------------------" << endl;

    bool test1 = testBasicAddition();
    bool test2 = testLargeTensor();
    bool test3 = testShapeMismatch();
    bool test4 = testDataSizeMismatch();

    cout << "Basic addition: "
         << (test1 ? "PASSED" : "FAILED") << endl;

    cout << "Large tensor addition: "
         << (test2 ? "PASSED" : "FAILED") << endl;

    cout << "Shape mismatch detection: "
         << (test3 ? "PASSED" : "FAILED") << endl;

    cout << "Data size mismatch detection: "
         << (test4 ? "PASSED" : "FAILED") << endl;

    if (test1 && test2 && test3 && test4)
    {
        cout << "All component tests passed." << endl;
        return 0;
    }

    cout << "Some component tests failed." << endl;

    return 1;
}