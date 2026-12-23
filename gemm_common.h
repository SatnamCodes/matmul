#include <iostream>
#include <cuda.h>
#include<cudaProfiler.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <vector>
#include <cstring>

//cuda error checker macro
#define CHECK_CUDA(call)                                      \
do {                                                           \
    cudaError_t err = call;                                   \
    if(err != cudaSuccess){                                   \
        std::cerr << "CUDA Error: "                           \
                  << cudaGetErrorString(err)                  \
                  << " at line " << __LINE__ << std::endl;    \
        exit(EXIT_FAILURE);                                   \
    }                                                          \
} while(0)