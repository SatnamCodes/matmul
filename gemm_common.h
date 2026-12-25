#pragma ____
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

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

#define CHECK_CUBLAS(call)                                            \
do {                                                                   \
    cublasStatus_t st = call;                                         \
    if (st != CUBLAS_STATUS_SUCCESS) {                                \
        std::cerr << "cuBLAS Error: " << st << " at line " << __LINE__ \
                  << std::endl;                                       \
        exit(EXIT_FAILURE);                                           \
    }                                                                  \
} while(0)

inline void fill_random(std::vector<float>& v, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-1.0f, -1.0f);
    for (float& x : v) x = dist(gen);
}

// Row-major C = A * B, using column-major cuBLAS
inline void cublas_reference(cublasHandle_t handle, int M, int N, int K,
                             const float* d_A, const float* d_B, float* d_C) {
    const float alpha = 1.0f, beta = 0.0f;
    CHECK_CUBLAS(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                             N, M, K, &alpha,
                             d_B, N, d_A, K, &beta, d_C, N));
}

// Largest difference / largest reference value
inline float max_rel_error(const std::vector<float>& C, const std::vector<float>& ref) {
    if (C.size() != ref.size()) throw std::runtime_error("size mismatch");
    float max_diff = 0.0f, max_ref = 0.0f;
    for (size_t i = 0; i < C.size(); ++i) {
        if (!std::isfinite(C[i])) return std::numeric_limits<float>::infinity();
        max_diff = std::max(max_diff, std::fabs(C[i]-ref[i]));
        max_ref  = std::max(max_ref, std::fabs(ref[i]));
    }
    return max_diff / max_ref;
}