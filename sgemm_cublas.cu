#include <cublas_v2.h>
#include<cuda_runtime.h>
#include<iostream>
#include<vector>
#include <cstdlib>

using namespace std;
#define CHECK_CUDA(call) do{ \
    cudaError_t err = (call); \
    if (err!=cudaSuccess){ \
        std::cerr <<"CUDA error: "<<cudaGetErrorString(err) \
        << " at " << __FILE__<<":"<<__LINE__<<"\n"; \
        std::exit(EXIT_FAILURE); \
    }\
} while(0)

#define CHECK_CUBLAS(call) do{  \
    cublasStatus_t st = (call);   \
    if(st!=CUBLAS_STATUS_SUCCESS){  \
        std::cerr<<"cuBLAS error: " << st \
        <<" at "<<__FILE__<<":"<<__LINE__<<"\n"; \
        std::exit(EXIT_FAILURE); \
    } \
} while(0)

int main(){
    const int M = 1024;
    const int K = 512;
    const int N = 2048;

    const int warmup_iters =10;
    const int bench_iters = 50;

    const float alpha = 1.0f;
    const float beta = 0.0f;

    vector<float> h_A(M*K,1.0f);
    vector<float> h_B(K*N,2.0f);
    vector<float> h_C(M*N,0.0f);
    
    size_t bytes_A = (size_t)M * K * sizeof(float);
    size_t bytes_B = (size_t)K * N * sizeof(float);
    size_t bytes_C = (size_t)M * N * sizeof(float);




    float *d_A = nullptr, *d_B = nullptr,*d_C = nullptr;

    CHECK_CUDA(cudaMalloc(&d_A,M*K*sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_B,K*N*sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_C,M*N*sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_A, h_A.data(), M * K * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_B, h_B.data(), K * N * sizeof(float), cudaMemcpyHostToDevice));

    cublasHandle_t handle;
    CHECK_CUBLAS(cublasCreate(&handle));

    cudaEvent_t start,stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    for(int i = 0 ; i < warmup_iters; ++i){
        CHECK_CUBLAS(cublasSgemm(handle,CUBLAS_OP_N,CUBLAS_OP_N, N, M, K, &alpha, d_B,N ,d_A,K, &beta, d_C, N));
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    // 2. Timed benchmark loop
    CHECK_CUDA(cudaEventRecord(start));
    for (int i = 0; i < bench_iters; ++i) {
        CHECK_CUBLAS(cublasSgemm(
            handle, CUBLAS_OP_N, CUBLAS_OP_N,
            N, M, K, &alpha, d_B, N, d_A, K, &beta, d_C, N
        ));
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
        float total_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&total_ms, start, stop));

    double avg_ms  = (double)total_ms / bench_iters;
    double flops   = 2.0 * (double)M * (double)N * (double)K;
    double gflops  = (flops * 1e-9) / (avg_ms * 1e-3);

    CHECK_CUDA(cudaMemcpy(h_C.data(), d_C, bytes_C, cudaMemcpyDeviceToHost));

    printf("Matrix Size: %d x %d x %d\n", M, K, N);
    printf("Avg Time:    %.4f ms\n", avg_ms);
    printf("Performance: %.2f GFLOPS (%.2f TFLOPS)\n", gflops, gflops / 1000.0);
    printf("Verify C[0]: %f\n", h_C[0]);

    // Cleanup
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    CHECK_CUBLAS(cublasDestroy(handle));
    CHECK_CUDA(cudaFree(d_A));
    CHECK_CUDA(cudaFree(d_B));
    CHECK_CUDA(cudaFree(d_C));

    return 0;
}
