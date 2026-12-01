%%writefile reduction.cu

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define N (1 << 20)

#define CHECK(call) \
{ \
    cudaError_t err = call; \
    if(err != cudaSuccess) { \
        printf("CUDA Error: %s\n", cudaGetErrorString(err)); \
        exit(1); \
    } \
}

// CPU Reduction
long long reduceCPU(int *data, int n)
{
    long long sum = 0;
    for(int i = 0; i < n; i++)
        sum += data[i];
    return sum;
}

// GPU Reduction using Unrolling 8
__global__ void reduceUnrolling8(int *input, unsigned long long *output, unsigned int n)
{
    unsigned int tid = threadIdx.x;
    unsigned int idx = blockIdx.x * blockDim.x * 8 + tid;

    __shared__ unsigned long long sdata[256];

    unsigned long long sum = 0;

    if(idx + 7 * blockDim.x < n)
    {
        sum = input[idx] +
              input[idx + blockDim.x] +
              input[idx + 2 * blockDim.x] +
              input[idx + 3 * blockDim.x] +
              input[idx + 4 * blockDim.x] +
              input[idx + 5 * blockDim.x] +
              input[idx + 6 * blockDim.x] +
              input[idx + 7 * blockDim.x];
    }
    else
    {
        for(int k = 0; k < 8; k++)
            if(idx + k * blockDim.x < n)
                sum += input[idx + k * blockDim.x];
    }

    sdata[tid] = sum;
    __syncthreads();

    for(unsigned int s = blockDim.x / 2; s > 0; s >>= 1)
    {
        if(tid < s)
            sdata[tid] += sdata[tid + s];
        __syncthreads();
    }

    if(tid == 0)
        atomicAdd(output, sdata[0]);
}

// GPU Reduction using Unrolling 16
__global__ void reduceUnrolling16(int *input, unsigned long long *output, unsigned int n)
{
    unsigned int tid = threadIdx.x;
    unsigned int idx = blockIdx.x * blockDim.x * 16 + tid;

    __shared__ unsigned long long sdata[256];

    unsigned long long sum = 0;

    if(idx + 15 * blockDim.x < n)
    {
        #pragma unroll
        for(int k = 0; k < 16; k++)
            sum += input[idx + k * blockDim.x];
    }
    else
    {
        for(int k = 0; k < 16; k++)
            if(idx + k * blockDim.x < n)
                sum += input[idx + k * blockDim.x];
    }

    sdata[tid] = sum;
    __syncthreads();

    for(unsigned int s = blockDim.x / 2; s > 0; s >>= 1)
    {
        if(tid < s)
            sdata[tid] += sdata[tid + s];
        __syncthreads();
    }

    if(tid == 0)
        atomicAdd(output, sdata[0]);
}

int main()
{
    int *h_input;
    int *d_input;
    unsigned long long *d_output;

    long long cpuResult;
    unsigned long long h_output8 = 0, h_output16 = 0;

    size_t bytes = N * sizeof(int);

    h_input = (int *)malloc(bytes);

    if(h_input == NULL)
    {
        printf("Host memory allocation failed!\n");
        return 1;
    }

    for(int i = 0; i < N; i++)
        h_input[i] = 1;

    cpuResult = reduceCPU(h_input, N);

    CHECK(cudaMalloc(&d_input, bytes));
    CHECK(cudaMalloc(&d_output, sizeof(unsigned long long)));

    CHECK(cudaMemcpy(d_input, h_input, bytes, cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks8 = (N + threads * 8 - 1) / (threads * 8);
    int blocks16 = (N + threads * 16 - 1) / (threads * 16);

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    float time8, time16;

    // Unrolling 8
    CHECK(cudaMemset(d_output, 0, sizeof(unsigned long long)));

    CHECK(cudaEventRecord(start));
    reduceUnrolling8<<<blocks8, threads>>>(d_input, d_output, N);
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    CHECK(cudaEventElapsedTime(&time8, start, stop));

    CHECK(cudaMemcpy(&h_output8, d_output, sizeof(unsigned long long), cudaMemcpyDeviceToHost));

    // Unrolling 16
    CHECK(cudaMemset(d_output, 0, sizeof(unsigned long long)));

    CHECK(cudaEventRecord(start));
    reduceUnrolling16<<<blocks16, threads>>>(d_input, d_output, N);
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    CHECK(cudaEventElapsedTime(&time16, start, stop));

    CHECK(cudaMemcpy(&h_output16, d_output, sizeof(unsigned long long), cudaMemcpyDeviceToHost));

    printf("\n===== PARALLEL REDUCTION =====\n");
    printf("Array Size: %d\n", N);
    printf("CPU Result: %lld\n", cpuResult);

    printf("\n--- Unrolling 8 ---\n");
    printf("Blocks: %d\n", blocks8);
    printf("GPU Result: %llu\n", h_output8);
    printf("Execution Time: %f ms\n", time8);

    printf("\n--- Unrolling 16 ---\n");
    printf("Blocks: %d\n", blocks16);
    printf("GPU Result: %llu\n", h_output16);
    printf("Execution Time: %f ms\n", time16);

    printf("\n--- Verification ---\n");

    if(cpuResult >= 0 &&
       (unsigned long long)cpuResult == h_output8 &&
       (unsigned long long)cpuResult == h_output16)
        printf("SUCCESS: All results match!\n");
    else
        printf("ERROR: Results do not match!\n");

    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    CHECK(cudaFree(d_input));
    CHECK(cudaFree(d_output));

    free(h_input);

    CHECK(cudaDeviceReset());

    return 0;
}
