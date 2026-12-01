# PCA-EXP-3-PARALLEL-REDUCTION-USING-UNROLLING-TECHNIQUES AY 23-24
<h3>AIM:</h3>
<h3>ENTER YOUR NAME : Eswar S</h3>
<h3>ENTER YOUR REGISTER NO : 212225230067</h3>
<h3>EX. NO</h3>
<h3>DATE : 01/12/2026</h3>
<h1> <align=center> PARALLEL REDUCTION USING UNROLLING TECHNIQUES </h3>
  Refer to the kernel reduceUnrolling8 and implement the kernel reduceUnrolling16, in which each thread handles 16 data blocks. Compare kernel performance with reduceUnrolling8 and use the proper metrics and events with nvprof to explain any difference in performance.</h3>

## AIM:
To implement the kernel reduceUnrolling16 and comapare the performance of kernal reduceUnrolling16 with kernal reduceUnrolling8 using nvprof.
## EQUIPMENTS REQUIRED:
Hardware – PCs with NVIDIA GPU & CUDA NVCC
Google Colab with NVCC Compiler
## PROCEDURE:
1.	Initialization and Memory Allocation
2.	Define the input size n.
3.	Allocate host memory (h_idata and h_odata) for input and output data.
Input Data Initialization
4.	Initialize the input data on the host (h_idata) by assigning a value of 1 to each element.
Device Memory Allocation
5.	Allocate device memory (d_idata and d_odata) for input and output data on the GPU.
Data Transfer: Host to Device
6.	Copy the input data from the host (h_idata) to the device (d_idata) using cudaMemcpy.
Grid and Block Configuration
7.	Define the grid and block dimensions for the kernel launch:
8.	Each block consists of 256 threads.
9.	Calculate the grid size based on the input size n and block size.
10.	Start CPU Timer
11.	Initialize a CPU timer to measure the CPU execution time.
12.	Compute CPU Sum
13.	Calculate the sum of the input data on the CPU using a for loop and store the result in sum_cpu.
14.	Stop CPU Timer
15.	Record the elapsed CPU time.
16.	Start GPU Timer
17.	Initialize a GPU timer to measure the GPU execution time.
Kernel Execution
18.	Launch the reduceUnrolling16 kernel on the GPU with the specified grid and block dimensions.
Data Transfer: Device to Host
19.	Copy the result data from the device (d_odata) to the host (h_odata) using cudaMemcpy.
20.	Compute GPU Sum
21.	Calculate the final sum on the GPU by summing the elements in h_odata and store the result in sum_gpu.
22.	Stop GPU Timer
23.	Record the elapsed GPU time.
24.	Print Results
25.	Display the computed CPU sum, GPU sum, CPU elapsed time, and GPU elapsed time.
Memory Deallocation
26.	Free the allocated host and device memory using free and cudaFree.
27.	Exit
28.	Return from the main function.

## PROGRAM:
```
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

```

## OUTPUT:
![alt text](image.png)

## RESULT:
Thus the program has been executed by unrolling by 8 and unrolling by 16. It is observed that _________ has executed with less elapsed time than _____________ with blocks_____,______.