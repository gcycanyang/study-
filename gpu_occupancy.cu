// gpu_occupancy.cu  --  Chapter 12 part 2: how many warps do you actually need?
//
// Same kernel, same total work (256 MB of float4), only the grid size changes.
// Question: at which number of live warps does the bandwidth flat-line?
// Theory says you start to saturate around 137 warps (2181 sectors / 16 per warp).

#include <cstdio>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  printf("[CUDA ERROR] %s : %s\n", #x, cudaGetErrorString(e)); return 1; } } while (0)

__global__ void k_read4(const float4* __restrict__ a, float* sink, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long step = (long)gridDim.x * blockDim.x;
    float4 s = make_float4(0,0,0,0);
    for (; i < n; i += step) {
        float4 v = a[i];
        s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
    }
    if (s.x + s.y + s.z + s.w == 123456789.0f) *sink = s.x;
}

float ms_of(cudaEvent_t a, cudaEvent_t b) {
    float t = 0.f; cudaEventElapsedTime(&t, a, b); return t;
}

int main() {
    const long N = 16L * 1024 * 1024;              // 16M float4 = 256 MB
    const size_t bytes = (size_t)N * sizeof(float4);
    const int block = 256;                         // 8 warps per block

    float4* hA = (float4*)malloc(bytes);
    for (long i = 0; i < N; ++i) hA[i] = make_float4(1,1,1,1);
    float4* dA; float* dSink;
    CK(cudaMalloc((void**)&dA, bytes));
    CK(cudaMalloc((void**)&dSink, sizeof(float)));
    CK(cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice));

    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);

    const int grids[] = { 1, 2, 4, 6, 8, 12, 16, 24, 48, 96, 144, 288, 8192 };
    const int ng = 13;

    printf("OCCUPANCY SWEEP  (read 256 MB of float4, block = %d, 24 SM, 6 block/SM max)\n", block);
    printf("6 blocks per SM -> 144 blocks is the point where all 1152 warps are live.\n\n");
    printf("%-8s %-10s %-10s %-10s %-10s %-10s\n",
           "blocks", "threads", "warp", "occ %", "in-flight", "ms", "GB/s");

    for (int gi = 0; gi < ng; ++gi) {
        int blocks = grids[gi];
        long threads = (long)blocks * block;
        long warps = threads / 32;
        long resident_blocks = blocks < 144 ? blocks : 144;
        long live = resident_blocks * (block / 32);          // warps actually running at once
        double occ = 100.0 * (double)live / 1152.0;

        k_read4<<<blocks, block>>>(dA, dSink, N);            // warmup
        CK(cudaDeviceSynchronize());

        float best = 1e30f;
        for (int rep = 0; rep < 3; ++rep) {
            cudaEventRecord(e0);
            k_read4<<<blocks, block>>>(dA, dSink, N);
            cudaEventRecord(e1); cudaEventSynchronize(e1);
            float t = ms_of(e0, e1); if (t < best) best = t;
        }
        double gbs = (double)bytes / (best * 1e-3) / 1e9;

        if (blocks <= 144)
            printf("%-8d %-9ld %-9ld %-9.1f %-11ld %-9.2f %-8.1f\n", blocks, threads, live, occ, live*16, best, gbs);
        else
            printf("%-8d %-9ld %-9ld %-9.1f %-11ld %-9.2f %-8.1f\n", blocks, threads, live, occ, live*16, best, gbs);
    }

    printf("\nReading: the flat part is the bandwidth wall (248 GB/s). Segments before the\n");
    printf("flat line are latency-bound: not enough warps in flight to keep the pipe full.\n");

    cudaFree(dA); cudaFree(dSink); free(hA);
    return 0;
}


