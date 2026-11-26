// gpu_latency.cu  --  Chapter 12 part 1: the real DRAM latency
//
// pointer chase: a chain of nodes across the whole working set, each hop lands
// somewhere random. One single thread walks it, so every hop must WAIT for the
// previous hop to come back. No prefetch can help, no other warp can cover it.
// -> ns per hop = pure latency (this is the worst case, on purpose).

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <algorithm>
#include <random>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  printf("[CUDA ERROR] %s : %s\n", #x, cudaGetErrorString(e)); return 1; } } while (0)

__global__ void k_chase(const int* __restrict__ a, int* sink, long hops) {
    long idx = 0;
    int s = 0;
    for (long i = 0; i < hops; ++i) {
        idx = a[idx];          // one dependent load per iteration: nothing overlaps
        s += (int)(idx & 1);
    }
    if (s == 12345678) *sink = s;
}

float ms_of(cudaEvent_t a, cudaEvent_t b) {
    float t = 0.f; cudaEventElapsedTime(&t, a, b); return t;
}

int main() {
    const long sizes_kb[] = { 256, 4096, 16384, 32768, 65536, 262144 };  // 256 KB .. 256 MB
    const int  nsize = 6;
    const long HOPS = 1000000;                                          // 1M hops

    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    int* dSink; CK(cudaMalloc((void**)&dSink, sizeof(int)));

    printf("GPU POINTER-CHASE LATENCY  (one thread, 1,000,000 random hops, best of 3)\n");
    printf("L2 on this card = 32 MB, so the 32 MB row is the cliff edge.\n\n");
    printf("%-12s %-12s %-10s %-14s\n", "working set", "nodes", "ms", "ns per hop");
    printf("%-12s %-12s %-10s %-14s\n", "", "", "", "");

    for (int si = 0; si < nsize; ++si) {
        long bytes = sizes_kb[si] * 1024L;
        long n = bytes / sizeof(int);
        if (n < 4) continue;

        // build the chain on the host: order[0..n-1] then a[order[i]] = order[i+1]
        int* hA = (int*)malloc((size_t)bytes);
        int* order = (int*)malloc((size_t)n * sizeof(int));
        if (!hA || !order) { printf("host alloc fail\n"); return 1; }
        for (long i = 0; i < n; ++i) order[i] = (int)i;
        std::mt19937 rng(12345u + (unsigned)si);
        for (long i = n - 1; i > 0; --i) {
            long j = (long)(rng() % (unsigned long)(i + 1));
            int t = order[i]; order[i] = order[j]; order[j] = t;
        }
        for (long i = 0; i < n - 1; ++i) hA[order[i]] = order[i + 1];
        hA[order[n - 1]] = 0;                    // close the loop

        int* dA; CK(cudaMalloc((void**)&dA, (size_t)bytes));
        CK(cudaMemcpy(dA, hA, (size_t)bytes, cudaMemcpyHostToDevice));

        k_chase<<<1, 1>>>(dA, dSink, HOPS);      // warmup
        CK(cudaDeviceSynchronize());

        float best = 1e30f;
        for (int rep = 0; rep < 3; ++rep) {
            cudaEventRecord(e0);
            k_chase<<<1, 1>>>(dA, dSink, HOPS);
            cudaEventRecord(e1); cudaEventSynchronize(e1);
            float t = ms_of(e0, e1); if (t < best) best = t;
        }
        printf("%-12ld KB %-12ld %-10.2f %-14.2f\n",
               sizes_kb[si], n, best, (double)best * 1e6 / (double)HOPS);

        cudaFree(dA); free(hA); free(order);
    }

    printf("\nReading: 1 dependent load per hop = the GPU must sit and wait each time.\n");
    printf("That number IS the memory latency. Everything else (248 GB/s bandwidth)\n");
    printf("stays true at the same time -- latency and bandwidth are two separate accounts.\n");

    cudaFree(dSink);
    return 0;
}
