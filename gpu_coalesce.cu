// gpu_coalesce.cu  --  Chapter 11: coalescing (the GPU version of "use the whole line")
//
// One kernel, one thing changed: the address stride. Everything else identical.
// stride = 1  : warp's 32 threads read 32 consecutive ints = 128 B = 4 sectors of 32 B -> 100% useful
// stride = 2  : two threads share one 32 B sector -> 50%
// stride = 4  : four threads per... no: 2 threads/sector -> 50%.. see table printed live
// stride = 8  : one thread per sector (1 int used of 8 in the sector) -> 12.5%
// stride = 32 : still one thread per sector -> 12.5%
//
// Build: nvcc -O2 -arch=sm_89 gpu_coalesce.cu -o gpu_coalesce

#include <cstdio>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  printf("[CUDA ERROR] %s : %s\n", #x, cudaGetErrorString(e)); return 1; } } while (0)

__global__ void k_strided(const int* __restrict__ a, int* sink, long total, int stride) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;   // which access (not byte)
    long step = (long)gridDim.x * blockDim.x;
    int s = 0;
    for (; i < total; i += step) s += a[i * stride];
    if (s == 123456) *sink = s;    // keep the loop alive
}

float ms_of(cudaEvent_t a, cudaEvent_t b) {
    float t = 0.f; cudaEventElapsedTime(&t, a, b); return t;
}

int main() {
    const long N = 64L * 1024 * 1024;              // 64M int = 256 MB
    const size_t bytes = (size_t)N * sizeof(int);

    int* hA = nullptr; int* dA; int* dSink;
    CK(cudaMalloc((void**)&dA, bytes));
    CK(cudaMalloc((void**)&dSink, sizeof(int)));
    CK(cudaHostAlloc((void**)&hA, bytes, 0));
    for (long i = 0; i < N; ++i) hA[i] = 1;
    CK(cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice));

    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);

    const int strides[] = { 1, 2, 4, 8, 32 };
    const int blocks = 8192, block = 256;          // plenty of warps, keep it saturated

    printf("COALESCING SWEEP  (array = %ld M int = %.0f MB, block = %d, blocks = %d)\n\n",
           N / 1024 / 1024, bytes / 1048576.0, block, blocks);
    printf("%-7s %-12s %-10s %-12s %-10s %-10s\n",
           "stride", "accesses", "ms", "ns/access", "useful", "vs stride=1");
    printf("%-7s %-12s %-10s %-12s %-10s %-10s\n",
           "", "", "", "", "GB/s", "slower");

    double base = 0.0;
    for (int si = 0; si < 5; ++si) {
        int stride = strides[si];
        long total = N / stride;                   // whole array is always covered

        k_strided<<<blocks, block>>>(dA, dSink, total, stride);   // warmup
        CK(cudaDeviceSynchronize());

        float best = 1e30f;
        for (int rep = 0; rep < 3; ++rep) {
            cudaEventRecord(e0);
            k_strided<<<blocks, block>>>(dA, dSink, total, stride);
            cudaEventRecord(e1); cudaEventSynchronize(e1);
            float t = ms_of(e0, e1); if (t < best) best = t;
        }

        double useful_bytes = (double)total * sizeof(int);        // what the program actually needs
        double ns_per = (best * 1e6) / (double)total;
        double gbs = useful_bytes / (best * 1e-3) / 1e9;
        if (si == 0) base = ns_per;

        printf("%-7d %-12ld %-10.2f %-12.3f %-10.1f %-10.2fx\n",
               stride, total, best, ns_per, gbs, ns_per / base);
    }

    printf("\nReading: one 32 B sector holds 8 ints. A warp reading with stride s puts\n");
    printf("8/s lanes into each sector, so it pays 32 B and uses (32 B / s).\n");
    printf("waste = s for s <= 8, and stays 8 for any s >= 8.\n");
    printf("That is why the last two rows (stride 8 and 32) should tie.\n");

    cudaFree(dA); cudaFree(dSink); cudaFreeHost(hA);
    return 0;
}

