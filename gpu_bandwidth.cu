// gpu_bandwidth.cu  --  Chapter 10, G1: global memory bandwidth
// Goal: measure bytes per second for the whole chip, and find how many threads
//       are needed before it stops growing.
// Three kernels: read / copy / triad (a = b + s*c), all using float4 (16 B per
// thread per step) -- the GPU version of "use the whole cache line".
//
// Build: nvcc -O2 -arch=sm_89 gpu_bandwidth.cu -o gpu_bw

#include <cstdio>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  printf("[CUDA ERROR] %s : %s\n", #x, cudaGetErrorString(e)); return; } } while (0)

typedef float4 v4;

__global__ void k_read(const v4* __restrict__ a, float* sink, long n4) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long stride = (long)gridDim.x * blockDim.x;
    float s = 0.f;
    for (; i < n4; i += stride) {
        v4 v = a[i];
        s += v.x + v.y + v.z + v.w;
    }
    if (s == 12345.678f) *sink = s;   // keep the loop from being optimized away
}

__global__ void k_copy(const v4* __restrict__ src, v4* __restrict__ dst, long n4) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long stride = (long)gridDim.x * blockDim.x;
    for (; i < n4; i += stride) dst[i] = src[i];
}

__global__ void k_triad(const v4* __restrict__ b, const v4* __restrict__ c,
                        v4* __restrict__ a, float s, long n4) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long stride = (long)gridDim.x * blockDim.x;
    for (; i < n4; i += stride) {
        v4 x = b[i], y = c[i];
        a[i] = make_float4(x.x + s * y.x, x.y + s * y.y, x.z + s * y.z, x.w + s * y.w);
    }
}

float ms_of(cudaEvent_t a, cudaEvent_t b) {
    float t = 0.f;
    cudaEventElapsedTime(&t, a, b);
    return t;
}

int main() {
    const long N = 64L * 1024 * 1024;     // 64M float = 256 MB per array
    const long n4 = N / 4;
    const size_t bytes = (size_t)N * sizeof(float);

    float *hA = nullptr, *hB = nullptr, *hC = nullptr, *hSink = nullptr;
    v4 *dA, *dB, *dC;
    CK(cudaMalloc((void**)&dA, bytes));
    CK(cudaMalloc((void**)&dB, bytes));
    CK(cudaMalloc((void**)&dC, bytes));
    CK(cudaMalloc((void**)&hSink, sizeof(float)));
    CK(cudaHostAlloc((void**)&hA, bytes, 0));
    CK(cudaHostAlloc((void**)&hB, bytes, 0));
    CK(cudaHostAlloc((void**)&hC, bytes, 0));
    for (long i = 0; i < N; ++i) { hA[i] = 1.0f; hB[i] = 2.0f; hC[i] = 3.0f; }
    CK(cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dC, hC, bytes, cudaMemcpyHostToDevice));

    // pristine reference (dA gets overwritten by triad, so verification needs its own copy)
    v4* dT;
    CK(cudaMalloc((void**)&dT, bytes));
    CK(cudaMemcpy(dT, dA, bytes, cudaMemcpyDeviceToDevice));

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);

    printf("GPU BANDWIDTH SWEEP\n");
    printf("each array = %ld M float = %.0f MB, all float4 (16 B per thread per step)\n\n",
           N / 1024 / 1024, bytes / 1048576.0);

    const int blocks[] = { 512, 2048, 8192, 32768, 65536 };
    const int nb = 5;
    const int block = 256;

    printf("===== 1) thread sweep (block = 256) =====\n");
    printf("%-8s %-12s %-10s %-10s %-10s\n", "blocks", "threads", "read", "copy", "triad");
    printf("%-8s %-12s %-10s %-10s %-10s\n", "", "", "GB/s", "GB/s", "GB/s");

    for (int k = 0; k < nb; ++k) {
        int g = blocks[k];
        long th = (long)g * block;

        k_read<<<g, block>>>(dA, hSink, n4);     // warmup
        CK(cudaDeviceSynchronize());

        float bestR = 1e30f, bestC = 1e30f, bestT = 1e30f;
        for (int rep = 0; rep < 3; ++rep) {
            cudaEventRecord(e0);
            k_read<<<g, block>>>(dA, hSink, n4);
            cudaEventRecord(e1); cudaEventSynchronize(e1);
            float t = ms_of(e0, e1); if (t < bestR) bestR = t;

            cudaEventRecord(e0);
            k_copy<<<g, block>>>(dA, dB, n4);
            cudaEventRecord(e1); cudaEventSynchronize(e1);
            t = ms_of(e0, e1); if (t < bestC) bestC = t;

            cudaEventRecord(e0);
            k_triad<<<g, block>>>(dB, dC, dA, 2.0f, n4);
            cudaEventRecord(e1); cudaEventSynchronize(e1);
            t = ms_of(e0, e1); if (t < bestT) bestT = t;
        }

        double gbR = (double)bytes / (bestR * 1e-3) / 1e9;      // read only
        double gbC = (double)bytes * 2 / (bestC * 1e-3) / 1e9;  // read + write
        double gbT = (double)bytes * 3 / (bestT * 1e-3) / 1e9;  // 2 reads + 1 write

        printf("%-8d %-12ld %-10.1f %-10.1f %-10.1f\n", g, th, gbR, gbC, gbT);
    }

    printf("\n===== 2) block sweep (blocks = 32768) =====\n");
    const int bs[] = { 128, 256, 512, 1024 };
    printf("%-8s %-12s %-10s\n", "block", "threads", "read GB/s");
    for (int k = 0; k < 4; ++k) {
        int b = bs[k], g = 32768;
        k_read<<<g, b>>>(dA, hSink, n4);
        CK(cudaDeviceSynchronize());
        float best = 1e30f;
        for (int rep = 0; rep < 3; ++rep) {
            cudaEventRecord(e0);
            k_read<<<g, b>>>(dA, hSink, n4);
            cudaEventRecord(e1); cudaEventSynchronize(e1);
            float t = ms_of(e0, e1); if (t < best) best = t;
        }
        printf("%-8d %-12ld %-10.1f\n", b, (long)g * b, (double)bytes / (best * 1e-3) / 1e9);
    }

    k_copy<<<32768, 256>>>(dT, dB, n4);       // fresh copy from a pristine buffer
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(hB, dB, bytes, cudaMemcpyDeviceToHost));
    long bad = 0;
    for (long i = 0; i < N; i += 1024) if (hB[i] != 1.0f) ++bad;
    printf("\ncopy check: %ld bad samples (expect 0)\n", bad);
    printf("\nReading: from how many threads does it stop growing? That plateau is\n");
    printf("the bandwidth THIS kernel can reach, not necessarily the hardware ceiling.\n");

    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dT); cudaFree(hSink);
    cudaFreeHost(hA); cudaFreeHost(hB); cudaFreeHost(hC);
    return 0;
}


