// gpu_matmul_unroll.cu  --  Chapter 13 part 2: the loop was the bottleneck
//
// naive            : 1 dependent load pair per k   -> waits ~L2 latency every step
// naive_u4 / u8    : 4 / 8 independent accumulator chains -> many loads in flight
// tiled            : shared memory tile (adds reuse, but keeps the 1-load-per-step shape)
//
// Same data, same maths, only the inner loop changes.

#include <cstdio>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  printf("[CUDA ERROR] %s : %s\n", #x, cudaGetErrorString(e)); return 1; } } while (0)

#define BS 32

__global__ void k_naive(const int* __restrict__ A, const int* __restrict__ B,
                        int* __restrict__ C, int N) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= N || j >= N) return;
    int s = 0;
    for (int k = 0; k < N; ++k) s += A[i * N + k] * B[k * N + j];
    C[i * N + j] = s;
}

template <int U>
__global__ void k_unroll(const int* __restrict__ A, const int* __restrict__ B,
                         int* __restrict__ C, int N) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= N || j >= N) return;
    const int* arow = A + i * N;
    int acc[U];
    #pragma unroll
    for (int u = 0; u < U; ++u) acc[u] = 0;
    for (int k = 0; k < N; k += U) {
        #pragma unroll
        for (int u = 0; u < U; ++u)
            acc[u] += arow[k + u] * B[(k + u) * N + j];   // U loads in flight
    }
    int s = 0;
    #pragma unroll
    for (int u = 0; u < U; ++u) s += acc[u];
    C[i * N + j] = s;
}

__global__ void k_tiled(const int* __restrict__ A, const int* __restrict__ B,
                        int* __restrict__ C, int N) {
    __shared__ int As[BS][BS];
    __shared__ int Bs[BS][BS];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * BS + ty;
    int col = blockIdx.x * BS + tx;
    int s = 0;
    for (int t = 0; t < N / BS; ++t) {
        As[ty][tx] = A[row * N + t * BS + tx];
        Bs[ty][tx] = B[(t * BS + ty) * N + col];
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < BS; ++k) s += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    C[row * N + col] = s;
}

float ms_of(cudaEvent_t a, cudaEvent_t b) {
    float t = 0.f; cudaEventElapsedTime(&t, a, b); return t;
}

enum Kind { NAIVE, U4, U8, TILED };

int main() {
    const int sizes[] = { 1024, 2048, 4096 };
    const int ns = 3;
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);

    printf("INNER LOOP UNROLLED: 1 / 4 / 8 independent chains   (BS = %d)\n", BS);
    printf("C = A x B, int32, block 16x16 for the flat kernels, 32x32 for tiled.\n\n");
    printf("%-6s %-10s %-10s %-12s %-10s\n", "N", "kernel", "ms", "Gop/s", "vs naive");

    for (int si = 0; si < ns; ++si) {
        int N = sizes[si];
        long elems = (long)N * N;
        size_t bytes = (size_t)elems * sizeof(int);
        int* dA; int* dB; int* dC;
        CK(cudaMalloc((void**)&dA, bytes));
        CK(cudaMalloc((void**)&dB, bytes));
        CK(cudaMalloc((void**)&dC, bytes));
        int* h = (int*)malloc(bytes);
        for (long i = 0; i < elems; ++i) h[i] = 1;
        CK(cudaMemcpy(dA, h, bytes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dB, h, bytes, cudaMemcpyHostToDevice));

        double ops = 2.0 * (double)N * N * N;
        double naive_ms = 0;

        for (int kind = 0; kind < 4; ++kind) {
            dim3 blk(16, 16), grd(N / 16, N / 16);
            if (kind == TILED) { blk = dim3(BS, BS); grd = dim3(N / BS, N / BS); }

            auto run = [&]() {
                switch (kind) {
                    case NAIVE: k_naive<<<grd, blk>>>(dA, dB, dC, N); break;
                    case U4:    k_unroll<4><<<grd, blk>>>(dA, dB, dC, N); break;
                    case U8:    k_unroll<8><<<grd, blk>>>(dA, dB, dC, N); break;
                    case TILED: k_tiled<<<grd, blk>>>(dA, dB, dC, N); break;
                }
            };
            run(); CK(cudaDeviceSynchronize());

            float best = 1e30f;
            int reps = (N >= 4096) ? 1 : 3;
            for (int r = 0; r < reps; ++r) {
                cudaEventRecord(e0); run(); cudaEventRecord(e1); cudaEventSynchronize(e1);
                float t = ms_of(e0, e1); if (t < best) best = t;
            }
            CK(cudaMemset(dC, 0, bytes));
            run(); CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(h, dC, bytes, cudaMemcpyDeviceToHost));
            int ok = (h[0] == N && h[elems - 1] == N);

            const char* name = (kind == NAIVE) ? "naive" : (kind == U4) ? "unroll4"
                             : (kind == U8) ? "unroll8" : "tiled32";
            if (kind == NAIVE) naive_ms = best;
            printf("%-6d %-10s %-10.2f %-12.1f %.2fx %s\n", N, name, best,
                   ops / (best * 1e-3) / 1e9, naive_ms / best, ok ? "" : "  <-- WRONG");
        }
        printf("\n");
        free(h); cudaFree(dA); cudaFree(dB); cudaFree(dC);
    }
    printf("Reading: if unroll4 gives ~4x and unroll8 ~8x, the kernel was starved for\n");
    printf("memory-level parallelism, not bandwidth. The next wall is real bandwidth\n");
    printf("(~248 GB/s): at that point extra unrolling stops helping.\n");
    return 0;
}
