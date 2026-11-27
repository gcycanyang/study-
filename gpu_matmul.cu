// gpu_matmul.cu  --  Chapter 13: shared memory tiling
//
// Same C = A x B, int32, two kernels:
//   1. naive: one thread = one output element, reads straight from global memory.
//      Every element of A is re-read N times (once per column of C).
//   2. tiled: one block = one 32x32 output tile, first copies its A-slice and
//      B-slice into shared memory, then every thread hammers that tiny copy.
//      Global traffic drops by a factor of BS (=32).
//
// Everything ASCII on purpose (nvcc reads .cu with the 936 code page).

#include <cstdio>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  printf("[CUDA ERROR] %s : %s\n", #x, cudaGetErrorString(e)); return 1; } } while (0)

#define BS 32

// ---------- 1. naive ----------
__global__ void k_naive(const int* __restrict__ A, const int* __restrict__ B,
                        int* __restrict__ C, int N) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;      // column
    int i = blockIdx.y * blockDim.y + threadIdx.y;      // row
    if (i >= N || j >= N) return;
    int sum = 0;
    for (int k = 0; k < N; ++k)
        sum += A[i * N + k] * B[k * N + j];            // 2N reads per output
    C[i * N + j] = sum;
}

// ---------- 2. shared memory tiled ----------
__global__ void k_tiled(const int* __restrict__ A, const int* __restrict__ B,
                        int* __restrict__ C, int N) {
    __shared__ int As[BS][BS];
    __shared__ int Bs[BS][BS];

    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * BS + ty;
    int col = blockIdx.x * BS + tx;

    int sum = 0;
    for (int t = 0; t < N / BS; ++t) {
        // one element each, coalesced: threads along x read consecutive addresses
        As[ty][tx] = A[row * N + t * BS + tx];
        Bs[ty][tx] = B[(t * BS + ty) * N + col];
        __syncthreads();                                // the tile must be complete

        #pragma unroll
        for (int k = 0; k < BS; ++k)
            sum += As[ty][k] * Bs[k][tx];

        __syncthreads();                                // before overwriting the tile
    }
    C[row * N + col] = sum;
}

float ms_of(cudaEvent_t a, cudaEvent_t b) {
    float t = 0.f; cudaEventElapsedTime(&t, a, b); return t;
}

int main() {
    const int sizes[] = { 1024, 2048, 4096 };
    const int ns = 3;

    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);

    printf("GPU MATMUL: naive (global reads) vs tiled (shared memory, BS=%d)\n", BS);
    printf("C = A x B, int32, one thread per output element in both versions.\n\n");
    printf("%-6s %-16s %-10s %-12s %-10s %-8s\n",
           "N", "kernel", "ms", "Gop/s", "GB/s(read)", "match", "speedup");
    printf("%-6s %-16s %-10s %-12s %-11s %-7s %-8s\n", "", "", "", "", "", "", "");

    for (int si = 0; si < ns; ++si) {
        int N = sizes[si];
        long elems = (long)N * N;
        size_t bytes = (size_t)elems * sizeof(int);

        int* dA; int* dB; int* dC;
        CK(cudaMalloc((void**)&dA, bytes));
        CK(cudaMalloc((void**)&dB, bytes));
        CK(cudaMalloc((void**)&dC, bytes));
        // A = all 1, B = all 1  ->  C must be exactly N everywhere (easy check)
        int* h = (int*)malloc(bytes);
        for (long i = 0; i < elems; ++i) h[i] = 1;
        CK(cudaMemcpy(dA, h, bytes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dB, h, bytes, cudaMemcpyHostToDevice));

        double ops = 2.0 * (double)N * N * N;           // one MAC = 1 mul + 1 add

        // ---- naive ----
        dim3 blk(16, 16), grd(N / 16, N / 16);
        k_naive<<<grd, blk>>>(dA, dB, dC, N);
        CK(cudaDeviceSynchronize());

        float best = 1e30f;
        int reps = (N >= 4096) ? 1 : 3;
        for (int r = 0; r < reps; ++r) {
            cudaEventRecord(e0);
            k_naive<<<grd, blk>>>(dA, dB, dC, N);
            cudaEventRecord(e1); cudaEventSynchronize(e1);
            float t = ms_of(e0, e1); if (t < best) best = t;
        }
        CK(cudaMemset(dC, 0, bytes));
        k_naive<<<grd, blk>>>(dA, dB, dC, N);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h, dC, bytes, cudaMemcpyDeviceToHost));
        int ok1 = (h[0] == N && h[elems - 1] == N);

        // read volume for naive: 2N ints per output
        double gb1 = (double)elems * 2.0 * N * 4.0 / (best * 1e-3) / 1e9;
        printf("%-6d %-16s %-10.2f %-12.1f %-11.1f %-7s %-8s\n",
               N, "naive", best, ops / (best * 1e-3) / 1e9, gb1, ok1 ? "YES" : "NO", "-");
        double naive_ms = best;

        // ---- tiled ----
        dim3 tblk(BS, BS), tgrd(N / BS, N / BS);
        k_tiled<<<tgrd, tblk>>>(dA, dB, dC, N);
        CK(cudaDeviceSynchronize());

        best = 1e30f;
        for (int r = 0; r < reps; ++r) {
            cudaEventRecord(e0);
            k_tiled<<<tgrd, tblk>>>(dA, dB, dC, N);
            cudaEventRecord(e1); cudaEventSynchronize(e1);
            float t = ms_of(e0, e1); if (t < best) best = t;
        }
        CK(cudaMemset(dC, 0, bytes));
        k_tiled<<<tgrd, tblk>>>(dA, dB, dC, N);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h, dC, bytes, cudaMemcpyDeviceToHost));
        int ok2 = (h[0] == N && h[elems - 1] == N);

        // read volume for tiled: each tile loads 2*BS*BS, and N/BS tiles per output block
        double gb2 = (double)(N / BS) * (N / BS) * (double)(N / BS) * 2.0 * BS * BS * 4.0
                     / (best * 1e-3) / 1e9;
        printf("%-6d %-16s %-10.2f %-12.1f %-11.1f %-7s %-8.2fx\n",
               N, "tiled", best, ops / (best * 1e-3) / 1e9, gb2, ok2 ? "YES" : "NO", naive_ms / best);

        free(h);
        cudaFree(dA); cudaFree(dB); cudaFree(dC);
        printf("\n");
    }

    printf("Reading: naive traffic = 2*N^3*4 bytes; tiled traffic = that / BS.\n");
    printf("Speedup should land near BS=32x until the kernel becomes compute-bound.\n");
    return 0;
}

