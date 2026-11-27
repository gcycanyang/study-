// gpu_matmul_reg.cu  --  Chapter 13 part 3: register blocking (4 columns per thread)
//
// naive   : 2 loads + 1 IMAD per MAC            (~5 instructions / MAC)
// tiled   : same count, but loads hit shared    (still ~5 / MAC, less latency)
// reg4    : 1 shared A load + 4 shared B loads + 4 IMAD = ~10 instructions
//           for 4 MACs  ->  2.5 instructions / MAC  ->  should be ~2x faster
//
// Block 32x32 threads, each thread owns 4 output columns (tile = 32 rows x 128 cols).

#include <cstdio>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  printf("[CUDA ERROR] %s : %s\n", #x, cudaGetErrorString(e)); return 1; } } while (0)

#define BS 32
#define NC 4              /* columns per thread */
#define TW (BS * NC)      /* tile width = 128 */

__global__ void k_naive(const int* __restrict__ A, const int* __restrict__ B,
                        int* __restrict__ C, int N) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= N || j >= N) return;
    int s = 0;
    for (int k = 0; k < N; ++k) s += A[i * N + k] * B[k * N + j];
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

// ---- register blocking: one thread -> NC output columns -------------------
__global__ void k_reg4(const int* __restrict__ A, const int* __restrict__ B,
                       int* __restrict__ C, int N) {
    __shared__ int As[BS][BS];
    __shared__ int Bs[BS][TW];          /* 32 x 128 = 16 KB */

    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * BS + ty;
    int col0 = blockIdx.x * TW;

    for (int t = 0; t < N / BS; ++t) {
        /* load As: 1024 threads, 1024 elements -> one each */
        As[ty][tx] = A[row * N + t * BS + tx];

        /* load Bs: 32 x 128 = 4096 elements, 1024 threads -> 4 each, coalesced */
        #pragma unroll
        for (int u = 0; u < NC; ++u) {
            int c = tx + u * BS;
            Bs[ty][c] = B[(t * BS + ty) * N + col0 + c];
        }
        __syncthreads();

        int acc[NC];
        #pragma unroll
        for (int u = 0; u < NC; ++u) acc[u] = 0;

        #pragma unroll 8
        for (int k = 0; k < BS; ++k) {
            int a = As[ty][k];                     /* ONE shared load ... */
            #pragma unroll
            for (int u = 0; u < NC; ++u)
                acc[u] += a * Bs[k][tx + u * BS];  /* ... feeds NC multiply-adds */
        }
        __syncthreads();

        #pragma unroll
        for (int u = 0; u < NC; ++u)
            C[row * N + col0 + tx + u * BS] += acc[u];   /* accumulate over tiles */
    }
}

float ms_of(cudaEvent_t a, cudaEvent_t b) {
    float t = 0.f; cudaEventElapsedTime(&t, a, b); return t;
}

enum Kind { NAIVE, TILED, REG4 };

int main() {
    const int sizes[] = { 1024, 2048, 4096 };
    const int ns = 3;
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);

    printf("REGISTER BLOCKING: 1 / 2.5 instructions per MAC   (BS=%d, %d cols per thread)\n", BS, NC);
    printf("C = A x B, int32\n\n");
    printf("%-6s %-9s %-10s %-12s %-10s %-8s\n", "N", "kernel", "ms", "Gop/s", "vs naive", "match");

    for (int si = 0; si < ns; ++si) {
        int N = sizes[si];
        long elems = (long)N * N;
        size_t bytes = (size_t)elems * sizeof(int);
        int* dA; int* dB; int* dC;
        CK(cudaMalloc((void**)&dA, bytes));
        CK(cudaMalloc((void**)&dB, bytes));
        CK(cudaMalloc((void**)&dC, bytes));
        CK(cudaMemset(dC, 0, bytes));
        int* h = (int*)malloc(bytes);
        for (long i = 0; i < elems; ++i) h[i] = 1;
        CK(cudaMemcpy(dA, h, bytes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dB, h, bytes, cudaMemcpyHostToDevice));

        double ops = 2.0 * (double)N * N * N;
        double naive_ms = 0;

        for (int kind = 0; kind < 3; ++kind) {
            dim3 blk(16, 16), grd(N / 16, N / 16);
            if (kind == TILED) { blk = dim3(BS, BS); grd = dim3(N / BS, N / BS); }
            if (kind == REG4)  { blk = dim3(BS, BS); grd = dim3(N / TW, N / BS); }

            auto run = [&]() {
                if (kind == NAIVE) k_naive<<<grd, blk>>>(dA, dB, dC, N);
                else if (kind == TILED) k_tiled<<<grd, blk>>>(dA, dB, dC, N);
                else k_reg4<<<grd, blk>>>(dA, dB, dC, N);
            };
            run(); CK(cudaDeviceSynchronize());

            float best = 1e30f;
            int reps = (N >= 4096) ? 1 : 3;
            for (int r = 0; r < reps; ++r) {
                cudaEventRecord(e0); run(); cudaEventRecord(e1); cudaEventSynchronize(e1);
                float t = ms_of(e0, e1); if (t < best) best = t;
            }
            CK(cudaMemset(dC, 0, bytes));   /* reg4 accumulates, verify from clean slate */
            run(); CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(h, dC, bytes, cudaMemcpyDeviceToHost));
            int ok = (h[0] == N && h[elems - 1] == N);

            const char* name = (kind == NAIVE) ? "naive" : (kind == TILED) ? "tiled32" : "reg4";
            if (kind == NAIVE) naive_ms = best;
            printf("%-6d %-9s %-10.2f %-12.1f %-10.2fx %-8s\n", N, name, best,
                   ops / (best * 1e-3) / 1e9, naive_ms / best, ok ? "" : "WRONG");
        }
        printf("\n");
        free(h); cudaFree(dA); cudaFree(dB); cudaFree(dC);
    }
    printf("Reading: the instruction wall said ~2x. If reg4 lands near 2x, the model was right;\n");
    printf("if it stalls well short, something else (shared bank conflicts / occupancy) is in the way.\n");
    return 0;
}

