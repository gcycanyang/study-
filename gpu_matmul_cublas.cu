// gpu_matmul_cublas.cu -- ch23: the acceptance test. Same card, same size, same precision.
// Ours (128x128 / 4x2 / k16 / s3 cp.async) vs cuBLAS GemmEx (half in, float accumulate).
// Row-major C = A*B is run in cuBLAS as column-major C^T = B^T * A^T (same bytes, swapped roles).
// pure ASCII only.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_pipeline.h>
#include <mma.h>
#include <cublas_v2.h>

using namespace nvcuda::wmma;

static void chk(cudaError_t e, const char* what){
    if (e != cudaSuccess){ printf("CUDA error %s: %s\n", what, cudaGetErrorString(e)); exit(1); }
}

template<int TM_, int TN_, int WM, int WN, int KSTEP, int STAGES>
__device__ __forceinline__ void body(const __half* __restrict__ A, const __half* __restrict__ B,
                                     float* __restrict__ C, int N){
    const int PAD = 16;
    __shared__ __half As[STAGES][TM_][KSTEP];
    __shared__ __half Bs[STAGES][KSTEP][TN_ + PAD];

    const int FM = TM_ / WM / 16;
    const int FN = TN_ / WN / 16;
    const int NT = WM * WN * 32;

    const int CHUNK = 8;
    const int CPA = KSTEP / CHUNK;
    const int CPB = TN_ / CHUNK;
    const int CHA = TM_ * CPA;
    const int CHB = KSTEP * CPB;

    int tid  = threadIdx.x;
    int warp = tid >> 5;
    int wr = warp / WN, wc = warp % WN;
    int row0 = blockIdx.y * TM_ + wr * (FM * 16);
    int col0 = blockIdx.x * TN_ + wc * (FN * 16);

    fragment<accumulator, 16, 16, 16, float> acc[FM][FN];
    #pragma unroll
    for (int i = 0; i < FM; i++)
        #pragma unroll
        for (int j = 0; j < FN; j++) fill_fragment(acc[i][j], 0.f);

    fragment<matrix_a, 16, 16, 16, __half, row_major> af[FM];
    fragment<matrix_b, 16, 16, 16, __half, row_major> bf[FN];

    int aRow = blockIdx.y * TM_, bCol = blockIdx.x * TN_;
    int nk = N / KSTEP;

#define ISSUE(KB, ST)                                                                  \
    for (int t = 0; t < (CHA + NT - 1) / NT; t++){                                     \
        int chunk = tid + t * NT;                                                      \
        if (chunk < CHA){                                                              \
            int row = chunk / CPA, c = chunk % CPA;                                    \
            __pipeline_memcpy_async(&As[ST][row][c * CHUNK],                           \
                &A[(long long)(aRow + row) * N + (KB) * KSTEP + c * CHUNK], 16); } }   \
    for (int t = 0; t < (CHB + NT - 1) / NT; t++){                                     \
        int chunk = tid + t * NT;                                                      \
        if (chunk < CHB){                                                              \
            int kk = chunk / CPB, c = chunk % CPB;                                     \
            __pipeline_memcpy_async(&Bs[ST][kk][c * CHUNK],                            \
                &B[(long long)((KB) * KSTEP + kk) * N + bCol + c * CHUNK], 16); } }    \
    __pipeline_commit();

    #pragma unroll
    for (int s = 0; s < STAGES - 1; s++){ if (s < nk) { ISSUE(s, s) } }

    for (int kb = 0; kb < nk; kb++){
        __pipeline_wait_prior((kb + STAGES - 1 < nk) ? (STAGES - 2) : 0);
        __syncthreads();
        int cur = kb % STAGES;
        #pragma unroll
        for (int kk = 0; kk < KSTEP; kk += 16){
            #pragma unroll
            for (int i = 0; i < FM; i++)
                load_matrix_sync(af[i], &As[cur][wr * FM * 16 + i * 16][kk], KSTEP);
            #pragma unroll
            for (int j = 0; j < FN; j++)
                load_matrix_sync(bf[j], &Bs[cur][kk][wc * FN * 16 + j * 16], TN_ + PAD);
            #pragma unroll
            for (int i = 0; i < FM; i++)
                #pragma unroll
                for (int j = 0; j < FN; j++)
                    mma_sync(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        __syncthreads();
        int nxt = kb + STAGES - 1;
        if (nxt < nk) { ISSUE(nxt, nxt % STAGES) }
    }
#undef ISSUE

    #pragma unroll
    for (int i = 0; i < FM; i++)
        #pragma unroll
        for (int j = 0; j < FN; j++)
            store_matrix_sync(&C[(long long)(row0 + i * 16) * N + col0 + j * 16],
                              acc[i][j], N, mem_row_major);
}

template<int TM_, int TN_, int WM, int WN, int KSTEP, int STAGES>
__global__ void __launch_bounds__(WM * WN * 32)
kern(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C, int N){
    body<TM_, TN_, WM, WN, KSTEP, STAGES>(A, B, C, N);
}

__global__ void f2h(const float* __restrict__ src, __half* __restrict__ dst, long long n){
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) dst[i] = __float2half(src[i]);
}

static float time_mine(const __half* dA, const __half* dB, float* dC, int N){
    dim3 grd(N / 128, N / 128), blk(256);
    kern<128,128,4,2,16,3><<<grd, blk>>>(dA, dB, dC, N);
    chk(cudaDeviceSynchronize(), "warm");
    cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
    float best = 1e30f;
    for (int it = 0; it < 6; it++){
        cudaEventRecord(s);
        kern<128,128,4,2,16,3><<<grd, blk>>>(dA, dB, dC, N);
        cudaEventRecord(e);
        cudaEventSynchronize(e);
        float ms = 0.f; cudaEventElapsedTime(&ms, s, e);
        if (ms < best) best = ms;
    }
    cudaEventDestroy(s); cudaEventDestroy(e);
    return best;
}

static float time_cublas(cublasHandle_t h, const __half* dA, const __half* dB, float* dC, int N){
    float alpha = 1.f, beta = 0.f;
    // C^T(n x n) = B^T(n x n) * A^T(n x n), col-major, lds all equal to N
    auto call = [&](){
        cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N,
                     &alpha, dB, CUDA_R_16F, N,
                             dA, CUDA_R_16F, N,
                     &beta,  dC, CUDA_R_32F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    };
    call(); chk(cudaDeviceSynchronize(), "cb warm");
    cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
    float best = 1e30f;
    for (int it = 0; it < 6; it++){
        cudaEventRecord(s); call(); cudaEventRecord(e);
        cudaEventSynchronize(e);
        float ms = 0.f; cudaEventElapsedTime(&ms, s, e);
        if (ms < best) best = ms;
    }
    cudaEventDestroy(s); cudaEventDestroy(e);
    return best;
}

static void verify(const char* tag, float* hC, const float* hA, const float* hB, int N, float* errOut){
    double md = 0.0, mr = 0.0;
    long long tot = (long long)N * N;
    for (int q = 0; q < 32; q++){
        long long idx = ((long long)q * 97423 + 17) % tot;
        int r = (int)(idx / N), c = (int)(idx % N);
        double rf = 0.0;
        for (int k = 0; k < N; k++) rf += (double)hA[(long long)r * N + k] * hB[(long long)k * N + c];
        double d = fabs(hC[idx] - rf);
        if (d > md) md = d;
        if (fabs(rf) > mr) mr = fabs(rf);
    }
    double e = md / (mr > 1 ? mr : 1);
    printf("    %-10s maxdiff/ref = %.5f  (%s)\n", tag, e, e < 1e-3 ? "OK" : "WRONG");
    if (errOut) *errOut = (float)e;
}

int main(){
    cudaDeviceProp p; chk(cudaGetDeviceProperties(&p, 0), "prop");
    printf("device: %s  SM=%d  smem/SM=%d KB\n\n", p.name, p.multiProcessorCount,
           (int)(p.sharedMemPerMultiprocessor / 1024));

    cublasHandle_t h; cublasCreate(&h);

    const int sizes[5] = {512, 1024, 2048, 4096, 8192};
    printf("  %6s | %9s %10s | %9s %10s | %8s %8s\n",
           "N", "ours ms", "TFLOP/s", "cublas ms", "TFLOP/s", "ours", "cublas");
    for (int si = 0; si < 5; si++){
        int N = sizes[si];
        size_t bytesF = (size_t)N * N * sizeof(float);
        size_t bytesH = (size_t)N * N * sizeof(__half);
        float *hA = (float*)malloc(bytesF), *hB = (float*)malloc(bytesF), *hC = (float*)malloc(bytesF);
        for (long long i = 0; i < (long long)N * N; i++){
            hA[i] = (float)((i % 17) - 8) * 0.0625f;
            hB[i] = (float)((i % 13) - 6) * 0.125f;
        }
        float *dA, *dB, *dC; __half *dAh, *dBh;
        chk(cudaMalloc(&dA, bytesF), "m"); chk(cudaMalloc(&dB, bytesF), "m"); chk(cudaMalloc(&dC, bytesF), "m");
        chk(cudaMalloc(&dAh, bytesH), "m"); chk(cudaMalloc(&dBh, bytesH), "m");
        chk(cudaMemcpy(dA, hA, bytesF, cudaMemcpyHostToDevice), "cp");
        chk(cudaMemcpy(dB, hB, bytesF, cudaMemcpyHostToDevice), "cp");
        long long tot = (long long)N * N;
        int grid = (int)((tot + 255) / 256); if (grid > 2048) grid = 2048;
        f2h<<<grid, 256>>>(dA, dAh, tot); f2h<<<grid, 256>>>(dB, dBh, tot);
        chk(cudaDeviceSynchronize(), "conv");

        float msOurs = time_mine(dAh, dBh, dC, N);
        double flops = 2.0 * (double)N * N * N;
        double tfOurs = flops / (msOurs * 1e9);

        chk(cudaMemcpy(hC, dC, bytesF, cudaMemcpyDeviceToHost), "cp");
        verify("ours", hC, hA, hB, N, NULL);

        float msCb = time_cublas(h, dAh, dBh, dC, N);
        double tfCb = flops / (msCb * 1e9);
        chk(cudaMemcpy(hC, dC, bytesF, cudaMemcpyDeviceToHost), "cp");
        verify("cublas", hC, hA, hB, N, NULL);

        printf("  %6d | %8.2f %9.2f | %8.2f %9.2f | %8.3f %8.3f\n",
               N, msOurs, tfOurs, msCb, tfCb, msCb / msOurs, msOurs / msCb);
        fflush(stdout);

        cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dAh); cudaFree(dBh);
        free(hA); free(hB); free(hC);
    }
    cublasDestroy(h);
    return 0;
}
