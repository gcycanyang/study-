// gpu_matmul_ablate.cu -- ch21: ablation. Weld each stage shut and see what the 5.25 ms is made of.
// Same kernel as ch19 best (128x128, 4x2 warps, k16, 3-stage cp.async).
//   A: full            -> the number we already have
//   B: full, PAD = 0   -> how much the padded B panel is actually worth (bank conflicts)
//   C: no cp.async     -> ldmatrix + MMA only (shared memory pre-filled)
//   D: no ldmatrix     -> cp.async + MMA only (fragments loaded once)
//   E: bare            -> MMA only (no moving anything)
// pure ASCII only.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_pipeline.h>
#include <mma.h>

using namespace nvcuda::wmma;

static void chk(cudaError_t e, const char* what){
    if (e != cudaSuccess){ printf("CUDA error %s: %s\n", what, cudaGetErrorString(e)); exit(1); }
}

template<int TM_, int TN_, int WM, int WN, int KSTEP, int STAGES, int PADV, bool DO_CP, bool DO_LDM>
__device__ __forceinline__ void body(const __half* __restrict__ A, const __half* __restrict__ B,
                                     float* __restrict__ C, int N){
    __shared__ __half As[STAGES][TM_][KSTEP];
    __shared__ __half Bs[STAGES][KSTEP][TN_ + PADV];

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

    if (DO_CP){
        #pragma unroll
        for (int s = 0; s < STAGES - 1; s++){ if (s < nk) { ISSUE(s, s) } }
    } else {
        // no async copy at all: zero the panels once so the MMA sees sane (non-NaN) halves
        for (int i = tid; i < STAGES * TM_ * KSTEP; i += NT) (&As[0][0][0])[i] = __float2half(0.f);
        for (int i = tid; i < STAGES * KSTEP * (TN_ + PADV); i += NT) (&Bs[0][0][0])[i] = __float2half(0.f);
        __syncthreads();
    }

    if (!DO_LDM){
        // load fragments exactly once, outside the whole k loop
        #pragma unroll
        for (int i = 0; i < FM; i++) load_matrix_sync(af[i], &As[0][wr * FM * 16 + i * 16][0], KSTEP);
        #pragma unroll
        for (int j = 0; j < FN; j++) load_matrix_sync(bf[j], &Bs[0][0][wc * FN * 16 + j * 16], TN_ + PADV);
    }

    for (int kb = 0; kb < nk; kb++){
        if (DO_CP) __pipeline_wait_prior((kb + STAGES - 1 < nk) ? (STAGES - 2) : 0);
        __syncthreads();
        int cur = kb % STAGES;
        #pragma unroll
        for (int kk = 0; kk < KSTEP; kk += 16){
            if (DO_LDM){
                #pragma unroll
                for (int i = 0; i < FM; i++)
                    load_matrix_sync(af[i], &As[cur][wr * FM * 16 + i * 16][kk], KSTEP);
                #pragma unroll
                for (int j = 0; j < FN; j++)
                    load_matrix_sync(bf[j], &Bs[cur][kk][wc * FN * 16 + j * 16], TN_ + PADV);
            }
            #pragma unroll
            for (int i = 0; i < FM; i++)
                #pragma unroll
                for (int j = 0; j < FN; j++)
                    mma_sync(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        __syncthreads();
        if (DO_CP){
            int nxt = kb + STAGES - 1;
            if (nxt < nk) { ISSUE(nxt, nxt % STAGES) }
        }
    }
#undef ISSUE

    #pragma unroll
    for (int i = 0; i < FM; i++)
        #pragma unroll
        for (int j = 0; j < FN; j++)
            store_matrix_sync(&C[(long long)(row0 + i * 16) * N + col0 + j * 16],
                              acc[i][j], N, mem_row_major);
}

template<int TM_, int TN_, int WM, int WN, int KSTEP, int STAGES, int PADV, bool DO_CP, bool DO_LDM>
__global__ void __launch_bounds__(WM * WN * 32)
kern(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C, int N){
    body<TM_, TN_, WM, WN, KSTEP, STAGES, PADV, DO_CP, DO_LDM>(A, B, C, N);
}

__global__ void f2h(const float* __restrict__ src, __half* __restrict__ dst, long long n){
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) dst[i] = __float2half(src[i]);
}

template<int TM_, int TN_, int WM, int WN, int KSTEP, int STAGES, int PADV, bool DO_CP, bool DO_LDM>
static void bench(const char* tag, const __half* dA, const __half* dB, float* dC, int N){
    int threads = WM * WN * 32;
    dim3 blk_g(threads), grd(N / TN_, N / TM_);
    cudaDeviceProp p; chk(cudaGetDeviceProperties(&p, 0), "prop");

    kern<TM_, TN_, WM, WN, KSTEP, STAGES, PADV, DO_CP, DO_LDM><<<grd, blk_g>>>(dA, dB, dC, N);
    cudaError_t le = cudaPeekAtLastError();
    if (le != cudaSuccess){ printf("  %-26s launch failed: %s\n", tag, cudaGetErrorString(le)); cudaGetLastError(); return; }
    chk(cudaDeviceSynchronize(), "warm");

    cudaEvent_t s, e; chk(cudaEventCreate(&s), "ev"); chk(cudaEventCreate(&e), "ev");
    float best = 1e30f;
    for (int it = 0; it < 6; it++){
        chk(cudaEventRecord(s), "rec");
        kern<TM_, TN_, WM, WN, KSTEP, STAGES, PADV, DO_CP, DO_LDM><<<grd, blk_g>>>(dA, dB, dC, N);
        chk(cudaEventRecord(e), "rec");
        chk(cudaEventSynchronize(e), "sync");
        float ms = 0.f; chk(cudaEventElapsedTime(&ms, s, e), "elapsed");
        if (ms < best) best = ms;
    }
    chk(cudaEventDestroy(s), "d"); chk(cudaEventDestroy(e), "d");

    cudaFuncAttributes fa;
    chk(cudaFuncGetAttributes(&fa, (const void*)&kern<TM_, TN_, WM, WN, KSTEP, STAGES, PADV, DO_CP, DO_LDM>), "attr");
    int bps = p.regsPerMultiprocessor / (fa.numRegs * threads);
    int bpsS = p.sharedMemPerMultiprocessor / (int)fa.sharedSizeBytes;
    if (bpsS < bps) bps = bpsS;
    double tf = 2.0 * (double)N * N * N / (best * 1e9);
    printf("  %-26s | %7.2f ms  %6.2f TFLOP/s | %3d regs %2d blk %2d KB\n",
           tag, best, tf, fa.numRegs, bps, (int)(fa.sharedSizeBytes / 1024));
}

int main(){
    cudaDeviceProp p; chk(cudaGetDeviceProperties(&p, 0), "prop");
    printf("device: %s  SM=%d\n\n", p.name, p.multiProcessorCount);

    const int N = 4096;
    size_t bytesF = (size_t)N * N * sizeof(float);
    size_t bytesH = (size_t)N * N * sizeof(__half);
    float *hA = (float*)malloc(bytesF), *hB = (float*)malloc(bytesF);
    for (int i = 0; i < N * N; i++){ hA[i] = (float)((i % 17) - 8) * 0.0625f; hB[i] = (float)((i % 13) - 6) * 0.125f; }

    float *dA, *dB, *dC; __half *dAh, *dBh;
    chk(cudaMalloc(&dA, bytesF), "m"); chk(cudaMalloc(&dB, bytesF), "m"); chk(cudaMalloc(&dC, bytesF), "m");
    chk(cudaMalloc(&dAh, bytesH), "m"); chk(cudaMalloc(&dBh, bytesH), "m");
    chk(cudaMemcpy(dA, hA, bytesF, cudaMemcpyHostToDevice), "cp");
    chk(cudaMemcpy(dB, hB, bytesF, cudaMemcpyHostToDevice), "cp");
    long long tot = (long long)N * N;
    f2h<<<1024, 256>>>(dA, dAh, tot); f2h<<<1024, 256>>>(dB, dBh, tot);
    chk(cudaDeviceSynchronize(), "conv");
    float* hC = (float*)malloc(bytesF);

    printf("  %-26s | %9s %14s | %s\n", "ablation (128x128 4x2 k16 s3)", "time", "rate", "resources");

    bench<128,128,4,2,16,3,16,true,true >("A full (PAD=16)", dAh, dBh, dC, N);
    bench<128,128,4,2,16,4,16,true,true >("A2 full s4", dAh, dBh, dC, N);
    bench<128,128,4,2,16,5,16,true,true >("A3 full s5", dAh, dBh, dC, N);
    bench<128,128,4,2,16,6,16,true,true >("A4 full s6", dAh, dBh, dC, N);
    bench<128,128,4,2,16,3,0, true,true >("B full, PAD=0", dAh, dBh, dC, N);
    bench<128,128,4,2,16,3,16,false,true>("C no cp.async", dAh, dBh, dC, N);
    bench<128,128,4,2,16,3,16,true,false>("D no ldmatrix", dAh, dBh, dC, N);
    bench<128,128,4,2,16,3,16,false,false>("E bare (MMA only)", dAh, dBh, dC, N);

    // correctness of A only
    chk(cudaMemset(dC, 0, bytesF), "memset");
    kern<128,128,4,2,16,3,16,true,true><<<dim3(N/128, N/128), dim3(256)>>>(dAh, dBh, dC, N);
    chk(cudaPeekAtLastError(), "launch");
    chk(cudaDeviceSynchronize(), "sync");
    chk(cudaMemcpy(hC, dC, bytesF, cudaMemcpyDeviceToHost), "cp");
    double md = 0.0, mr = 0.0;
    for (int q = 0; q < 64; q++){
        int idx = (int)((long long)q * 97423 % tot);
        int r = idx / N, c = idx % N;
        double rf = 0.0;
        for (int kk2 = 0; kk2 < N; kk2++) rf += (double)hA[(long long)r * N + kk2] * hB[(long long)kk2 * N + c];
        double d = fabs(hC[idx] - rf);
        if (d > md) md = d;
        if (fabs(rf) > mr) mr = fabs(rf);
    }
    printf("\n  CHECK full  maxdiff/ref = %.5f  (%s)\n", md/(mr>1?mr:1), (md/(mr>1?mr:1) < 1e-3) ? "OK" : "WRONG");

    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dAh); cudaFree(dBh);
    free(hA); free(hB); free(hC);
    return 0;
}
