// gpu_matmul_kstep.cu -- ch22: trade barriers for smem. Same 128x128 / 4x2 / cp.async kernel,
// only KSTEP (how much k one "beat" covers) and STAGES change.
//   k16 s3  = 256 beats, 2 blocks/SM          (the ch19/ch21 baseline)
//   k32 s2  = 128 beats, cp.async buffers halve in count but double in size
//   k64     = 64 beats, one stage already eats 35 KB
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
    int nk = N / KSTEP;                    // number of "beats"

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

template<int TM_, int TN_, int WM, int WN, int KSTEP, int STAGES>
static void bench(const char* tag, const __half* dA, const __half* dB, float* dC, int N){
    int threads = WM * WN * 32;
    dim3 blk_g(threads), grd(N / TN_, N / TM_);
    cudaDeviceProp p; chk(cudaGetDeviceProperties(&p, 0), "prop");

    kern<TM_, TN_, WM, WN, KSTEP, STAGES><<<grd, blk_g>>>(dA, dB, dC, N);
    cudaError_t le = cudaPeekAtLastError();
    if (le != cudaSuccess){ printf("  %-24s launch failed: %s\n", tag, cudaGetErrorString(le)); cudaGetLastError(); return; }
    chk(cudaDeviceSynchronize(), "warm");

    cudaEvent_t s, e; chk(cudaEventCreate(&s), "ev"); chk(cudaEventCreate(&e), "ev");
    float best = 1e30f;
    for (int it = 0; it < 6; it++){
        chk(cudaEventRecord(s), "rec");
        kern<TM_, TN_, WM, WN, KSTEP, STAGES><<<grd, blk_g>>>(dA, dB, dC, N);
        chk(cudaEventRecord(e), "rec");
        chk(cudaEventSynchronize(e), "sync");
        float ms = 0.f; chk(cudaEventElapsedTime(&ms, s, e), "elapsed");
        if (ms < best) best = ms;
    }
    chk(cudaEventDestroy(s), "d"); chk(cudaEventDestroy(e), "d");

    cudaFuncAttributes fa;
    chk(cudaFuncGetAttributes(&fa, (const void*)&kern<TM_, TN_, WM, WN, KSTEP, STAGES>), "attr");
    int bps = p.regsPerMultiprocessor / (fa.numRegs * threads);
    int bpsS = p.sharedMemPerMultiprocessor / (int)fa.sharedSizeBytes;
    if (bpsS < bps) bps = bpsS;
    double tf = 2.0 * (double)N * N * N / (best * 1e9);
    int beats = N / KSTEP;
    printf("  %-24s k%-3d s%d | %7.2f ms  %6.2f TFLOP/s | %2d blk %3d KB | %3d beats %4d sync\n",
           tag, KSTEP, STAGES, best, tf, bps, (int)(fa.sharedSizeBytes / 1024),
           beats, 2 * beats);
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

    bench<128,128,4,2,16,3>("k16 s3 (base)", dAh, dBh, dC, N);
    bench<128,128,4,2,16,4>("k16 s4", dAh, dBh, dC, N);
    bench<128,128,4,2,32,2>("k32 s2", dAh, dBh, dC, N);
    bench<128,128,4,2,32,3>("k32 s3", dAh, dBh, dC, N);
    bench<128,128,4,2,64,2>("k64 s2", dAh, dBh, dC, N);
    bench<128,128,8,2,32,2>("k32 s2 16w 8x2", dAh, dBh, dC, N);
    bench<128,128,4,4,32,2>("k32 s2 16w 4x4", dAh, dBh, dC, N);

    // correctness of the two most interesting configs
    for (int which = 0; which < 2; which++){
        chk(cudaMemset(dC, 0, bytesF), "memset");
        if (which == 0)
            kern<128,128,4,2,32,2><<<dim3(N/128, N/128), dim3(256)>>>(dAh, dBh, dC, N);
        else
            kern<128,128,4,2,32,3><<<dim3(N/128, N/128), dim3(256)>>>(dAh, dBh, dC, N);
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
        double e = md / (mr > 1 ? mr : 1);
        printf("  CHECK %s  maxdiff/ref = %.5f  (%s)\n",
               (which == 0) ? "k32 s2" : "k32 s3", e, (e < 1e-3) ? "OK" : "WRONG");
    }

    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dAh); cudaFree(dBh);
    free(hA); free(hB); free(hC);
    return 0;
}
