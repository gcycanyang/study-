// gpu_matmul_shape.cu -- ch19: same cp.async pipeline, only the block/warp shape changes.
// 6.51 ms is not "the" answer, it is one point in a shape space. This file sweeps
// block tile (128x128 / 128x256), warp grid (WM x WN), and pipeline depth.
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
k(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C, int N){
    body<TM_, TN_, WM, WN, KSTEP, STAGES>(A, B, C, N);
}

__global__ void f2h(const float* __restrict__ src, __half* __restrict__ dst, long long n){
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) dst[i] = __float2half(src[i]);
}

struct Res { float ms; int regs; int blk; int thr; int smemKB; };

template<int TM_, int TN_, int WM, int WN, int KSTEP, int STAGES>
static Res bench(const __half* dA, const __half* dB, float* dC, int N){
    int threads = WM * WN * 32;
    dim3 blk_g(threads), grd(N / TN_, N / TM_);
    cudaDeviceProp p; chk(cudaGetDeviceProperties(&p, 0), "prop");

    k<TM_, TN_, WM, WN, KSTEP, STAGES><<<grd, blk_g>>>(dA, dB, dC, N);
    cudaError_t le = cudaPeekAtLastError();
    if (le != cudaSuccess){
        Res rr; rr.ms = -1.f; rr.regs = 0; rr.blk = 0; rr.thr = threads; rr.smemKB = 0;
        printf("    (launch failed: %s)\n", cudaGetErrorString(le));
        cudaGetLastError();
        return rr;
    }
    chk(cudaDeviceSynchronize(), "warm");

    cudaEvent_t s, e; chk(cudaEventCreate(&s), "ev"); chk(cudaEventCreate(&e), "ev");
    float best = 1e30f;
    for (int it = 0; it < 6; it++){
        chk(cudaEventRecord(s), "rec");
        k<TM_, TN_, WM, WN, KSTEP, STAGES><<<grd, blk_g>>>(dA, dB, dC, N);
        chk(cudaEventRecord(e), "rec");
        chk(cudaEventSynchronize(e), "sync");
        float ms = 0.f; chk(cudaEventElapsedTime(&ms, s, e), "elapsed");
        if (ms < best) best = ms;
    }
    chk(cudaEventDestroy(s), "d"); chk(cudaEventDestroy(e), "d");

    cudaFuncAttributes fa;
    chk(cudaFuncGetAttributes(&fa, (const void*)&k<TM_, TN_, WM, WN, KSTEP, STAGES>), "attr");
    int bps = p.regsPerMultiprocessor / (fa.numRegs * threads);
    int bpsS = p.sharedMemPerMultiprocessor / (int)fa.sharedSizeBytes;
    if (bpsS < bps) bps = bpsS;
    Res r; r.ms = best; r.regs = fa.numRegs; r.blk = bps; r.thr = threads;
    r.smemKB = (int)(fa.sharedSizeBytes / 1024);
    return r;
}

#define LINE(tag, TM, TN, WM, WN, KS, ST)   \
    do {                                    \
        Res r = bench<TM, TN, WM, WN, KS, ST>(dAh, dBh, dC, N); \
        double tf = r.ms > 0 ? 2.0 * (double)N * N * N / (r.ms * 1e9) : 0.0; \
        printf("  %-26s %4dx%-4d %dx%-2d k%-3d s%d | %7.2f ms  %6.2f TFLOP/s | %3d wrp %3d regs %2d blk %2d KB  %s\n", \
               tag, TM, TN, WM, WN, KS, ST, r.ms, tf, r.thr/32, r.regs, r.blk, r.smemKB, \
               (r.ms > 0 && r.ms < 6.51) ? "<-- best so far" : ""); \
    } while (0)

template <int TM, int TN, int WM, int WN, int KS, int ST>
void check(const char* tag, __half* dAh, __half* dBh, float* dC, float* hC,
           float* hA, float* hB, int N, size_t bytesF, long long tot) {
    cudaMemset(dC, 0, bytesF);
    k<TM, TN, WM, WN, KS, ST><<<dim3(N / TN, N / TM), dim3(WM * WN * 32)>>>(dAh, dBh, dC, N);
    cudaDeviceSynchronize();
    cudaMemcpy(hC, dC, bytesF, cudaMemcpyDeviceToHost);
    double md = 0.0, mr = 0.0;
    for (int q = 0; q < 64; q++) {
        int idx = (int)((long long)q * 97423 % tot);
        int r = idx / N, c = idx % N;
        double rf = 0.0;
        for (int kk2 = 0; kk2 < N; kk2++)
            rf += (double)hA[(long long)r * N + kk2] * hB[(long long)kk2 * N + c];
        double d = fabs(hC[idx] - rf);
        if (d > md) md = d;
        if (fabs(rf) > mr) mr = fabs(rf);
    }
    double e = md / (mr > 1.0 ? mr : 1.0);
    printf("  CHECK %-16s maxdiff/ref = %.5f  (%s)\n", tag, e, e < 1e-3 ? "OK" : "WRONG");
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

    LINE("baseline (ch18)",  128, 128, 4, 4, 16, 3);
    LINE("stage 2",          128, 128, 4, 4, 16, 2);
    LINE("stage 4",          128, 128, 4, 4, 16, 4);
    LINE("warp 16x64 (8x2)", 128, 128, 8, 2, 16, 3);
    LINE("warp 64x16 (2x8)", 128, 128, 2, 8, 16, 3);
    LINE("warp 16x32 (8w)",  128, 128, 4, 2, 16, 3);
    LINE("warp 32x16 (8w)",  128, 128, 2, 4, 16, 3);
    LINE("tile 128x256",     128, 256, 4, 4, 16, 3);
    LINE("tile 128x256 k32", 128, 256, 4, 4, 32, 2);
    LINE("k32 s2",           128, 128, 4, 4, 32, 2);

    for (int rep = 0; rep < 3; rep++)
        check<128,128,4,2,16,3>("4x2 repeat", dAh, dBh, dC, hC, hA, hB, N, bytesF, tot);
    check<128,128,4,4,16,3>("4x4 k16 s3", dAh, dBh, dC, hC, hA, hB, N, bytesF, tot);
    check<128,128,4,2,16,3>("4x2 k16 s3 8w", dAh, dBh, dC, hC, hA, hB, N, bytesF, tot);
    check<128,128,2,4,16,3>("2x4 k16 s3 8w", dAh, dBh, dC, hC, hA, hB, N, bytesF, tot);
    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dAh); cudaFree(dBh);
    free(hA); free(hB); free(hC);
    return 0;
}
