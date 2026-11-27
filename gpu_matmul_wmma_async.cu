// gpu_matmul_wmma_async.cu -- ch18: cp.async pipeline for the tensor-core matmul.
// ch17 still moved data as LDG -> registers -> STS (two instructions, and the
// second one has to wait for the first). cp.async does global->shared in ONE
// hardware instruction: no registers, and the warp does not stall on it.
// Inputs must already be half in global memory (cp.async copies raw bytes,
// it cannot convert float->half on the fly).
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

/* TM_ x TN_: block tile. WM/WN: warps along rows/cols.
   KSTEP: k depth of one panel (16 or 32 halfs). STAGES: number of smem banks. */
template<int TM_, int TN_, int WM, int WN, int KSTEP, int STAGES>
__device__ __forceinline__ void mm_body_async(const __half* __restrict__ A,
                                              const __half* __restrict__ B,
                                              float* __restrict__ C, int N){
    const int PAD = 16;
    __shared__ __half As[STAGES][TM_][KSTEP];
    __shared__ __half Bs[STAGES][KSTEP][TN_ + PAD];

    const int FM = TM_ / WM / 16;
    const int FN = TN_ / WN / 16;
    const int NT = WM * WN * 32;

    const int CHUNK = 8;                 /* 8 halfs = 16 B, the cp.async sweet spot */
    const int CPA = KSTEP / CHUNK;       /* chunks per A row */
    const int CPB = TN_ / CHUNK;         /* chunks per B row */
    const int CHA = TM_ * CPA;           /* total A chunks per panel */
    const int CHB = KSTEP * CPB;         /* total B chunks per panel */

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

    /* prologue: fill STAGES-1 banks */
    #pragma unroll
    for (int s = 0; s < STAGES - 1; s++){
        if (s < nk) { ISSUE(s, s) }
    }

    for (int kb = 0; kb < nk; kb++){
        __pipeline_wait_prior(STAGES - 2);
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
        __syncthreads();                 /* everyone done reading bank `cur` */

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
mm_async_k(const __half* __restrict__ A, const __half* __restrict__ B,
           float* __restrict__ C, int N){
    mm_body_async<TM_, TN_, WM, WN, KSTEP, STAGES>(A, B, C, N);
}

__global__ void f2h(const float* __restrict__ src, __half* __restrict__ dst, long long n){
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) dst[i] = __float2half(src[i]);
}

struct Res { float ms; int regs; int blocksPerSm; int localBytes; int threads; };

template<int TM_, int TN_, int WM, int WN, int KSTEP, int STAGES>
static Res bench(const __half* dA, const __half* dB, float* dC, int N){
    int threads = WM * WN * 32;
    dim3 blk(threads), grd(N / TN_, N / TM_);
    cudaDeviceProp p; chk(cudaGetDeviceProperties(&p, 0), "prop");

    mm_async_k<TM_, TN_, WM, WN, KSTEP, STAGES><<<grd, blk>>>(dA, dB, dC, N);
    chk(cudaPeekAtLastError(), "launch");
    chk(cudaDeviceSynchronize(), "warm");

    cudaEvent_t s, e;
    chk(cudaEventCreate(&s), "ev"); chk(cudaEventCreate(&e), "ev");
    float best = 1e30f;
    for (int it = 0; it < 6; it++){
        chk(cudaEventRecord(s), "rec");
        mm_async_k<TM_, TN_, WM, WN, KSTEP, STAGES><<<grd, blk>>>(dA, dB, dC, N);
        chk(cudaEventRecord(e), "rec");
        chk(cudaEventSynchronize(e), "sync");
        float ms = 0.f; chk(cudaEventElapsedTime(&ms, s, e), "elapsed");
        if (ms < best) best = ms;
    }
    chk(cudaEventDestroy(s), "d"); chk(cudaEventDestroy(e), "d");

    cudaFuncAttributes fa;
    chk(cudaFuncGetAttributes(&fa, (const void*)&mm_async_k<TM_, TN_, WM, WN, KSTEP, STAGES>), "attr");
    int bps = p.regsPerMultiprocessor / (fa.numRegs * threads);
    int bpsS = p.sharedMemPerMultiprocessor / (int)fa.sharedSizeBytes;
    if (bpsS < bps) bps = bpsS;
    Res r; r.ms = best; r.regs = fa.numRegs; r.blocksPerSm = bps;
    r.localBytes = (int)fa.localSizeBytes; r.threads = threads;
    return r;
}

static void row(const char* name, Res r, double N, double trafficGB, double bw, float ref){
    double tf = 2.0 * N * N * N / (r.ms * 1e9);
    printf("  %-24s: %7.2f ms  %6.2f TFLOP/s | traffic %5.2f GB -> %5.1f ms | regs %3d thr %3d blk/SM %d spill %d B | %.2fx vs ch15\n",
           name, r.ms, tf, trafficGB, trafficGB / bw * 1000.0, r.regs, r.threads,
           r.blocksPerSm, r.localBytes, ref / r.ms);
}

int main(){
    cudaDeviceProp p; chk(cudaGetDeviceProperties(&p, 0), "prop");
    printf("device: %s  SM=%d  clock %.2f GHz  bw(ref) 248 GB/s\n\n",
           p.name, p.multiProcessorCount, p.clockRate / 1e6);

    const int N = 4096;
    size_t bytesF = (size_t)N * N * sizeof(float);
    size_t bytesH = (size_t)N * N * sizeof(__half);

    float *hA = (float*)malloc(bytesF), *hB = (float*)malloc(bytesF);
    for (int i = 0; i < N * N; i++){ hA[i] = (float)((i % 17) - 8) * 0.0625f; hB[i] = (float)((i % 13) - 6) * 0.125f; }

    float *dA, *dB, *dC;
    __half *dAh, *dBh;
    chk(cudaMalloc(&dA, bytesF), "m"); chk(cudaMalloc(&dB, bytesF), "m");
    chk(cudaMalloc(&dC, bytesF), "m");
    chk(cudaMalloc(&dAh, bytesH), "m"); chk(cudaMalloc(&dBh, bytesH), "m");
    chk(cudaMemcpy(dA, hA, bytesF, cudaMemcpyHostToDevice), "cp");
    chk(cudaMemcpy(dB, hB, bytesF, cudaMemcpyHostToDevice), "cp");
    long long tot = (long long)N * N;
    f2h<<<1024, 256>>>(dA, dAh, tot); f2h<<<1024, 256>>>(dB, dBh, tot);
    chk(cudaDeviceSynchronize(), "conv");

    const double bw = 248.0, ref = 19.04;
    double tr128 = (double)N * N * 2.0 * (N / 128.0 + N / 128.0) / 1e9;
    double tr256 = (double)N * N * 2.0 * (N / 256.0 + N / 128.0) / 1e9;

    Res a1 = bench<128, 128, 4, 4, 32, 2>(dAh, dBh, dC, N);   /* 2 banks, 17.4 KB */
    Res a2 = bench<128, 128, 4, 4, 16, 3>(dAh, dBh, dC, N);   /* 3 banks, 26 KB   */
    Res a3 = bench<128, 256, 4, 4, 16, 2>(dAh, dBh, dC, N);   /* big tile, 25.6 KB */
    Res a4 = bench<128, 128, 4, 4, 16, 4>(dAh, dBh, dC, N);   /* 4 banks, 34.8 KB */

    printf("N=%d  (6 iters each, best; inputs already half in global memory)\n", N);
    row("async 128x128 k32 x2", a1, N, tr128, bw, ref);
    row("async 128x128 k16 x3", a2, N, tr128, bw, ref);
    row("async 128x256 k16 x2", a3, N, tr256, bw, ref);
    row("async 128x128 k16 x4", a4, N, tr128, bw, ref);

    printf("\n  ch17 best (16w + reg prefetch) : 10.13 ms\n");
    printf("  ch17 3x multiplier check        : 1.31 * 1.17 * 1.13 = 1.70\n");

    chk(cudaMemset(dC, 0, bytesF), "memset");
    mm_async_k<128, 128, 4, 4, 32, 2><<<dim3(N/128, N/128), dim3(512)>>>(dAh, dBh, dC, N);
    chk(cudaPeekAtLastError(), "launch");
    chk(cudaDeviceSynchronize(), "sync");
    float* hC = (float*)malloc(bytesF);
    chk(cudaMemcpy(hC, dC, bytesF, cudaMemcpyDeviceToHost), "cp");
    double maxdiff = 0.0, maxref = 0.0;
    for (int q = 0; q < 2048; q++){
        int idx = (int)((long long)q * 97423 % tot);
        int r = idx / N, c = idx % N;
        double rf = 0.0;
        for (int k = 0; k < N; k++) rf += (double)hA[(long long)r * N + k] * hB[(long long)k * N + c];
        double d = fabs(hC[idx] - rf);
        if (d > maxdiff) maxdiff = d;
        if (fabs(rf) > maxref) maxref = fabs(rf);
    }
    printf("  correctness (cp.async 128x128 k32 x2 vs double): maxdiff/ref = %.5f\n", maxdiff / (maxref > 1 ? maxref : 1));

    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dAh); cudaFree(dBh);
    free(hA); free(hB); free(hC);
    return 0;
}
