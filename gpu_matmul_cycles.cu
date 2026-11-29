// gpu_matmul_cycles.cu -- ch25: no profiler needed, instrument the kernel with
// clock64() and measure where the cycles actually go.
// Nsight Compute 2024.1 crashes on driver 591.x, so we do the stall breakdown
// by hand: wait / ldsm / mma / sync+issue, four buckets, per warp.
// Pure ASCII only.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_pipeline.h>
#include <mma.h>

using namespace nvcuda::wmma;

static void chk(cudaError_t e, const char* what){
    if (e != cudaSuccess){ printf("CUDA error %s: %s\n", what, cudaGetErrorString(e)); exit(1); }
}

// four buckets, in cycles
enum { PH_WAIT = 0, PH_LDSM = 1, PH_MMA = 2, PH_TAIL = 3, PH_N = 4 };
static const char* PH_NAME[PH_N] = { "wait(data+barrier)", "ldmatrix", "mma", "barrier+issue" };

__device__ unsigned long long g_cyc[8][PH_N];       // [config][phase]
__device__ unsigned long long g_blocks[8];          // [config] how many blocks reported
__device__ unsigned long long g_total[8];           // [config] whole-kernel cycles per block

template<int ID, int TM_, int TN_, int WM, int WN, int KSTEP, int STAGES, int PADB>
__global__ void __launch_bounds__(WM * WN * 32)
kprof(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C, int N){
    __shared__ __half As[STAGES][TM_][KSTEP];
    __shared__ __half Bs[STAGES][KSTEP][TN_ + PADB];

    const int FM = TM_ / WM / 16;
    const int FN = TN_ / WN / 16;
    const int NT = WM * WN * 32;
    const int LDA = KSTEP, LDB = TN_ + PADB;
    const int CHUNK = 8;
    const int CPA = KSTEP / CHUNK, CPB = TN_ / CHUNK;
    const int CHA = TM_ * CPA, CHB = KSTEP * CPB;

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

    unsigned long long cWait = 0, cLdsm = 0, cMma = 0, cTail = 0;
    unsigned long long kStart = clock64();

    for (int kb = 0; kb < nk; kb++){
        unsigned long long t0 = clock64();
        __pipeline_wait_prior((kb + STAGES - 1 < nk) ? (STAGES - 2) : 0);
        __syncthreads();
        unsigned long long t1 = clock64();
        cWait += t1 - t0;

        int cur = kb % STAGES;
        #pragma unroll
        for (int kk = 0; kk < KSTEP; kk += 16){
            unsigned long long t2 = clock64();
            #pragma unroll
            for (int i = 0; i < FM; i++)
                load_matrix_sync(af[i], &As[cur][wr * FM * 16 + i * 16][kk], LDA);
            #pragma unroll
            for (int j = 0; j < FN; j++)
                load_matrix_sync(bf[j], &Bs[cur][kk][wc * FN * 16 + j * 16], LDB);
            unsigned long long t3 = clock64();
            cLdsm += t3 - t2;

            #pragma unroll
            for (int i = 0; i < FM; i++)
                #pragma unroll
                for (int j = 0; j < FN; j++)
                    mma_sync(acc[i][j], af[i], bf[j], acc[i][j]);
            unsigned long long t4 = clock64();
            cMma += t4 - t3;
        }

        unsigned long long t5 = clock64();
        __syncthreads();
        int nxt = kb + STAGES - 1;
        if (nxt < nk) { ISSUE(nxt, nxt % STAGES) }
        unsigned long long t6 = clock64();
        cTail += t6 - t5;
    }
    unsigned long long kEnd = clock64();

    // one report per block, from thread 0 (covers the whole block's own copy of
    // the loop; every thread runs the same loop, so the numbers are comparable)
    if (tid == 0){
        atomicAdd((unsigned long long*)&g_cyc[ID][PH_WAIT], cWait);
        atomicAdd((unsigned long long*)&g_cyc[ID][PH_LDSM], cLdsm);
        atomicAdd((unsigned long long*)&g_cyc[ID][PH_MMA],  cMma);
        atomicAdd((unsigned long long*)&g_cyc[ID][PH_TAIL], cTail);
        atomicAdd((unsigned long long*)&g_total[ID], kEnd - kStart);
        atomicAdd((unsigned long long*)&g_blocks[ID], 1ull);
    }

#undef ISSUE

    #pragma unroll
    for (int i = 0; i < FM; i++)
        #pragma unroll
        for (int j = 0; j < FN; j++)
            store_matrix_sync(&C[(long long)(row0 + i * 16) * N + col0 + j * 16],
                              acc[i][j], N, mem_row_major);
}

__global__ void f2h(const float* __restrict__ src, __half* __restrict__ dst, long long n){
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) dst[i] = __float2half(src[i]);
}

__global__ void resetStats(){
    int i = threadIdx.x;
    for (int q = 0; q < 8; q++) if (i < PH_N) g_cyc[q][i] = 0;
    if (i < 8){ g_blocks[i] = 0; g_total[i] = 0; }
}

struct Cfg { const char* tag; int TM, TN, WM, WN, KS, ST; int id; };

static void runOne(const Cfg& c, const __half* dA, const __half* dB, float* dC, int N){
    dim3 grd(N / c.TN, N / c.TM), blk(c.WM * c.WN * 32);
    switch (c.id){
    case 0: kprof<0,128,128,4,4,16,3,16><<<grd, blk>>>(dA, dB, dC, N); break;
    case 1: kprof<1,256,128,4,4,16,3,16><<<grd, blk>>>(dA, dB, dC, N); break;
    case 2: kprof<2,256, 64,4,2,16,4,16><<<grd, blk>>>(dA, dB, dC, N); break;
    }
}

int main(){
    cudaDeviceProp p; chk(cudaGetDeviceProperties(&p, 0), "prop");
    const double MHz = p.clockRate / 1000.0;    // reported max SM clock
    printf("device: %s  SM=%d  clock=%.0f MHz\n", p.name, p.multiProcessorCount, MHz);
    printf("ch25: instrument the kernel with clock64(), no profiler required\n\n");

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

    Cfg cfgs[3] = {
        { "128x128 4x4 s3 (5.67 ms)", 128, 128, 4, 4, 16, 3, 0 },
        { "256x128 4x4 s3 (7.58 ms)", 256, 128, 4, 4, 16, 3, 1 },
        { "256x 64 4x2 s4 (4.78 ms)", 256,  64, 4, 2, 16, 4, 2 }
    };

    for (int i = 0; i < 3; i++){
        runOne(cfgs[i], dAh, dBh, dC, N);           // warm
        chk(cudaDeviceSynchronize(), "warm");
        resetStats<<<1, 16>>>();
        chk(cudaDeviceSynchronize(), "reset");
        cudaEvent_t s, e; chk(cudaEventCreate(&s), "ev"); chk(cudaEventCreate(&e), "ev");
        chk(cudaEventRecord(s), "rec");
        runOne(cfgs[i], dAh, dBh, dC, N);
        chk(cudaEventRecord(e), "rec");
        chk(cudaEventSynchronize(e), "sync");
        float ms = 0.f; chk(cudaEventElapsedTime(&ms, s, e), "el");
        chk(cudaEventDestroy(s), "d"); chk(cudaEventDestroy(e), "d");

        unsigned long long hc[PH_N], hb, ht;
        // g_cyc is [8][PH_N]; grab only this config's row
        chk(cudaMemcpyFromSymbol(&hb, g_blocks, sizeof(hb), cfgs[i].id * sizeof(unsigned long long)), "cpy");
        chk(cudaMemcpyFromSymbol(&ht, g_total,  sizeof(ht),  cfgs[i].id * sizeof(unsigned long long)), "cpy");
        size_t off = (size_t)cfgs[i].id * PH_N * sizeof(unsigned long long);
        chk(cudaMemcpyFromSymbol(hc, g_cyc, sizeof(hc), off), "cpy");

        double blocks = (double)hb;
        double sum = (double)hc[PH_WAIT] + hc[PH_LDSM] + hc[PH_MMA] + hc[PH_TAIL];
        double totCyc = (double)ht;         // per block, averaged below
        double perBlk = totCyc / blocks;
        double macsPerBlk = (double)cfgs[i].TM * cfgs[i].TN * N;
        printf("%s\n", cfgs[i].tag);
        printf("  measured %.2f ms (with clock64 overhead) | %d blocks | %.0f cyc per block = %.2f ms per block\n",
               ms, (int)blocks, perBlk, perBlk / (MHz * 1000.0));
        printf("  work per block %d x %d x %d = %.0f MAC -> %.1f MAC/cycle inside one block\n",
               cfgs[i].TM, cfgs[i].TN, N, macsPerBlk, macsPerBlk / perBlk);
        const char* nm[PH_N] = { "wait (data+barrier)", "ldmatrix", "mma", "barrier+issue" };
        for (int q = 0; q < PH_N; q++){
            double v = (double)hc[q] / blocks;      // cycles per block (thread 0's view)
            printf("  %-22s %10.0f cyc  %5.1f%%   %6.2f ms-equivalent\n",
                   nm[q], v, 100.0 * (double)hc[q] / sum, v / (MHz * 1000.0));
        }
        printf("  sum of four buckets %.0f cyc vs loop total %.0f cyc (%.1f%% captured)\n\n",
               sum / blocks, totCyc / blocks, 100.0 * sum / totCyc);
    }

    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dAh); cudaFree(dBh);
    free(hA); free(hB);
    return 0;
}
