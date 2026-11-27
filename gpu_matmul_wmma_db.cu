// gpu_matmul_wmma_db.cu -- ch17: tensor core + software pipeline.
// ch16 left two ropes: 8 warps per SM (16.7% occupancy) and a full __syncthreads
// stall per k-panel. Here we (a) raise warp count to 16, (b) prefetch the next
// k-panel into registers while the current panel is being mma'd, then store it
// into the other smem bank (double buffering).
// pure ASCII only.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>

using namespace nvcuda::wmma;

static void chk(cudaError_t e, const char* what){
    if (e != cudaSuccess){ printf("CUDA error %s: %s\n", what, cudaGetErrorString(e)); exit(1); }
}

__device__ inline float to_f(__half v){ return __half2float(v); }
__device__ inline float to_f(float  v){ return v; }

template<class InT, int TM_, int TN_, int WM, int WN, int KSTEP, bool DB>
__device__ __forceinline__ void mm_body_db(const InT* __restrict__ A, const InT* __restrict__ B,
                                           float* __restrict__ C, int N){
    const int PAD = 16;
    __shared__ __half As[DB ? 2 : 1][TM_][KSTEP];
    __shared__ __half Bs[DB ? 2 : 1][KSTEP][TN_ + PAD];

    const int FM = TM_ / WM / 16;
    const int FN = TN_ / WN / 16;
    const int NT = WM * WN * 32;
    const int RA = (KSTEP * TM_ + NT - 1) / NT;      /* regs per thread for A panel */
    const int RB = (KSTEP * TN_ + NT - 1) / NT;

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
    float ra[RA], rb[RB];

#define LD_PANEL(K0)                                                                   \
    for (int t = 0; t < RA; t++){                                                    \
        int idx = tid + t * NT;                                                      \
        if (idx < KSTEP * TM_){                                                      \
            int col = idx / KSTEP, kk = idx % KSTEP;                                 \
            ra[t] = to_f(A[(long long)(aRow + col) * N + (K0) + kk]); } }             \
    for (int t = 0; t < RB; t++){                                                    \
        int idx = tid + t * NT;                                                      \
        if (idx < KSTEP * TN_){                                                      \
            int kk = idx / TN_, col = idx % TN_;                                     \
            rb[t] = to_f(B[(long long)((K0) + kk) * N + bCol + col]); } }

#define ST_PANEL(BUF)                                                                 \
    for (int t = 0; t < RA; t++){                                                    \
        int idx = tid + t * NT;                                                      \
        if (idx < KSTEP * TM_){                                                      \
            int col = idx / KSTEP, kk = idx % KSTEP;                                 \
            As[BUF][col][kk] = __float2half(ra[t]); } }                              \
    for (int t = 0; t < RB; t++){                                                    \
        int idx = tid + t * NT;                                                      \
        if (idx < KSTEP * TN_){                                                      \
            int kk = idx / TN_, col = idx % TN_;                                     \
            Bs[BUF][kk][col] = __float2half(rb[t]); } }

    /* prologue: first panel */
    LD_PANEL(0)
    ST_PANEL(0)
    __syncthreads();

    for (int kb = 0; kb < nk; kb++){
        int cur = DB ? (kb & 1) : 0;

        /* issue the next panel's global loads NOW: the latency hides behind the mma */
        if (DB && kb + 1 < nk) { LD_PANEL((kb + 1) * KSTEP) }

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
        __syncthreads();          /* everyone done reading bank `cur` */

        if (kb + 1 < nk){
            if (!DB) { LD_PANEL((kb + 1) * KSTEP) }     /* single buffer: no overlap */
            int nxt = DB ? ((kb + 1) & 1) : 0;
            ST_PANEL(nxt)
            __syncthreads();
        }
    }
    #undef LD_PANEL
    #undef ST_PANEL

    #pragma unroll
    for (int i = 0; i < FM; i++)
        #pragma unroll
        for (int j = 0; j < FN; j++)
            store_matrix_sync(&C[(long long)(row0 + i * 16) * N + col0 + j * 16],
                              acc[i][j], N, mem_row_major);
}

template<class InT, int TM_, int TN_, int WM, int WN, int KSTEP, bool DB>
__global__ void __launch_bounds__(WM * WN * 32)
mm_k(const InT* __restrict__ A, const InT* __restrict__ B,
     float* __restrict__ C, int N){
    mm_body_db<InT, TM_, TN_, WM, WN, KSTEP, DB>(A, B, C, N);
}

__global__ void f2h(const float* __restrict__ src, __half* __restrict__ dst, long long n){
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) dst[i] = __float2half(src[i]);
}

struct Res { float ms; int regs; int blocksPerSm; int localBytes; int threads; int warps; };

template<class InT, int TM_, int TN_, int WM, int WN, int KSTEP, bool DB>
static Res bench(const InT* dA, const InT* dB, float* dC, int N){
    int threads = WM * WN * 32;
    dim3 blk(threads), grd(N / TN_, N / TM_);
    cudaDeviceProp p; chk(cudaGetDeviceProperties(&p, 0), "prop");

    mm_k<InT, TM_, TN_, WM, WN, KSTEP, DB><<<grd, blk>>>(dA, dB, dC, N);
    chk(cudaPeekAtLastError(), "launch");
    chk(cudaDeviceSynchronize(), "warm");

    cudaEvent_t s, e;
    chk(cudaEventCreate(&s), "ev"); chk(cudaEventCreate(&e), "ev");
    float best = 1e30f;
    for (int it = 0; it < 6; it++){
        chk(cudaEventRecord(s), "rec");
        mm_k<InT, TM_, TN_, WM, WN, KSTEP, DB><<<grd, blk>>>(dA, dB, dC, N);
        chk(cudaEventRecord(e), "rec");
        chk(cudaEventSynchronize(e), "sync");
        float ms = 0.f; chk(cudaEventElapsedTime(&ms, s, e), "elapsed");
        if (ms < best) best = ms;
    }
    chk(cudaEventDestroy(s), "d"); chk(cudaEventDestroy(e), "d");

    cudaFuncAttributes fa;
    chk(cudaFuncGetAttributes(&fa, (const void*)&mm_k<InT, TM_, TN_, WM, WN, KSTEP, DB>), "attr");
    int bps = p.regsPerMultiprocessor / (fa.numRegs * threads);
    int bpsS = p.sharedMemPerMultiprocessor / (int)fa.sharedSizeBytes;
    if (bpsS < bps) bps = bpsS;
    Res r; r.ms = best; r.regs = fa.numRegs; r.blocksPerSm = bps;
    r.localBytes = (int)fa.localSizeBytes; r.threads = threads; r.warps = threads / 32;
    return r;
}

static void row(const char* name, Res r, double N, double trafficGB, double bw, float ref){
    double tf = 2.0 * N * N * N / (r.ms * 1e9);
    printf("  %-20s: %7.2f ms  %6.2f TFLOP/s | traffic %5.2f GB -> %5.1f ms | regs %3d thr %3d warps %2d blk/SM %d spill %d B | %.2fx vs ch15\n",
           name, r.ms, tf, trafficGB, trafficGB / bw * 1000.0, r.regs, r.threads, r.warps,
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

    /* 16 warps: warp tile 32x32, 4 accumulator fragments per warp */
    Res v0 = bench<__half, 128, 128, 4, 4, 32, false>(dAh, dBh, dC, N);
    Res v1 = bench<__half, 128, 128, 4, 4, 32, true >(dAh, dBh, dC, N);
    /* 8 warps: warp tile 32x64, the ch16 shape, now with the pipeline */
    Res v2 = bench<__half, 128, 128, 4, 2, 32, true >(dAh, dBh, dC, N);
    /* bigger tile + 16 warps, KSTEP 16 to keep two banks under 48 KB */
    Res v3 = bench<__half, 128, 256, 4, 4, 16, true >(dAh, dBh, dC, N);

    printf("N=%d  (6 iters each, best)\n", N);
    row("128x128 16w single", v0, N, tr128, bw, ref);
    row("128x128 16w double", v1, N, tr128, bw, ref);
    row("128x128  8w double", v2, N, tr128, bw, ref);
    row("128x256 16w double", v3, N, tr256, bw, ref);

    printf("\n  ch16 best (128x128 fp16 +lb) : %7.2f ms\n", ref);

    chk(cudaMemset(dC, 0, bytesF), "memset");
    mm_k<__half, 128, 128, 4, 4, 32, true><<<dim3(N/128, N/128), dim3(512)>>>(dAh, dBh, dC, N);
    chk(cudaPeekAtLastError(), "launch");
    chk(cudaDeviceSynchronize(), "sync");
    float* hC = (float*)malloc(bytesF);
    chk(cudaMemcpy(hC, dC, bytesF, cudaMemcpyDeviceToHost), "cp");
    double maxdiff = 0.0, maxref = 0.0;
    for (int q = 0; q < 2048; q++){
        int idx = (int)((long long)q * 97423 % tot);
        int r = idx / N, c = idx % N;
        double ref2 = 0.0;
        for (int k = 0; k < N; k++) ref2 += (double)hA[(long long)r * N + k] * hB[(long long)k * N + c];
        double d = fabs(hC[idx] - ref2);
        if (d > maxdiff) maxdiff = d;
        if (fabs(ref2) > maxref) maxref = fabs(ref2);
    }
    printf("  correctness (16w double buffer vs double ref): maxdiff/ref = %.5f\n", maxdiff / (maxref > 1 ? maxref : 1));

    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dAh); cudaFree(dBh);
    free(hA); free(hB); free(hC);
    return 0;
}
