// gpu_matmul_wmma.cu -- tensor-core (WMMA) matmul on top of ch15's best version.
// FFMA (1 multiply-add per lane) -> HMMA (16x16x16 block per warp).
// Question this file answers: once compute gets cheap, what becomes the wall?
// Variants: 128x128 fp32-in, 128x128 fp16-in, 128x256 fp16-in, plus a
// launch_bounds(256,2) copy to ask whether occupancy or traffic is the real cap.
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

/* TM_ x TN_: block tile. WM/WN: warps along rows/cols -> warp tile
   (TM_/WM) x (TN_/WN), each side a multiple of 16. KSTEP: k depth in smem. */
template<class InT, int TM_, int TN_, int WM, int WN, int KSTEP>
__device__ __forceinline__ void mm_body(const InT* __restrict__ A, const InT* __restrict__ B,
                                        float* __restrict__ C, int N){
    const int PAD = 16;            /* 16 halfs = 32 B: keeps every row 256-bit aligned */
    /* A panel is stored row-major [row][k]: wmma matrix_a row_major reads
       ptr[i*ldm + j] = A[row0+i][k0+j], which is exactly what we want.
       The first version stored [k][row] and quietly computed A transposed. */
    __shared__ __half As[TM_][KSTEP];
    __shared__ __half Bs[KSTEP][TN_ + PAD];

    const int FM = TM_ / WM / 16;
    const int FN = TN_ / WN / 16;
    const int NT = WM * WN * 32;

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

    int aRow = blockIdx.y * TM_;
    int bCol = blockIdx.x * TN_;
    int nA = (KSTEP * TM_ + NT - 1) / NT;
    int nB = (KSTEP * TN_ + NT - 1) / NT;

    for (int kb = 0; kb < N / KSTEP; kb++){
        int k0 = kb * KSTEP;

        for (int t = 0; t < nA; t++){
            int idx = tid + t * NT;
            if (idx >= KSTEP * TM_) continue;
            int col = idx / KSTEP, kk = idx % KSTEP;
            As[col][kk] = __float2half(to_f(A[(long long)(aRow + col) * N + k0 + kk]));
        }
        for (int t = 0; t < nB; t++){
            int idx = tid + t * NT;
            if (idx >= KSTEP * TN_) continue;
            int kk = idx / TN_, col = idx % TN_;
            Bs[kk][col] = __float2half(to_f(B[(long long)(k0 + kk) * N + bCol + col]));
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < KSTEP; kk += 16){
            #pragma unroll
            for (int i = 0; i < FM; i++)
                load_matrix_sync(af[i], &As[wr * FM * 16 + i * 16][kk], KSTEP);
            #pragma unroll
            for (int j = 0; j < FN; j++)
                load_matrix_sync(bf[j], &Bs[kk][wc * FN * 16 + j * 16], TN_ + PAD);

            #pragma unroll
            for (int i = 0; i < FM; i++)
                #pragma unroll
                for (int j = 0; j < FN; j++)
                    mma_sync(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < FM; i++)
        #pragma unroll
        for (int j = 0; j < FN; j++)
            store_matrix_sync(&C[(long long)(row0 + i * 16) * N + col0 + j * 16],
                              acc[i][j], N, mem_row_major);
}

template<class InT, int TM_, int TN_, int WM, int WN, int KSTEP>
__global__ void mm_wmma(const InT* __restrict__ A, const InT* __restrict__ B,
                        float* __restrict__ C, int N){
    mm_body<InT, TM_, TN_, WM, WN, KSTEP>(A, B, C, N);
}

/* force 2 blocks per SM: the register file gets capped at 128 per thread */
template<class InT, int TM_, int TN_, int WM, int WN, int KSTEP>
__global__ void __launch_bounds__(WM * WN * 32, 2)
mm_wmma_lb(const InT* __restrict__ A, const InT* __restrict__ B,
           float* __restrict__ C, int N){
    mm_body<InT, TM_, TN_, WM, WN, KSTEP>(A, B, C, N);
}

__global__ void f2h(const float* __restrict__ src, __half* __restrict__ dst, long long n){
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) dst[i] = __float2half(src[i]);
}

struct Res { float ms; int regs; int blocksPerSm; int localBytes; int threads; };

template<class InT, int TM_, int TN_, int WM, int WN, int KSTEP, bool LB>
static Res bench(const InT* dA, const InT* dB, float* dC, int N){
    int threads = WM * WN * 32;
    dim3 blk(threads), grd(N / TN_, N / TM_);
    const void* fn = LB ? (const void*)&mm_wmma_lb<InT, TM_, TN_, WM, WN, KSTEP>
                        : (const void*)&mm_wmma<InT, TM_, TN_, WM, WN, KSTEP>;

    if (LB) mm_wmma_lb<InT, TM_, TN_, WM, WN, KSTEP><<<grd, blk>>>(dA, dB, dC, N);
    else    mm_wmma<InT, TM_, TN_, WM, WN, KSTEP><<<grd, blk>>>(dA, dB, dC, N);
    chk(cudaPeekAtLastError(), "launch");
    chk(cudaDeviceSynchronize(), "warm");

    cudaEvent_t s, e;
    chk(cudaEventCreate(&s), "ev"); chk(cudaEventCreate(&e), "ev");
    float best = 1e30f;
    for (int it = 0; it < 6; it++){
        chk(cudaEventRecord(s), "rec");
        if (LB) mm_wmma_lb<InT, TM_, TN_, WM, WN, KSTEP><<<grd, blk>>>(dA, dB, dC, N);
        else    mm_wmma<InT, TM_, TN_, WM, WN, KSTEP><<<grd, blk>>>(dA, dB, dC, N);
        chk(cudaEventRecord(e), "rec");
        chk(cudaEventSynchronize(e), "sync");
        float ms = 0.f; chk(cudaEventElapsedTime(&ms, s, e), "elapsed");
        if (ms < best) best = ms;
    }
    chk(cudaEventDestroy(s), "d"); chk(cudaEventDestroy(e), "d");

    cudaFuncAttributes fa;
    chk(cudaFuncGetAttributes(&fa, fn), "attr");
    cudaDeviceProp p; chk(cudaGetDeviceProperties(&p, 0), "prop");
    int bps = p.regsPerMultiprocessor / (fa.numRegs * threads);
    int bpsS = p.sharedMemPerMultiprocessor / (int)fa.sharedSizeBytes;
    if (bpsS < bps) bps = bpsS;
    Res r; r.ms = best; r.regs = fa.numRegs; r.blocksPerSm = bps;
    r.localBytes = (int)fa.localSizeBytes; r.threads = threads;
    return r;
}

static void row(const char* name, Res r, double N, double trafficGB, double bw, float ref){
    double tf = 2.0 * N * N * N / (r.ms * 1e9);
    printf("  %-18s: %7.2f ms  %6.2f TFLOP/s | traffic %5.2f GB -> %5.1f ms | regs %3d thr %3d blk/SM %d spill %d B | %.2fx vs ch15\n",
           name, r.ms, tf, trafficGB, trafficGB / bw * 1000.0, r.regs, r.threads, r.blocksPerSm, r.localBytes, ref / r.ms);
}

int main(){
    cudaDeviceProp p; chk(cudaGetDeviceProperties(&p, 0), "prop");
    printf("device: %s  SM=%d  clock %.2f GHz  bw(ref) 248 GB/s  FFMA floor 17.6 ms\n\n",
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
    /* traffic of A + B for a TM x TN block tile: N^2 * bytes * (N/TN + N/TM) */
    double tr128f = (double)N * N * 4.0 * (N / 128.0 + N / 128.0) / 1e9;
    double tr128h = (double)N * N * 2.0 * (N / 128.0 + N / 128.0) / 1e9;
    double tr256h = (double)N * N * 2.0 * (N / 256.0 + N / 128.0) / 1e9;

    Res r1 = bench<float, 128, 128, 4, 2, 32, false>(dA, dB, dC, N);
    Res r2 = bench<__half, 128, 128, 4, 2, 32, false>(dAh, dBh, dC, N);
    Res r3 = bench<__half, 128, 256, 2, 4, 32, false>(dAh, dBh, dC, N);
    Res r4 = bench<__half, 128, 128, 4, 2, 32, true>(dAh, dBh, dC, N);

    printf("N=%d  (6 iters each, best)\n", N);
    row("wmma 128x128 fp32", r1, N, tr128f, bw, ref);
    row("wmma 128x128 fp16", r2, N, tr128h, bw, ref);
    row("wmma 128x256 fp16", r3, N, tr256h, bw, ref);
    row("128x128 fp16 +lb(2)", r4, N, tr128h, bw, ref);

    printf("\n  ch15 best (reg8 + prefetch) : %7.2f ms\n", ref);

    chk(cudaMemset(dC, 0, bytesF), "memset");
    mm_wmma<__half, 128, 256, 2, 4, 32><<<dim3(N/256, N/128), dim3(256)>>>(dAh, dBh, dC, N);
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
    printf("  correctness (wmma 128x256 fp16 vs double): maxdiff/ref = %.5f\n", maxdiff / (maxref > 1 ? maxref : 1));

    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dAh); cudaFree(dBh);
    free(hA); free(hB); free(hC);
    return 0;
}
