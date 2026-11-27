// gpu_matmul_wmma.cu -- tensor-core (WMMA) matmul on top of ch15's best version.
// FFMA (1 multiply-add per lane) -> HMMA (16x16x16 block per warp).
// Question this file is built to answer: once compute gets cheap, does global
// traffic become the new wall? So we measure the same kernel with float inputs
// (tile 128) and with half inputs (tile 128 and 256).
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

/* TILE: block tile (TILE x TILE). WM/WN: warps along rows/cols.
   warp tile = (TILE/WM) x (TILE/WN), each side a multiple of 16.
   KSTEP: k panel depth held in smem; 16 halfs of k per mma step. */
template<class InT, int TILE, int WM, int WN, int KSTEP>
__global__ void mm_wmma(const InT* __restrict__ A, const InT* __restrict__ B,
                        float* __restrict__ C, int N){
    const int PAD = 8;                       /* half: 8 halfs = 16 B = 4 banks of skew */
    __shared__ __half As[KSTEP][TILE + PAD];
    __shared__ __half Bs[KSTEP][TILE + PAD];

    const int FM = TILE / WM / 16;           /* fragments per warp along rows */
    const int FN = TILE / WN / 16;           /* fragments per warp along cols */
    const int NT = WM * WN * 32;

    int tid  = threadIdx.x;
    int warp = tid >> 5;
    int wr = warp / WN, wc = warp % WN;

    int row0 = blockIdx.y * TILE + wr * (FM * 16);
    int col0 = blockIdx.x * TILE + wc * (FN * 16);

    fragment<accumulator, 16, 16, 16, float> acc[FM][FN];
    #pragma unroll
    for (int i = 0; i < FM; i++)
        #pragma unroll
        for (int j = 0; j < FN; j++) fill_fragment(acc[i][j], 0.f);

    fragment<matrix_a, 16, 16, 16, __half, row_major> af[FM];
    fragment<matrix_b, 16, 16, 16, __half, row_major> bf[FN];

    int aRow = blockIdx.y * TILE;            /* A rows this block owns */
    int bCol = blockIdx.x * TILE;            /* B cols this block owns */
    int niter = (KSTEP * TILE + NT - 1) / NT;

    for (int kb = 0; kb < N / KSTEP; kb++){
        int k0 = kb * KSTEP;

        for (int t = 0; t < niter; t++){
            int idx = tid + t * NT;
            if (idx >= KSTEP * TILE) continue;
            int kk = idx / TILE, col = idx % TILE;
            As[kk][col] = __float2half(to_f(A[(long long)(aRow + col) * N + k0 + kk]));
            Bs[kk][col] = __float2half(to_f(B[(long long)(k0 + kk) * N + bCol + col]));
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < KSTEP; kk += 16){
            #pragma unroll
            for (int i = 0; i < FM; i++)
                load_matrix_sync(af[i], &As[kk][wr * FM * 16 + i * 16], TILE + PAD);
            #pragma unroll
            for (int j = 0; j < FN; j++)
                load_matrix_sync(bf[j], &Bs[kk][wc * FN * 16 + j * 16], TILE + PAD);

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

/* float -> half on device (one pass, outside the timed region) */
__global__ void f2h(const float* __restrict__ src, __half* __restrict__ dst, long long n){
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) dst[i] = __float2half(src[i]);
}

struct Res { float ms; int regs; int blocksPerSm; int localBytes; };

template<class InT, int TILE, int WM, int WN, int KSTEP>
Res bench(const InT* dA, const InT* dB, float* dC, int N){
    void* fn = (void*)&mm_wmma<InT, TILE, WM, WN, KSTEP>;
    int threads = WM * WN * 32;
    dim3 blk(threads), grd(N / TILE, N / TILE);

    /* warmup */
    mm_wmma<InT, TILE, WM, WN, KSTEP><<<grd, blk>>>(dA, dB, dC, N);
    chk(cudaDeviceSynchronize(), "warm");

    cudaEvent_t s, e;
    chk(cudaEventCreate(&s), "ev"); chk(cudaEventCreate(&e), "ev");
    float best = 1e30f;
    for (int it = 0; it < 6; it++){
        chk(cudaEventRecord(s), "rec");
        mm_wmma<InT, TILE, WM, WN, KSTEP><<<grd, blk>>>(dA, dB, dC, N);
        chk(cudaEventRecord(e), "rec");
        chk(cudaEventSynchronize(e), "sync");
        float ms = 0.f; chk(cudaEventElapsedTime(&ms, s, e), "elapsed");
        if (ms < best) best = ms;
    }
    chk(cudaEventDestroy(s), "d"); chk(cudaEventDestroy(e), "d");

    cudaFuncAttributes fa;
    chk(cudaFuncGetAttributes(&fa, fn), "attr");
    cudaDeviceProp p; chk(cudaGetDeviceProperties(&p, 0), "prop");
    int bps = p.regsPerMultiprocessor / ((fa.numRegs > 0 ? fa.numRegs : 1) * threads);
    if (bps > p.sharedMemPerMultiprocessor / (int)fa.sharedSizeBytes) bps = p.sharedMemPerMultiprocessor / (int)fa.sharedSizeBytes;
    Res r; r.ms = best; r.regs = fa.numRegs; r.blocksPerSm = bps; r.localBytes = (int)fa.localSizeBytes;
    return r;
}

static void row(const char* name, Res r, int TILE, double N, double inBytes, double bw){
    double t = r.ms;
    double tf = 2.0 * N * N * N / (t * 1e9);
    printf("  %-22s : %7.2f ms   %6.2f TFLOP/s   traffic %.2f GB -> %.1f ms   regs %d  blk/SM %d  spill %d B\n",
           name, t, tf, inBytes, inBytes / bw, r.regs, r.blocksPerSm, r.localBytes);
    (void)TILE;
}

int main(){
    cudaDeviceProp p; chk(cudaGetDeviceProperties(&p, 0), "prop");
    printf("device: %s  SM=%d  clock %.2f GHz  bw(ref) 248 GB/s  compute floor(FFMA) 17.6 ms\n\n",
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

    const double bw = 248.0;
    /* global traffic of A and B for a TILE-square block tile: (N/TILE) passes over N^2 */
    double tr128f = 2.0 * (N / 128.0) * (double)N * N * 4.0 / 1e9;
    double tr128h = 2.0 * (N / 128.0) * (double)N * N * 2.0 / 1e9;
    double tr256h = 2.0 * (N / 256.0) * (double)N * N * 2.0 / 1e9;

    Res r1 = bench<float, 128, 4, 2, 32>(dA, dB, dC, N);
    Res r2 = bench<__half, 128, 4, 2, 32>(dAh, dBh, dC, N);
    Res r3 = bench<__half, 256, 4, 4, 32>(dAh, dBh, dC, N);

    printf("N=%d  (three wmma variants, 6 iters, best)\n", N);
    row("wmma 128  float-in", r1, 128, N, tr128f, bw);
    row("wmma 128  half-in ", r2, 128, N, tr128h, bw);
    row("wmma 256  half-in ", r3, 256, N, tr256h, bw);

    float ref = 19.04f;
    printf("\n  ch15 best (reg8 + prefetch) : %7.2f ms\n", ref);
    printf("  best wmma here              : %7.2f ms   (%.2fx vs ch15)\n", r3.ms, ref / r3.ms);

    /* correctness: wmma 256 half-in vs double reference on a sample */
    chk(cudaMemset(dC, 0, bytesF), "memset");
    mm_wmma<__half, 256, 4, 4, 32><<<dim3(N/256, N/256), dim3(512)>>>(dAh, dBh, dC, N);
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
    printf("  correctness (wmma 256 half-in vs double): maxdiff/ref = %.5f\n", maxdiff / (maxref > 1 ? maxref : 1));

    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dAh); cudaFree(dBh);
    free(hA); free(hB); free(hC);
    return 0;
}
