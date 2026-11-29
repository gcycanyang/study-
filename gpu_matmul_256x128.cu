// gpu_matmul_256x128.cu -- ch24: grow the block tile so the L2->SM traffic
// per matmul drops, then see which wall actually binds.
// Pure ASCII only.
//
// Wall tags (grep them):
//   [BW]    bandwidth   -- how many bytes each element is fetched, and how they are packed
//   [INSTR] instruction -- how much math one load / one mma buys
//   [LAT]   latency     -- how many requests are in flight so a miss does not stall
//   [OCC]   occupancy   -- blocks per SM, which caps the warps that hide that latency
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

// ---------------------------------------------------------------- kernel body
template<int TM_, int TN_, int WM, int WN, int KSTEP, int STAGES, int PADA, int PADB>
__device__ __forceinline__ void body(const __half* __restrict__ A, const __half* __restrict__ B,
                                     float* __restrict__ C, int N){
    // [OCC]  smem bytes decide how many blocks fit per SM (100 KB / this size).
    // [BW]   PADB widens the B row stride so 16 parallel ldsm rows land on
    //        different banks -- that is a bank fix, and it costs smem.
    __shared__ __half As[STAGES][TM_][KSTEP + PADA];
    __shared__ __half Bs[STAGES][KSTEP][TN_ + PADB];

    // [INSTR] FM x FN = how many 16x16 mma one warp tile does per K step.
    //         A bigger FM/FN means one ldsm feeds more math.
    const int FM = TM_ / WM / 16;      // 16x16 fragments per warp, along M
    const int FN = TN_ / WN / 16;      // 16x16 fragments per warp, along N
    const int NT = WM * WN * 32;       // threads in the block
    const int LDA = KSTEP + PADA, LDB = TN_ + PADB;

    // [BW]   16 bytes per copy is the smallest unit a global transaction can
    //        be fully coalesced on; CHUNK=8 halves is exactly 16 bytes.
    const int CHUNK = 8;               // 8 halves = 16 bytes per cp.async copy
    const int CPA = KSTEP / CHUNK;
    const int CPB = TN_ / CHUNK;
    const int CHA = TM_ * CPA;
    const int CHB = KSTEP * CPB;

    int tid  = threadIdx.x;
    int warp = tid >> 5;
    int wr = warp / WN, wc = warp % WN;
    int row0 = blockIdx.y * TM_ + wr * (FM * 16);
    int col0 = blockIdx.x * TN_ + wc * (FN * 16);

    // [OCC]  every accumulator fragment is 8 registers per thread (16x16 fp32).
    //        FM x FN of them is the single biggest register cost.
    fragment<accumulator, 16, 16, 16, float> acc[FM][FN];
    #pragma unroll
    for (int i = 0; i < FM; i++)
        #pragma unroll
        for (int j = 0; j < FN; j++) fill_fragment(acc[i][j], 0.f);

    fragment<matrix_a, 16, 16, 16, __half, row_major> af[FM];
    fragment<matrix_b, 16, 16, 16, __half, row_major> bf[FN];

    int aRow = blockIdx.y * TM_, bCol = blockIdx.x * TN_;
    int nk = N / KSTEP;

// [BW]  the two ISSUE loops are where every byte of A and B enters the SM.
// [LAT] because this is cp.async, the thread does not wait: it only posts
//       the request (plus one commit group at the end) and moves on.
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

    // [LAT]  STAGES-1 groups are already in flight before the first compute;
    //        the depth is literally the number of outstanding requests.
    #pragma unroll
    for (int s = 0; s < STAGES - 1; s++){ if (s < nk) { ISSUE(s, s) } }

    for (int kb = 0; kb < nk; kb++){
        // [LAT] keep STAGES-2 groups outstanding, but on the last tile drop to
        //       0 -- otherwise the tile we are about to compute is still flying.
        __pipeline_wait_prior((kb + STAGES - 1 < nk) ? (STAGES - 2) : 0);
        __syncthreads();
        int cur = kb % STAGES;
        #pragma unroll
        for (int kk = 0; kk < KSTEP; kk += 16){
            // [INSTR] one ldsm pulls a whole 16x16 tile into 8 registers/thread.
            #pragma unroll
            for (int i = 0; i < FM; i++)
                load_matrix_sync(af[i], &As[cur][wr * FM * 16 + i * 16][kk], LDA);
            #pragma unroll
            for (int j = 0; j < FN; j++)
                load_matrix_sync(bf[j], &Bs[cur][kk][wc * FN * 16 + j * 16], LDB);
            // [INSTR] one mma does 16x16x16 = 4096 multiply-adds per warp.
            //         FM x FN of them per K step is the arithmetic intensity.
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

    // [BW] writing C costs N*N*4 bytes once -- 64 MB here, not 2 GB.
    #pragma unroll
    for (int i = 0; i < FM; i++)
        #pragma unroll
        for (int j = 0; j < FN; j++)
            store_matrix_sync(&C[(long long)(row0 + i * 16) * N + col0 + j * 16],
                              acc[i][j], N, mem_row_major);
}

// [OCC]  launch_bounds tells ptxas "this kernel runs with N threads per block",
//        so it will not spend registers beyond what still leaves a block resident.
template<int TM_, int TN_, int WM, int WN, int KSTEP, int STAGES, int PADA, int PADB>
__global__ void __launch_bounds__(WM * WN * 32)
k(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C, int N){
    body<TM_, TN_, WM, WN, KSTEP, STAGES, PADA, PADB>(A, B, C, N);
}

__global__ void f2h(const float* __restrict__ src, __half* __restrict__ dst, long long n){
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) dst[i] = __float2half(src[i]);
}

struct Res { float ms; int regs; int blk; int thr; int smemKB; long long bytes; };

// bytes each matmul must pull from L2: blocks * K * (TM+TN) * 2
static long long bytesOf(int N, int TM, int TN){
    long long blocks = (long long)(N / TM) * (N / TN);
    return blocks * (long long)N * (long long)(TM + TN) * 2;
}

template<int TM_, int TN_, int WM, int WN, int KSTEP, int STAGES, int PADA, int PADB>
static Res bench(const __half* dA, const __half* dB, float* dC, int N){
    int threads = WM * WN * 32;
    dim3 blk_g(threads), grd(N / TN_, N / TM_);
    cudaDeviceProp p; chk(cudaGetDeviceProperties(&p, 0), "prop");

    k<TM_, TN_, WM, WN, KSTEP, STAGES, PADA, PADB><<<grd, blk_g>>>(dA, dB, dC, N);
    cudaError_t le = cudaPeekAtLastError();
    if (le != cudaSuccess){
        Res rr; rr.ms = -1.f; rr.regs = 0; rr.blk = 0; rr.thr = threads; rr.smemKB = 0; rr.bytes = 0;
        printf("    (launch failed: %s)\n", cudaGetErrorString(le));
        cudaGetLastError();
        return rr;
    }
    chk(cudaDeviceSynchronize(), "warm");

    cudaEvent_t s, e; chk(cudaEventCreate(&s), "ev"); chk(cudaEventCreate(&e), "ev");
    float best = 1e30f;
    for (int it = 0; it < 6; it++){
        chk(cudaEventRecord(s), "rec");
        k<TM_, TN_, WM, WN, KSTEP, STAGES, PADA, PADB><<<grd, blk_g>>>(dA, dB, dC, N);
        chk(cudaEventRecord(e), "rec");
        chk(cudaEventSynchronize(e), "sync");
        float ms = 0.f; chk(cudaEventElapsedTime(&ms, s, e), "elapsed");
        if (ms < best) best = ms;
    }
    chk(cudaEventDestroy(s), "d"); chk(cudaEventDestroy(e), "d");

    cudaFuncAttributes fa;
    chk(cudaFuncGetAttributes(&fa, (const void*)&k<TM_, TN_, WM, WN, KSTEP, STAGES, PADA, PADB>), "attr");
    int bps = p.regsPerMultiprocessor / (fa.numRegs * threads);
    int bpsS = p.sharedMemPerMultiprocessor / (int)fa.sharedSizeBytes;
    if (bpsS < bps) bps = bpsS;
    Res r; r.ms = best; r.regs = fa.numRegs; r.blk = bps; r.thr = threads;
    r.smemKB = (int)(fa.sharedSizeBytes / 1024);
    r.bytes = bytesOf(N, TM_, TN_);
    return r;
}

#define LINE(tag, TM, TN, WM, WN, KS, ST, PA, PB)   \
    do {                                    \
        Res r = bench<TM, TN, WM, WN, KS, ST, PA, PB>(dAh, dBh, dC, N); \
        double tf = r.ms > 0 ? 2.0 * (double)N * N * N / (r.ms * 1e9) : 0.0; \
        double GB = r.bytes / 1e9; \
        double gbs = r.ms > 0 ? GB / (r.ms / 1000.0) : 0.0; \
        double floorMs = GB / 0.410; \
        printf("  %-24s %3dx%-3d w%dx%-2d k%-2d s%d pad%d/%d | %6.2f ms  %6.2f TFLOP/s | %3d wrp %3d regs %d blk %2d KB | %5.2f GB %6.1f GB/s floor %5.2f ms\n", \
               tag, TM, TN, WM, WN, KS, ST, PA, PB, r.ms, tf, r.thr/32, r.regs, r.blk, r.smemKB, GB, gbs, floorMs); \
    } while (0)

template <int TM, int TN, int WM, int WN, int KS, int ST, int PA, int PB>
void check(const char* tag, __half* dAh, __half* dBh, float* dC, float* hC,
           float* hA, float* hB, int N, size_t bytesF, long long tot) {
    cudaMemset(dC, 0, bytesF);
    k<TM, TN, WM, WN, KS, ST, PA, PB><<<dim3(N / TN, N / TM), dim3(WM * WN * 32)>>>(dAh, dBh, dC, N);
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
    printf("  CHECK %-20s maxdiff/ref = %.5f  (%s)\n", tag, e, e < 1e-3 ? "OK" : "WRONG");
}

int main(int argc, char** argv){
    cudaDeviceProp p; chk(cudaGetDeviceProperties(&p, 0), "prop");
    printf("device: %s  SM=%d\n", p.name, p.multiProcessorCount);
    printf("ch24: block tile 128x128 -> 256x128, traffic 2.15 GB -> 1.61 GB\n\n");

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

    // ch25 profiler mode: exactly one launch per config, nothing else, so
    // ncu sees two clean kernels and no warm-up noise.
    if (argc > 1 && strcmp(argv[1], "prof") == 0){
        printf("prof mode: 1 launch per config, N=%d\n", N);
        k<128,128,4,4,16,3,0,16><<<dim3(N/128, N/128), dim3(512)>>>(dAh, dBh, dC, N);
        k<256, 64,4,2,16,4,0,16><<<dim3(N/64,  N/256), dim3(256)>>>(dAh, dBh, dC, N);
        chk(cudaDeviceSynchronize(), "prof");
        cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dAh); cudaFree(dBh);
        free(hA); free(hB); free(hC);
        return 0;
    }

    // reference points from previous chapters, measured on this machine
    LINE("ch19 best 128x128", 128, 128, 4, 2, 16, 3, 0, 16);
    LINE("ch18 base  128x128", 128, 128, 4, 4, 16, 3, 0, 16);

    // the chapter: 256x128, more warps, more reuse
    LINE("256x128 4x4 twe", 256, 128, 4, 4, 16, 3, 0, 16);
    LINE("256x128 4x4 padA", 256, 128, 4, 4, 16, 3, 16, 16);
    LINE("256x128 8x2 twe", 256, 128, 8, 2, 16, 3, 0, 16);
    LINE("256x128 2x8 twe", 256, 128, 2, 8, 16, 3, 0, 16);
    LINE("256x128 4x4 s2", 256, 128, 4, 4, 16, 2, 0, 16);
    LINE("256x128 4x4 s4", 256, 128, 4, 4, 16, 4, 0, 16);
    LINE("256x128 4x4 k32", 256, 128, 4, 4, 32, 2, 0, 16);

    // neighbouring shapes, for the trade curve
    LINE("256x64  4x2", 256, 64, 4, 2, 16, 3, 0, 16);
    LINE("128x256 4x4", 128, 256, 4, 4, 16, 3, 0, 16);

    // 256x64 kept its 2 blocks/SM -- sweep its neighbourhood
    LINE("256x64  4x2 s4", 256, 64, 4, 2, 16, 4, 0, 16);
    LINE("256x64  4x2 s2", 256, 64, 4, 2, 16, 2, 0, 16);
    LINE("256x64  4x2 k32", 256, 64, 4, 2, 32, 2, 0, 16);
    LINE("256x64  2x4", 256, 64, 2, 4, 16, 3, 0, 16);
    LINE("256x64  8x1 (8w)", 256, 64, 8, 1, 16, 3, 0, 16);
    LINE("256x64  8x2 (16w)", 256, 64, 8, 2, 16, 3, 0, 16);
    LINE("128x64  4x1 (4w)", 128, 64, 4, 1, 16, 3, 0, 16);

    for (int rep = 0; rep < 3; rep++)
        check<256,128,4,4,16,3,0,16>("256x128 4x4 rep", dAh, dBh, dC, hC, hA, hB, N, bytesF, tot);
    check<256,128,8,2,16,3,0,16>("256x128 8x2", dAh, dBh, dC, hC, hA, hB, N, bytesF, tot);
    check<256,64,4,2,16,3,0,16>("256x64 4x2", dAh, dBh, dC, hC, hA, hB, N, bytesF, tot);

    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dAh); cudaFree(dBh);
    free(hA); free(hB); free(hC);
    return 0;
}
