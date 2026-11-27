// gpu_matmul_reg8.cu  -- ch13 last step: 8x8 register blocking
// block tile 128x128, thread tile 8x8, 256 threads (16x16), k-step 8
// NOTE: pure ASCII only (nvcc reads .cu as codepage 936 -> non-ASCII becomes garbage)
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>

static void chk(cudaError_t e, const char* what){
    if (e != cudaSuccess){ printf("CUDA error %s: %s\n", what, cudaGetErrorString(e)); exit(1); }
}

#define TILE  128
#define KSTEP 8
#define TM    8
#define TN    8
#define PAD   4     /* padding to dodge bank conflicts (ch14 topic, used here) */

__global__ void mm_reg8(const float* __restrict__ A, const float* __restrict__ B,
                        float* __restrict__ C, int N){
    __shared__ float As[TILE][KSTEP + 1];   /* A panel stored as [m][k] (transposed on store) */
    __shared__ float Bs[KSTEP][TILE + PAD]; /* B panel stored as [k][n] */

    int tx = threadIdx.x;            /* 0..15  -> column group */
    int ty = threadIdx.y;            /* 0..15  -> row group    */
    int tid = ty * 16 + tx;          /* 0..255 */

    int row0 = blockIdx.y * TILE + ty * TM;
    int col0 = blockIdx.x * TILE + tx * TN;

    float acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; i++)
        #pragma unroll
        for (int j = 0; j < TN; j++) acc[i][j] = 0.f;

    int nk = N / KSTEP;
    for (int kb = 0; kb < nk; kb++){
        int k0 = kb * KSTEP;
        /* A panel: [m][k], m = 0..127 rows of the output tile, k = 0..7 chunk.
           map: k fastest -> consecutive threads read 8 consecutive floats (32B) */
        #pragma unroll
        for (int i = 0; i < 4; i++){
            int idx = tid + i * 256;
            int m_i = idx / KSTEP;          /* 0..127 */
            int k_i = idx % KSTEP;          /* 0..7   */
            As[m_i][k_i] = A[(long long)(blockIdx.y * TILE + m_i) * N + k0 + k_i];
        }
        /* B panel: [k][n], n = 0..127 columns of the output tile.
           map: n fastest -> consecutive threads read consecutive floats */
        #pragma unroll
        for (int i = 0; i < 4; i++){
            int idx = tid + i * 256;
            int k_i = idx / TILE;           /* 0..7   */
            int n_i = idx % TILE;           /* 0..127 */
            Bs[k_i][n_i] = B[(long long)(k0 + k_i) * N + blockIdx.x * TILE + n_i];
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < KSTEP; kk++){
            float a[TM], b[TN];
            #pragma unroll
            for (int i = 0; i < TM; i++) a[i] = As[ty * TM + i][kk];
            #pragma unroll
            for (int j = 0; j < TN; j++) b[j] = Bs[kk][tx * TN + j];
            #pragma unroll
            for (int i = 0; i < TM; i++)
                #pragma unroll
                for (int j = 0; j < TN; j++) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < TM; i++)
        #pragma unroll
        for (int j = 0; j < TN; j++)
            C[(row0 + i) * (long long)N + col0 + j] = acc[i][j];
}

__global__ void mm_naive(const float* __restrict__ A, const float* __restrict__ B,
                         float* __restrict__ C, int N){
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N && col < N){
        float s = 0.f;
        for (int k = 0; k < N; k++) s += A[row * (long long)N + k] * B[k * (long long)N + col];
        C[row * (long long)N + col] = s;
    }
}

static float bench(int which, const float* dA, const float* dB, float* dC, int N){
    cudaEvent_t s, e; chk(cudaEventCreate(&s), "ev"); chk(cudaEventCreate(&e), "ev");
    /* warmup: same launch shape as the timed run (reg8 needs N/TILE blocks) */
    if (which == 0){
        mm_reg8<<<dim3(N / TILE, N / TILE), dim3(16, 16)>>>(dA, dB, dC, N);
    } else {
        mm_naive<<<dim3((N + 15) / 16, (N + 15) / 16), dim3(16, 16)>>>(dA, dB, dC, N);
    }
    chk(cudaDeviceSynchronize(), "warm");

    float best = 1e30f;
    for (int it = 0; it < 5; it++){
        chk(cudaMemset(dC, 0, (size_t)N * N * sizeof(float)), "memset");
        chk(cudaEventRecord(s), "rec");
        if (which == 0){
            dim3 blk(16, 16), grd(N / TILE, N / TILE);
            mm_reg8<<<grd, blk>>>(dA, dB, dC, N);
        } else {
            dim3 blk(16, 16), grd((N + 15) / 16, (N + 15) / 16);
            mm_naive<<<grd, blk>>>(dA, dB, dC, N);
        }
        chk(cudaEventRecord(e), "rec");
        chk(cudaEventSynchronize(e), "sync");
        float ms = 0.f; chk(cudaEventElapsedTime(&ms, s, e), "elapsed");
        if (ms < best) best = ms;
    }
    chk(cudaEventDestroy(s), "d"); chk(cudaEventDestroy(e), "d");
    return best;
}

int main(){
    int dev = 0; cudaDeviceProp p; chk(cudaGetDeviceProperties(&p, dev), "prop");
    printf("device: %s  SM=%d  smem/block=%d  regs/SM=%d\n",
           p.name, p.multiProcessorCount, (int)p.sharedMemPerBlock, p.regsPerMultiprocessor);
    printf("tile=%d kstep=%d per-thread=%dx%d  threads=%d  pad=%d\n\n",
           TILE, KSTEP, TM, TN, 16 * 16, PAD);

    int sizes[3] = {1024, 2048, 4096};
    for (int s = 0; s < 3; s++){
        int N = sizes[s];
        size_t bytes = (size_t)N * N * sizeof(float);
        float *hA = (float*)malloc(bytes), *hB = (float*)malloc(bytes), *hC = (float*)malloc(bytes);
        for (int i = 0; i < N * N; i++){ hA[i] = (float)((i % 17) - 8) * 0.0625f; hB[i] = (float)((i % 13) - 6) * 0.125f; }

        float *dA, *dB, *dC;
        chk(cudaMalloc(&dA, bytes), "m"); chk(cudaMalloc(&dB, bytes), "m"); chk(cudaMalloc(&dC, bytes), "m");
        chk(cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice), "cp");
        chk(cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice), "cp");

        float t_nv = bench(1, dA, dB, dC, N);
        float t_r8 = bench(0, dA, dB, dC, N);

        chk(cudaMemcpy(hC, dC, bytes, cudaMemcpyDeviceToHost), "cp");
        /* reference on host in double */
        double maxdiff = 0.0, maxref = 0.0;
        int samples = 4096;        for (int q = 0; q < samples; q++){
            int idx = (int)((long long)q * 104729 % (N * (long long)N));
            int r = idx / N, c = idx % N;
            double ref = 0.0;
            for (int k = 0; k < N; k++) ref += (double)hA[r * N + k] * hB[k * N + c];
            double got = hC[idx];
            double d = fabs(got - ref);
            if (d > maxdiff) maxdiff = d;
            if (fabs(ref) > maxref) maxref = fabs(ref);
        }
        const char* verdict = (maxdiff <= 1e-2 * (maxref > 1 ? maxref : 1)) ? "match" : "WRONG";

        /* debug cells */
        {
            int cells[3][2] = {{0,0},{7,9},{N-1,N-1}};
            for (int q = 0; q < 3; q++){
                int r = cells[q][0], c = cells[q][1];
                double ref = 0.0;
                for (int k = 0; k < N; k++) ref += (double)hA[r * N + k] * hB[k * N + c];
                printf("        cell(%d,%d) gpu=%.5f ref=%.5f\n", r, c, hC[r * N + c], ref);
            }
        }

        double gf = 2.0 * (double)N * N * N / (t_r8 * 1e6);
        printf("N=%4d  naive=%8.2f ms  reg8=%8.2f ms  ratio=%5.2f  %s (maxdiff=%.4f rel)\n",
               N, t_nv, t_r8, t_nv / t_r8, verdict, maxdiff / (maxref > 1 ? maxref : 1));
        printf("        reg8 throughput: %.1f Gop/s   (2N^3 / t)\n", gf);

        cudaFree(dA); cudaFree(dB); cudaFree(dC);
        free(hA); free(hB); free(hC);
    }
    return 0;
}

