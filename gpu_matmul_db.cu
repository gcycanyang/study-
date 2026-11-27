// gpu_matmul_db.cu -- reg8 baseline vs register-prefetch double buffering,
// plus a launch_bounds(256,2) variant to test the register/occupancy trade-off.
// pure ASCII only.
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
#define PAD   4

__global__ void mm_reg8(const float* __restrict__ A, const float* __restrict__ B,
                        float* __restrict__ C, int N){
    __shared__ float As[TILE][KSTEP + 1];
    __shared__ float Bs[KSTEP][TILE + PAD];

    int tx = threadIdx.x, ty = threadIdx.y;
    int tid = ty * 16 + tx;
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
        #pragma unroll
        for (int i = 0; i < 4; i++){
            int idx = tid + i * 256;
            As[idx / KSTEP][idx % KSTEP] = A[(long long)(blockIdx.y * TILE + idx / KSTEP) * N + k0 + idx % KSTEP];
        }
        #pragma unroll
        for (int i = 0; i < 4; i++){
            int idx = tid + i * 256;
            Bs[idx / TILE][idx % TILE] = B[(long long)(k0 + idx / TILE) * N + blockIdx.x * TILE + idx % TILE];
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

/* double buffered: prefetch the next k-panel into registers while computing */
__global__ void mm_reg8_db(const float* __restrict__ A, const float* __restrict__ B,
                           float* __restrict__ C, int N){
    __shared__ float As[TILE][KSTEP + 1];
    __shared__ float Bs[KSTEP][TILE + PAD];

    int tx = threadIdx.x, ty = threadIdx.y;
    int tid = ty * 16 + tx;
    int row0 = blockIdx.y * TILE + ty * TM;
    int col0 = blockIdx.x * TILE + tx * TN;

    float acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; i++)
        #pragma unroll
        for (int j = 0; j < TN; j++) acc[i][j] = 0.f;

    int nk = N / KSTEP;
    float ra[4], rb[4];
    #pragma unroll
    for (int i = 0; i < 4; i++){
        int idx = tid + i * 256;
        ra[i] = A[(long long)(blockIdx.y * TILE + idx / KSTEP) * N + idx % KSTEP];
    }
    #pragma unroll
    for (int i = 0; i < 4; i++){
        int idx = tid + i * 256;
        rb[i] = B[(long long)(idx / TILE) * N + blockIdx.x * TILE + idx % TILE];
    }

    for (int kb = 0; kb < nk; kb++){
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 4; i++){
            int idx = tid + i * 256;
            As[idx / KSTEP][idx % KSTEP] = ra[i];
        }
        #pragma unroll
        for (int i = 0; i < 4; i++){
            int idx = tid + i * 256;
            Bs[idx / TILE][idx % TILE] = rb[i];
        }
        __syncthreads();

        if (kb + 1 < nk){
            int k1 = (kb + 1) * KSTEP;
            #pragma unroll
            for (int i = 0; i < 4; i++){
                int idx = tid + i * 256;
                ra[i] = A[(long long)(blockIdx.y * TILE + idx / KSTEP) * N + k1 + idx % KSTEP];
            }
            #pragma unroll
            for (int i = 0; i < 4; i++){
                int idx = tid + i * 256;
                rb[i] = B[(long long)(k1 + idx / TILE) * N + blockIdx.x * TILE + idx % TILE];
            }
        }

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
    }

    #pragma unroll
    for (int i = 0; i < TM; i++)
        #pragma unroll
        for (int j = 0; j < TN; j++)
            C[(row0 + i) * (long long)N + col0 + j] = acc[i][j];
}

/* same as db but tell the compiler to keep 2 blocks per SM (registers get capped) */
__global__ void __launch_bounds__(256, 2)
mm_reg8_db_lb(const float* __restrict__ A, const float* __restrict__ B,
              float* __restrict__ C, int N){
    __shared__ float As[TILE][KSTEP + 1];
    __shared__ float Bs[KSTEP][TILE + PAD];
    int tx = threadIdx.x, ty = threadIdx.y;
    int tid = ty * 16 + tx;
    int row0 = blockIdx.y * TILE + ty * TM;
    int col0 = blockIdx.x * TILE + tx * TN;
    float acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; i++)
        #pragma unroll
        for (int j = 0; j < TN; j++) acc[i][j] = 0.f;
    int nk = N / KSTEP;
    float ra[4], rb[4];
    #pragma unroll
    for (int i = 0; i < 4; i++){
        int idx = tid + i * 256;
        ra[i] = A[(long long)(blockIdx.y * TILE + idx / KSTEP) * N + idx % KSTEP];
    }
    #pragma unroll
    for (int i = 0; i < 4; i++){
        int idx = tid + i * 256;
        rb[i] = B[(long long)(idx / TILE) * N + blockIdx.x * TILE + idx % TILE];
    }
    for (int kb = 0; kb < nk; kb++){
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 4; i++){
            int idx = tid + i * 256;
            As[idx / KSTEP][idx % KSTEP] = ra[i];
        }
        #pragma unroll
        for (int i = 0; i < 4; i++){
            int idx = tid + i * 256;
            Bs[idx / TILE][idx % TILE] = rb[i];
        }
        __syncthreads();
        if (kb + 1 < nk){
            int k1 = (kb + 1) * KSTEP;
            #pragma unroll
            for (int i = 0; i < 4; i++){
                int idx = tid + i * 256;
                ra[i] = A[(long long)(blockIdx.y * TILE + idx / KSTEP) * N + k1 + idx % KSTEP];
            }
            #pragma unroll
            for (int i = 0; i < 4; i++){
                int idx = tid + i * 256;
                rb[i] = B[(long long)(k1 + idx / TILE) * N + blockIdx.x * TILE + idx % TILE];
            }
        }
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
    }
    #pragma unroll
    for (int i = 0; i < TM; i++)
        #pragma unroll
        for (int j = 0; j < TN; j++)
            C[(row0 + i) * (long long)N + col0 + j] = acc[i][j];
}

static float bench(int which, const float* dA, const float* dB, float* dC, int N){
    cudaEvent_t s, e; chk(cudaEventCreate(&s), "ev"); chk(cudaEventCreate(&e), "ev");
    dim3 blk(16, 16), grd(N / TILE, N / TILE);
    float best = 1e30f;
    for (int it = 0; it < 6; it++){
        chk(cudaMemset(dC, 0, (size_t)N * N * sizeof(float)), "memset");
        chk(cudaEventRecord(s), "rec");
        if (which == 0)      mm_reg8<<<grd, blk>>>(dA, dB, dC, N);
        else if (which == 1) mm_reg8_db<<<grd, blk>>>(dA, dB, dC, N);
        else                 mm_reg8_db_lb<<<grd, blk>>>(dA, dB, dC, N);
        chk(cudaEventRecord(e), "rec");
        chk(cudaEventSynchronize(e), "sync");
        float ms = 0.f; chk(cudaEventElapsedTime(&ms, s, e), "elapsed");
        if (ms < best) best = ms;
    }
    chk(cudaEventDestroy(s), "d"); chk(cudaEventDestroy(e), "d");
    return best;
}

int main(){
    cudaDeviceProp p; chk(cudaGetDeviceProperties(&p, 0), "prop");
    printf("device: %s  SM=%d  regs/SM=%d\n\n", p.name, p.multiProcessorCount, p.regsPerMultiprocessor);

    int N = 4096;
    size_t bytes = (size_t)N * N * sizeof(float);
    float *hA = (float*)malloc(bytes), *hB = (float*)malloc(bytes);
    for (int i = 0; i < N * N; i++){ hA[i] = (float)((i % 17) - 8) * 0.0625f; hB[i] = (float)((i % 13) - 6) * 0.125f; }
    float *dA, *dB, *dC;
    chk(cudaMalloc(&dA, bytes), "m"); chk(cudaMalloc(&dB, bytes), "m"); chk(cudaMalloc(&dC, bytes), "m");
    chk(cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice), "cp");
    chk(cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice), "cp");

    float t0 = bench(0, dA, dB, dC, N);
    float t1 = bench(1, dA, dB, dC, N);
    float t2 = bench(2, dA, dB, dC, N);

    printf("N=%d  (compute floor 17.6 ms)\n", N);
    printf("  reg8             single buffer : %7.2f ms   %.2f TFLOP/s\n", t0, 2.0*(double)N*N*N/(t0*1e9));
    printf("  reg8 + prefetch  double buffer : %7.2f ms   %.2f TFLOP/s   %.2fx vs reg8\n", t1, 2.0*(double)N*N*N/(t1*1e9), t0/t1);
    printf("  db + launch_bounds(256,2)      : %7.2f ms   %.2f TFLOP/s   %.2fx vs reg8\n", t2, 2.0*(double)N*N*N/(t2*1e9), t0/t2);

    cudaFuncAttributes fa1, fa2, fa3;
    chk(cudaFuncGetAttributes(&fa1, (const void*)mm_reg8), "attr");
    chk(cudaFuncGetAttributes(&fa2, (const void*)mm_reg8_db), "attr");
    chk(cudaFuncGetAttributes(&fa3, (const void*)mm_reg8_db_lb), "attr");
    printf("\n  regs/thread: reg8=%d  db=%d  db_lb=%d\n", fa1.numRegs, fa2.numRegs, fa3.numRegs);
    printf("  blocks/SM (reg-limited): reg8=%d  db=%d  db_lb=%d  -> warps %d / %d / %d\n",
           p.regsPerMultiprocessor/(fa1.numRegs*256),
           p.regsPerMultiprocessor/(fa2.numRegs*256),
           p.regsPerMultiprocessor/(fa3.numRegs*256),
           8*p.regsPerMultiprocessor/(fa1.numRegs*256),
           8*p.regsPerMultiprocessor/(fa2.numRegs*256),
           8*p.regsPerMultiprocessor/(fa3.numRegs*256));
    printf("  spill (local memory): db=%d B  db_lb=%d B\n", (int)fa2.localSizeBytes, (int)fa3.localSizeBytes);

    float* hC = (float*)malloc(bytes);
    mm_reg8_db<<<dim3(N/TILE, N/TILE), dim3(16,16)>>>(dA, dB, dC, N);
    chk(cudaDeviceSynchronize(), "sync");
    chk(cudaMemcpy(hC, dC, bytes, cudaMemcpyDeviceToHost), "cp");
    double maxdiff = 0.0, maxref = 0.0;
    for (int q = 0; q < 2048; q++){
        int idx = (int)((long long)q * 97423 % ((long long)N * N));
        int r = idx / N, c = idx % N;
        double ref = 0.0;
        for (int k = 0; k < N; k++) ref += (double)hA[r * N + k] * hB[k * N + c];
        double d = fabs(hC[idx] - ref);
        if (d > maxdiff) maxdiff = d;
        if (fabs(ref) > maxref) maxref = fabs(ref);
    }
    printf("  correctness (db vs double ref): maxdiff/ref = %.5f\n", maxdiff/(maxref > 1 ? maxref : 1));

    cudaFree(dA); cudaFree(dB); cudaFree(dC); free(hA); free(hB); free(hC);
    return 0;
}
