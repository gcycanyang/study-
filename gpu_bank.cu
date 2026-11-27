// gpu_bank.cu -- ch14: shared-memory bank conflicts, stride sweep + one-word padding
// pure ASCII only.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>

static void chk(cudaError_t e, const char* what){
    if (e != cudaSuccess){ printf("CUDA error %s: %s\n", what, cudaGetErrorString(e)); exit(1); }
}

#define MAXS 40          /* max stride words in the buffer */
#define BUF  (32 * MAXS + 8)
#define UNROLL 8         /* loads per loop iteration, amortise loop overhead */

/* one warp per block: 32 threads read smem[tid*stride + k], k = 0..7.
   cycles are counted inside the kernel with clock64() */
__global__ void bank_bench(float* sink, unsigned long long* out, int stride, int iters){
    __shared__ float sm[BUF];
    int tid = threadIdx.x;
    for (int i = tid; i < BUF; i += 32) sm[i] = (float)i * 0.5f;
    __syncthreads();

    float acc[UNROLL];
    #pragma unroll
    for (int k = 0; k < UNROLL; k++) acc[k] = 0.f;

    volatile float* vsm = sm;      /* volatile: stop nvcc hoisting the loads out of the loop */
    unsigned long long t0 = clock64();
    for (int it = 0; it < iters; it++){
        #pragma unroll
        for (int k = 0; k < UNROLL; k++) acc[k] += vsm[tid * stride + k + ((it * 8) & 127)];
    }
    unsigned long long t1 = clock64();

    /* keep the loads alive */
    float s = 0.f;
    #pragma unroll
    for (int k = 0; k < UNROLL; k++) s += acc[k];
    if (s == 12345.678f) out[0] = 1;          /* never true */
    out[blockIdx.x] = t1 - t0;
}

int main(){
    cudaDeviceProp p; chk(cudaGetDeviceProperties(&p, 0), "prop");
    printf("device: %s  SM=%d  clock=%.3f GHz  smem/block=%d\n\n",
           p.name, p.multiProcessorCount, p.clockRate / 1e6, (int)p.sharedMemPerBlock);

    const int ITERS = 20000;
    int strides[9] = {1, 2, 4, 8, 16, 24, 31, 32, 33};
    int nb = 24;                               /* one warp per block, 24 blocks = 1 per SM */

    unsigned long long* dOut; chk(cudaMalloc(&dOut, nb * sizeof(unsigned long long)), "m");
    float* dSink; chk(cudaMalloc(&dSink, nb * sizeof(float)), "m");
    unsigned long long* hOut = (unsigned long long*)malloc(nb * sizeof(unsigned long long));

    printf("%-8s %-14s %-12s %-8s %s\n", "stride", "cycles/access", "ns/access", "ratio", "note");
    double base = 0.0;
    for (int si = 0; si < 9; si++){
        int stride = strides[si];
        /* warmup */
        bank_bench<<<nb, 32>>>(dSink, dOut, stride, 1000);
        chk(cudaDeviceSynchronize(), "warm");

        chk(cudaMemset(dOut, 0, nb * sizeof(unsigned long long)), "memset");
        bank_bench<<<nb, 32>>>(dSink, dOut, stride, ITERS);
        chk(cudaDeviceSynchronize(), "run");
        chk(cudaMemcpy(hOut, dOut, nb * sizeof(unsigned long long), cudaMemcpyDeviceToHost), "cp");

        unsigned long long mx = 0;
        for (int b = 1; b < nb; b++) if (hOut[b] > mx) mx = hOut[b];
        double cyc = (double)mx / (ITERS * UNROLL);          /* cycles per load */
        double ghz = p.clockRate / 1e6;
        double ns = cyc / ghz;
        if (si == 0) base = cyc;
        const char* note = "";
        if (stride == 1) note = "all 32 banks, 1 per bank";
        else if (stride == 32) note = "all threads hit bank 0 (32-way)";
        else if (stride == 33) note = "pad 1 word: bank = (32*tid+tid) % 32 = tid";
        else note = "stride s -> 32/gcd(s,32) banks used";
        printf("%-8d %-14.2f %-12.2f %-8.2f %s\n", stride, cyc, ns, cyc / base, note);
    }

    /* 5-run repeat on the worst case, to show it is stable */
    printf("\nrepeat stride 32 five times (cycles/access):\n");
    for (int r = 0; r < 5; r++){
        chk(cudaMemset(dOut, 0, nb * sizeof(unsigned long long)), "memset");
        bank_bench<<<nb, 32>>>(dSink, dOut, 32, ITERS);
        chk(cudaDeviceSynchronize(), "run");
        chk(cudaMemcpy(hOut, dOut, nb * sizeof(unsigned long long), cudaMemcpyDeviceToHost), "cp");
        unsigned long long mx = 0;
        for (int b = 1; b < nb; b++) if (hOut[b] > mx) mx = hOut[b];
        printf("  %.2f\n", (double)mx / (ITERS * UNROLL));
    }

    cudaFree(dOut); cudaFree(dSink); free(hOut);
    return 0;
}



