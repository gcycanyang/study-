// gpu_transpose_smem.cu -- ch14 part 2: shared-memory transpose, tile width 32 vs 33 vs 36
// pure ASCII only.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>

static void chk(cudaError_t e, const char* what){
    if (e != cudaSuccess){ printf("CUDA error %s: %s\n", what, cudaGetErrorString(e)); exit(1); }
}

#define T 32

/* baseline: read a column, write a row (uncoalesced on one side) */
__global__ void tr_naive(const float* __restrict__ in, float* __restrict__ out, int N){
    int r = blockIdx.y * T + threadIdx.y;
    int c = blockIdx.x * T + threadIdx.x;
    out[c * (long long)N + r] = in[r * (long long)N + c];
}

/* shared-memory tile of width W words. W == 32 -> every row starts at bank 0 */
template<int W>
__global__ void tr_smem(const float* __restrict__ in, float* __restrict__ out, int N){
    __shared__ float tile[T][W];
    int r = blockIdx.y * T + threadIdx.y;
    int c = blockIdx.x * T + threadIdx.x;

    tile[threadIdx.y][threadIdx.x] = in[r * (long long)N + c];   /* coalesced read, conflict-free store */
    __syncthreads();

    int r2 = blockIdx.x * T + threadIdx.y;
    int c2 = blockIdx.y * T + threadIdx.x;
    out[r2 * (long long)N + c2] = tile[threadIdx.x][threadIdx.y]; /* the conflicted read lives here */
}

static float bench(int which, const float* dIn, float* dOut, int N){
    cudaEvent_t s, e; chk(cudaEventCreate(&s), "ev"); chk(cudaEventCreate(&e), "ev");
    dim3 blk(T, T), grd(N / T, N / T);
    float best = 1e30f;
    for (int it = 0; it < 6; it++){
        chk(cudaEventRecord(s), "rec");
        if (which == 0) tr_naive<<<grd, blk>>>(dIn, dOut, N);
        else if (which == 1) tr_smem<32><<<grd, blk>>>(dIn, dOut, N);
        else if (which == 2) tr_smem<33><<<grd, blk>>>(dIn, dOut, N);
        else tr_smem<36><<<grd, blk>>>(dIn, dOut, N);
        chk(cudaEventRecord(e), "rec");
        chk(cudaEventSynchronize(e), "sync");
        float ms = 0.f; chk(cudaEventElapsedTime(&ms, s, e), "elapsed");
        if (ms < best) best = ms;
    }
    chk(cudaEventDestroy(s), "d"); chk(cudaEventDestroy(e), "d");
    return best;
}

int main(){
    int N = 4096;
    size_t bytes = (size_t)N * N * sizeof(float);
    float *hIn = (float*)malloc(bytes), *hOut = (float*)malloc(bytes);
    for (int i = 0; i < N * N; i++) hIn[i] = (float)(i % 1000) * 0.001f;

    float *dIn, *dOut;
    chk(cudaMalloc(&dIn, bytes), "m"); chk(cudaMalloc(&dOut, bytes), "m");
    chk(cudaMemcpy(dIn, hIn, bytes, cudaMemcpyHostToDevice), "cp");

    const char* names[4] = {"naive (no smem)", "smem 32x32 (W=32)", "smem 32x33 (W=33)", "smem 32x36 (W=36/PAD4)"};
    float res[4];
    for (int w = 0; w < 4; w++) res[w] = bench(w, dIn, dOut, N);

    printf("transpose N=%d  (float, %d MB read + %d MB write)\n\n", N, (int)(bytes >> 20), (int)(bytes >> 20));
    printf("%-22s %-10s %-10s %-8s\n", "version", "ms", "GB/s", "vs naive");
    for (int w = 0; w < 4; w++){
        double gbs = 2.0 * (double)bytes / (res[w] * 1e6);
        printf("%-22s %-10.2f %-10.1f %-8.2f\n", names[w], res[w], gbs, res[0] / res[w]);
    }
    printf("\nW=33 vs W=32 : %.2fx faster\n", res[1] / res[2]);
    printf("W=36 vs W=32 : %.2fx faster\n", res[1] / res[3]);

    /* correctness: compare the W=33 output against the naive one, 4096 sampled cells */
    float* hRef = (float*)malloc(bytes); float* hGot = (float*)malloc(bytes);
    tr_naive<<<dim3(N/T, N/T), dim3(T, T)>>>(dIn, dOut, N);
    chk(cudaDeviceSynchronize(), "sync"); chk(cudaMemcpy(hRef, dOut, bytes, cudaMemcpyDeviceToHost), "cp");
    tr_smem<33><<<dim3(N/T, N/T), dim3(T, T)>>>(dIn, dOut, N);
    chk(cudaDeviceSynchronize(), "sync"); chk(cudaMemcpy(hGot, dOut, bytes, cudaMemcpyDeviceToHost), "cp");
    int bad = 0;
    for (int q = 0; q < 4096; q++){
        int idx = (int)((long long)q * 104729 % ((long long)N * N));
        if (fabs(hRef[idx] - hGot[idx]) > 1e-6f) bad++;
    }
    printf("correctness: %d / 4096 sampled cells differ\n", bad);

    cudaFree(dIn); cudaFree(dOut); free(hIn); free(hOut); free(hRef); free(hGot);
    return 0;
}
