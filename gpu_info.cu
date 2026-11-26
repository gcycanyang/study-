// gpu_info.cu  --  Chapter 10, G0: device query
// Goal: read out this GPU's "ledger parameters"; every later speedup ratio divides by them.
// Build: nvcc -O2 -arch=sm_89 gpu_info.cu -o gpu_info
// NOTE: keep output/comments ASCII-only (console codepage 936 garbles UTF-8 Chinese).

#include <cstdio>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  printf("[CUDA ERROR] %s : %s\n", #x, cudaGetErrorString(e)); return 1; } } while (0)

int main() {
    int dev = 0;
    CK(cudaGetDevice(&dev));

    cudaDeviceProp p{};
    CK(cudaGetDeviceProperties(&p, dev));

    // GDDR memory is double-data-rate: 2 transfers per clock.
    // CUDA reports the "command clock", so clock*bus/8 halves the real peak -> do NOT use it raw.
    double bw_half = (double)p.memoryClockRate * 1000.0 * (double)p.memoryBusWidth / 8.0 / 1e9;
    double bw_theory = bw_half * 2.0;

    printf("================ GPU INFO ================\n");
    printf("name                 : %s\n", p.name);
    printf("compute capability   : %d.%d\n", p.major, p.minor);
    printf("\n---- compute units ----\n");
    printf("SM count             : %d\n", p.multiProcessorCount);
    printf("warp size            : %d   (one warp = 32 threads, they move together)\n", p.warpSize);
    printf("max threads / SM     : %d\n", p.maxThreadsPerMultiProcessor);
    printf("max threads / block  : %d\n", p.maxThreadsPerBlock);
    printf("regs per SM          : %d   (4 bytes per register)\n", p.regsPerMultiprocessor);
    printf("regs per block       : %d\n", p.regsPerBlock);
    printf("shared mem / block   : %.0f KB\n", p.sharedMemPerBlock / 1024.0);
    printf("shared mem / SM      : %.0f KB   <-- GPU's small desk, even smaller than L1 48KB\n",
           p.sharedMemPerMultiprocessor / 1024.0);
    printf("L2 cache             : %.1f MB   (shared by the whole chip)\n", p.l2CacheSize / 1048576.0);
    printf("\n---- memory and bandwidth ----\n");
    printf("global mem total     : %.1f GB\n", p.totalGlobalMem / 1073741824.0);
    printf("mem clock rate       : %.2f MHz\n", p.memoryClockRate / 1000.0);
    printf("mem bus width        : %d bit\n", p.memoryBusWidth);
    printf("theoretical bandwidth: %.1f GB/s   <-- GDDR counts both edges\n", bw_theory);
    printf("  (naive clock*bus/8 = %.1f GB/s, that is the WRONG number for GDDR)\n", bw_half);
    printf("  compare with CPU measured 45.58 GB/s -> about %.1fx\n", bw_theory / 45.58);
    printf("\n---- clocks ----\n");
    printf("SM clock rate        : %.0f MHz\n", p.clockRate / 1000.0);
    printf("\n---- how many warps can one SM hold ----\n");
    printf("max warps / SM       = %d threads / %d = %d warps\n",
           p.maxThreadsPerMultiProcessor, p.warpSize,
           p.maxThreadsPerMultiProcessor / p.warpSize);
    printf("max warps on chip    = %d SM * %d = %d\n",
           p.multiProcessorCount,
           p.maxThreadsPerMultiProcessor / p.warpSize,
           p.multiProcessorCount * p.maxThreadsPerMultiProcessor / p.warpSize);
    printf("==========================================\n");
    return 0;
}
