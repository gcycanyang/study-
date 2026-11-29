cmake_minimum_required(VERSION 3.29)
project(c)

set(CMAKE_CXX_STANDARD 20)

# ---- CUDA（第 10 章起）----
# RTX 4060 Laptop = Ada / sm_89；CUDA 工具链 12.4
set(CMAKE_CUDA_ARCHITECTURES 89)
enable_language(CUDA)
set(CMAKE_CUDA_STANDARD 17)

add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:/utf-8>)
add_executable(c aaa.c)
add_executable(ca cache_stride.cpp)
add_executable(cas matrix_scan.cpp)
add_executable(case transpose_block.cpp)
add_executable(caser transpose_sweep.cpp)
add_executable(caserv cache_conflict.cpp)
add_executable(cache_conflict2 cache_conflict2.cpp)

add_executable(latency_chase latency_chase.cpp)

add_executable(matmul_block matmul_block.cpp)
add_executable(matmul_sweep matmul_sweep.cpp)
add_executable(matmul_fp matmul_fp.cpp)
add_executable(bw_threads bandwidth_threads.cpp)
add_executable(false_sharing false_sharing.cpp)
add_executable(mm_threads matmul_parallel.cpp)

# ---- GPU 章 ----
add_executable(gpu_info gpu_info.cu)
add_executable(gpu_bw gpu_bandwidth.cu)

add_executable(gpu_coalesce gpu_coalesce.cu)
add_executable(gpu_latency gpu_latency.cu)
add_executable(gpu_occupancy gpu_occupancy.cu)
add_executable(gpu_matmul gpu_matmul.cu)
add_executable(gpu_matmul_unroll gpu_matmul_unroll.cu)
add_executable(gpu_matmul_reg gpu_matmul_reg.cu)
add_executable(gpu_matmul_reg8 gpu_matmul_reg8.cu)
add_executable(gpu_bank gpu_bank.cu)
add_executable(gpu_transpose_smem gpu_transpose_smem.cu)
add_executable(gpu_matmul_db gpu_matmul_db.cu)



add_executable(gpu_matmul_wmma gpu_matmul_wmma.cu)
add_executable(gpu_matmul_wmma_db gpu_matmul_wmma_db.cu)
add_executable(gpu_matmul_wmma_async gpu_matmul_wmma_async.cu)
add_executable(gpu_matmul_shape gpu_matmul_shape.cu)
add_executable(gpu_matmul_ablate gpu_matmul_ablate.cu)
add_executable(gpu_matmul_kstep gpu_matmul_kstep.cu)
add_executable(gpu_matmul_cublas gpu_matmul_cublas.cu)
target_link_libraries(gpu_matmul_cublas PRIVATE "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.4/lib/x64/cublas.lib")

add_executable(gpu_matmul_256x128 gpu_matmul_256x128.cu)

add_executable(gpu_matmul_cycles gpu_matmul_cycles.cu)
