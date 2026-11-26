cmake_minimum_required(VERSION 3.29)
project(c)

set(CMAKE_CXX_STANDARD 20)

add_compile_options("/utf-8")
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
