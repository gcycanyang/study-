// transpose_sweep.cpp —— 块边长扫描：32 是不是最优？
//
// 同一个转置任务，只改块边长 B，看时间怎么变。
// B 太小 → 块内复用次数不够；B 太大 → 工作集超过 L2/L1，盒子还没用满就被挤走。
// 中间那个"最低点"就是你这台机器的甜点。

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

int main() {
    constexpr std::size_t N = 4096;
    const std::size_t SZ = N * N;

    std::vector<int> src(SZ);
    for (std::size_t k = 0; k < SZ; ++k) src[k] = static_cast<int>(k % 97);
    std::vector<int> dst(SZ, 0);

    std::cout << "transpose " << N << " x " << N << ", block sweep (min of 3 rounds)\n\n";
    std::cout << std::left << std::setw(14) << "block"
              << std::setw(12) << "time(ms)"
              << std::setw(14) << "ns/element"
              << std::setw(12) << "GB/s(rd+wr)" << "\n";

    const std::size_t blocks[] = {8, 16, 32, 64, 128, 256};

    for (std::size_t B : blocks) {
        double best = std::numeric_limits<double>::max();

        for (int round = 0; round < 3; ++round) {
            auto start = std::chrono::steady_clock::now();
            for (std::size_t ii = 0; ii < N; ii += B) {
                for (std::size_t jj = 0; jj < N; jj += B) {
                    const std::size_t i_end = std::min(ii + B, N);
                    const std::size_t j_end = std::min(jj + B, N);
                    for (std::size_t i = ii; i < i_end; ++i) {
                        for (std::size_t j = jj; j < j_end; ++j) {
                            dst[i * N + j] = src[j * N + i];
                        }
                    }
                }
            }
            auto end = std::chrono::steady_clock::now();
            best = std::min(best, std::chrono::duration<double, std::milli>(end - start).count());
        }

        const double bytes_moved = static_cast<double>(SZ) * sizeof(int) * 2.0;

        std::cout << std::left << std::setw(14) << B
                  << std::setw(12) << std::fixed << std::setprecision(2) << best
                  << std::setw(14) << std::setprecision(3) << (best * 1e6 / static_cast<double>(SZ))
                  << std::setw(12) << std::setprecision(2) << (bytes_moved / (best * 1e6))
                  << "\n";
    }

    std::cout << "\n(relative to B=32: lower time = better block size)\n";
    return 0;
}
