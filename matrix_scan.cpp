// matrix_scan.cpp —— 同一个数组，按行扫 vs 按列扫
//
// 两段代码做的事情完全一样：把 4000×4000 个 int 全部加一遍，结果必然都是 16,000,000。
// 唯一不同的是"谁在内层循环"，也就是访问顺序。
//
// 必须用 Release 跑，用 Ctrl+F5（不要用调试运行）。

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

int main() {
    constexpr std::size_t N = 4000;                 // 4000 × 4000
    constexpr std::size_t TOTAL = N * N;            // 1600 万个 int = 64 MB
    constexpr std::size_t ELEM_BYTES = sizeof(int);

    std::vector<int> a(TOTAL, 1);

    std::cout << "matrix = " << N << " x " << N
              << ", total bytes = " << TOTAL * ELEM_BYTES / (1024 * 1024) << " MB\n\n";

    // ---------- 按行扫：i 在外层，j 在内层 ----------
    // 内存里第 i 行的数据是连续的，j 每次 +1 就是地址 +4 字节 → 连续访问
    double best_rows = std::numeric_limits<double>::max();
    std::uint64_t sink1 = 0;
    for (int round = 0; round < 3; ++round) {
        std::uint64_t sum = 0;
        auto start = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < N; ++i) {
            for (std::size_t j = 0; j < N; ++j) {
                sum += a[i * N + j];
            }
        }
        auto end = std::chrono::steady_clock::now();
        sink1 = sum;
        best_rows = std::min(best_rows,
                             std::chrono::duration<double, std::milli>(end - start).count());
    }

    // ---------- 按列扫：j 在外层，i 在内层 ----------
    // i 每次 +1 = 地址 + N*4 字节 = +16000 字节 → 每步跨过 250 条 Cache Line
    double best_cols = std::numeric_limits<double>::max();
    std::uint64_t sink2 = 0;
    for (int round = 0; round < 3; ++round) {
        std::uint64_t sum = 0;
        auto start = std::chrono::steady_clock::now();
        for (std::size_t j = 0; j < N; ++j) {
            for (std::size_t i = 0; i < N; ++i) {
                sum += a[i * N + j];
            }
        }
        auto end = std::chrono::steady_clock::now();
        sink2 = sum;
        best_cols = std::min(best_cols,
                             std::chrono::duration<double, std::milli>(end - start).count());
    }

    auto report = [&](const char* name, double ms, std::uint64_t sum) {
        double ns_per_elem = ms * 1e6 / static_cast<double>(TOTAL);
        double gbs = static_cast<double>(TOTAL) * ELEM_BYTES / (ms * 1e6);
        std::cout << std::left << std::setw(22) << name
                  << std::setw(12) << std::fixed << std::setprecision(2) << ms
                  << std::setw(14) << std::setprecision(3) << ns_per_elem
                  << std::setw(12) << std::setprecision(2) << gbs
                  << "sum = " << sum << "\n";
    };

    std::cout << std::left << std::setw(22) << "扫描方式"
              << std::setw(12) << "time(ms)"
              << std::setw(14) << "ns/element"
              << std::setw(12) << "GB/s" << "\n";

    report("row-major (按行)", best_rows, sink1);
    report("column-major (按列)", best_cols, sink2);

    std::cout << "\n按列 / 按行 = " << std::fixed << std::setprecision(2)
              << best_cols / best_rows << " 倍\n";
    return 0;
}
