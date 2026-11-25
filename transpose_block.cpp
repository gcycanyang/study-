// transpose_block.cpp —— 矩阵转置：朴素版 vs 分块版
//
// 转置 = 把矩阵沿对角线翻个面，原来的"行"变成"列"。
//   dst[i][j] = src[j][i]
//
// 朴素版：写的时候是连续的，读的时候是一列一列跳着读 → 慢
// 分块版：一次只处理 32×32 的小方块，块内那 32 条 Cache Line 能被缓存反复用 → 快
//
// 必须用 Release（-O2），Ctrl+F5 运行。输出全英文，避免控制台乱码。

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

// 先用一个 4x4 的小例子，把"转置"长什么样打印出来
static void demo_4x4() {
    const int M = 4;
    int src[4][4] = {{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}, {13, 14, 15, 16}};
    int dst[4][4];

    for (int i = 0; i < M; ++i)
        for (int j = 0; j < M; ++j)
            dst[i][j] = src[j][i];   // 核心就这一句：行列互换

    std::cout << "src (original):\n";
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < M; ++j) std::cout << std::setw(4) << src[i][j];
        std::cout << "\n";
    }

    std::cout << "\ndst (transposed):  dst[i][j] = src[j][i]\n";
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < M; ++j) std::cout << std::setw(4) << dst[i][j];
        std::cout << "\n";
    }
    std::cout << "\n";
}

int main() {
    demo_4x4();

    constexpr std::size_t N = 4096;               // 4096 x 4096
    constexpr std::size_t B = 32;                 // 分块的边长
    const std::size_t SZ = N * N;                 // 16,777,216 个 int = 64 MB

    std::vector<int> src(SZ);
    for (std::size_t k = 0; k < SZ; ++k) src[k] = static_cast<int>(k % 97);

    std::vector<int> dst_plain(SZ, 0);
    std::vector<int> dst_block(SZ, 0);

    std::cout << "matrix = " << N << " x " << N
              << ", block = " << B << " x " << B
              << ", bytes = " << SZ * sizeof(int) / (1024 * 1024) << " MB\n\n";

    // ---------- 朴素版：i 在外层，j 在内层 ----------
    // 写 dst[i*N+j]：j 每次 +1 → 写是连续的
    // 读 src[j*N+i]：j 每次 +1 → 读要跨 N*4 = 16384 字节，每步一条新 Cache Line
    double best_plain = std::numeric_limits<double>::max();
    for (int round = 0; round < 3; ++round) {
        auto start = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < N; ++i) {
            for (std::size_t j = 0; j < N; ++j) {
                dst_plain[i * N + j] = src[j * N + i];
            }
        }
        auto end = std::chrono::steady_clock::now();
        best_plain = std::min(best_plain,
                              std::chrono::duration<double, std::milli>(end - start).count());
    }

    // ---------- 分块版：先切 32x32 的方块，块内再做转置 ----------
    // 一个块只涉及源矩阵的 32 条 Cache Line（32 * 64B = 2KB），能装进 L1
    // 所以同一块里，第 2 行、第 3 行……再读那 32 条 line 时是命中的，不用再去内存
    double best_block = std::numeric_limits<double>::max();
    for (int round = 0; round < 3; ++round) {
        auto start = std::chrono::steady_clock::now();
        for (std::size_t ii = 0; ii < N; ii += B) {
            for (std::size_t jj = 0; jj < N; jj += B) {
                for (std::size_t i = ii; i < ii + B; ++i) {
                    for (std::size_t j = jj; j < jj + B; ++j) {
                        dst_block[i * N + j] = src[j * N + i];
                    }
                }
            }
        }
        auto end = std::chrono::steady_clock::now();
        best_block = std::min(best_block,
                              std::chrono::duration<double, std::milli>(end - start).count());
    }

    // 校验两个结果是否完全一致（防止为了快而算错）
    bool same = std::equal(dst_plain.begin(), dst_plain.end(), dst_block.begin());

    const double bytes_moved = static_cast<double>(SZ) * sizeof(int) * 2.0;  // 读一次 + 写一次

    auto report = [&](const char* name, double ms) {
        double ns_per_elem = ms * 1e6 / static_cast<double>(SZ);
        double gbs = bytes_moved / (ms * 1e6);
        std::cout << std::left << std::setw(26) << name
                  << std::setw(12) << std::fixed << std::setprecision(2) << ms
                  << std::setw(14) << std::setprecision(3) << ns_per_elem
                  << std::setw(12) << std::setprecision(2) << gbs << "\n";
    };

    std::cout << std::left << std::setw(26) << "method"
              << std::setw(12) << "time(ms)"
              << std::setw(14) << "ns/element"
              << std::setw(12) << "GB/s(rd+wr)" << "\n";

    report("plain transpose", best_plain);
    report("blocked 32x32", best_block);

    std::cout << "\nresult identical: " << (same ? "YES" : "NO") << "\n";
    std::cout << "plain / blocked = " << std::fixed << std::setprecision(2)
              << best_plain / best_block << " x\n";
    return 0;
}
