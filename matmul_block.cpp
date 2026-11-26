// matmul_block.cpp —— 矩阵乘法：三种循环顺序，同一个结果
//
// C = A × B，N = 1024，1G 次乘加。
// 三个版本的区别只有"谁在最内层"，也就是读写顺序：
//   1) i-j-k  最经典写法：A 按行读（连续），B 按列读（每步跨 4096 字节）→ 慢
//   2) i-k-j  交换 j 和 k：A 和 B 都按行读，C 的一行留在缓存里反复加 → 快
//   3) blocked 在 i-k-j 外面再套 64×64 的分块 → 最适合大矩阵 / GPU
//
// 三个版本的 C 必须完全一致（程序会逐字节比对）。
// 用 Release 跑，Ctrl+F5。

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

int main() {
    constexpr std::size_t N = 1024;
    constexpr std::size_t SZ = N * N;
    constexpr std::size_t B = 64;         // 分块边长

    std::vector<int> A(SZ), Bm(SZ), C1(SZ, 0), C2(SZ, 0), C3(SZ, 0);

    // 初值都取小数字，保证 int 求和不溢出
    for (std::size_t i = 0; i < SZ; ++i) {
        A[i]  = static_cast<int>(i % 7) + 1;
        Bm[i] = static_cast<int>(i % 5) + 1;
    }

    std::cout << "matmul C = A x B, N = " << N
              << ", ops = " << static_cast<double>(N) * N * N / 1e9 << " G\n\n";
    std::cout << std::left << std::setw(26) << "version"
              << std::setw(12) << "time(ms)"
              << std::setw(14) << "ns/op"
              << "Gop/s" << "\n";

    // ---------- 版本 1：i-j-k，B 按列读 ----------
    // 最内层 k 变化 → B[k*N+j] 每次跨 N*4 = 4096 字节，一条新 Cache Line 只用 4 字节
    double t1 = 0.0;
    {
        auto start = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < N; ++i) {
            for (std::size_t j = 0; j < N; ++j) {
                long long s = 0;
                for (std::size_t k = 0; k < N; ++k) {
                    s += static_cast<long long>(A[i * N + k]) * Bm[k * N + j];
                }
                C1[i * N + j] = static_cast<int>(s);
            }
        }
        auto end = std::chrono::steady_clock::now();
        t1 = std::chrono::duration<double, std::milli>(end - start).count();
    }

    // ---------- 版本 2：i-k-j，A、B 都按行读 ----------
    // 最内层 j 变化 → B[k*N+j] 连续、C[i*N+j] 连续；A[i*N+k] 在外层只取一次
    double t2 = 0.0;
    {
        auto start = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < N; ++i) {
            for (std::size_t k = 0; k < N; ++k) {
                const int a = A[i * N + k];
                for (std::size_t j = 0; j < N; ++j) {
                    C2[i * N + j] += a * Bm[k * N + j];
                }
            }
        }
        auto end = std::chrono::steady_clock::now();
        t2 = std::chrono::duration<double, std::milli>(end - start).count();
    }

    // ---------- 版本 3：i-k-j + 64×64 分块 ----------
    // 一次只让 A 的一块、B 的一块、C 的一块同时待在缓存里
    double t3 = 0.0;
    {
        auto start = std::chrono::steady_clock::now();
        for (std::size_t ii = 0; ii < N; ii += B) {
            for (std::size_t kk = 0; kk < N; kk += B) {
                for (std::size_t jj = 0; jj < N; jj += B) {
                    const std::size_t i_end = std::min(ii + B, N);
                    const std::size_t k_end = std::min(kk + B, N);
                    const std::size_t j_end = std::min(jj + B, N);
                    for (std::size_t i = ii; i < i_end; ++i) {
                        for (std::size_t k = kk; k < k_end; ++k) {
                            const int a = A[i * N + k];
                            for (std::size_t j = jj; j < j_end; ++j) {
                                C3[i * N + j] += a * Bm[k * N + j];
                            }
                        }
                    }
                }
            }
        }
        auto end = std::chrono::steady_clock::now();
        t3 = std::chrono::duration<double, std::milli>(end - start).count();
    }

    const bool same12 = std::equal(C1.begin(), C1.end(), C2.begin());
    const bool same13 = std::equal(C1.begin(), C1.end(), C3.begin());

    auto report = [&](const char* name, double ms) {
        const double ops = static_cast<double>(N) * N * N;
        std::cout << std::left << std::setw(26) << name
                  << std::setw(12) << std::fixed << std::setprecision(2) << ms
                  << std::setw(14) << std::setprecision(3) << (ms * 1e6 / ops)
                  << std::setprecision(2) << (ops / (ms * 1e6)) << "\n";
    };

    report("1) i-j-k (B column)", t1);
    report("2) i-k-j (both row)", t2);
    report("3) blocked 64 (i-k-j)", t3);

    std::cout << "\nresult identical (1 vs 2): " << (same12 ? "YES" : "NO");
    std::cout << "  (1 vs 3): " << (same13 ? "YES" : "NO") << "\n";
    std::cout << "speedup 1/2 = " << std::fixed << std::setprecision(2) << (t1 / t2)
              << " x   ,   1/3 = " << (t1 / t3) << " x\n";
    return 0;
}
