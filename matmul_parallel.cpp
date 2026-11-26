// matmul_parallel.cpp —— 多核能救矩阵乘法吗？
//
// 你已经量出三件事：
//   ① i-j-k 单线程慢（每步跨一条 line，被 L2 延迟拖住）
//   ② i-k-j 单线程快（连续访问 + 向量化，撞算力墙）
//   ③ 单核能用的内存带宽只有约 15 GB/s，四个核以后整机顶在 45 GB/s
//
// 这一课把三个内核直接切到多线程上：**只切 i 行**，每个线程算自己那段 C，
// 线程之间互不写同一块内存（所以不会出现上一课的 false sharing）。
//
// 要验证的预言（先记下来，跑完对账）：
//   · i-j-k 的并行加速比应该**不错**（它单线程被"延迟"坑，多核等于多堆 MLP）
//   · i-k-j / blocked 的并行加速比应该**很差**（它们单线程已经顶在带宽/算力上，加核无处可加）
//   · 换句话说：**慢的代码，往往并行收益更大；快的代码，加了核也没用**
//
// 规模用 N = 1024（N=2048 的 i-j-k 单线程要跑 60 秒，不适合做扫描）。
// 用 Release 跑，Ctrl+F5。全程约 12 秒。

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;

// ---------- i-j-k 的某一段行 ----------
static void ijk_rows(const int* A, const int* B, int* C, std::size_t N,
                     std::size_t i0, std::size_t i1) {
    for (std::size_t i = i0; i < i1; ++i) {
        const int* arow = A + i * N;
        for (std::size_t j = 0; j < N; ++j) {
            long long s = 0;
            for (std::size_t k = 0; k < N; ++k) s += static_cast<long long>(arow[k]) * B[k * N + j];
            C[i * N + j] = static_cast<int>(s);
        }
    }
}

// ---------- i-k-j 的某一段行 ----------
static void ikj_rows(const int* A, const int* B, int* C, std::size_t N,
                     std::size_t i0, std::size_t i1) {
    for (std::size_t i = i0; i < i1; ++i) {
        int* crow = C + i * N;
        const int* arow = A + i * N;
        for (std::size_t k = 0; k < N; ++k) {
            const int a = arow[k];
            const int* brow = B + k * N;
            for (std::size_t j = 0; j < N; ++j) crow[j] += a * brow[j];
        }
    }
}

// ---------- blocked 的某一段行（ii 在 [i0, i1) 之间按 BS 推进）----------
static void blocked_rows(const int* A, const int* B, int* C, std::size_t N,
                         std::size_t i0, std::size_t i1, std::size_t BS) {
    for (std::size_t ii = i0; ii < i1; ii += BS) {
        const std::size_t i_end = std::min(ii + BS, i1);
        for (std::size_t kk = 0; kk < N; kk += BS) {
            const std::size_t k_end = std::min(kk + BS, N);
            for (std::size_t jj = 0; jj < N; jj += BS) {
                const std::size_t j_end = std::min(jj + BS, N);
                for (std::size_t i = ii; i < i_end; ++i) {
                    int* crow = C + i * N + jj;
                    const int* arow = A + i * N;
                    for (std::size_t k = kk; k < k_end; ++k) {
                        const int a = arow[k];
                        const int* brow = B + k * N + jj;
                        for (std::size_t j = 0; j < j_end - jj; ++j) crow[j] += a * brow[j];
                    }
                }
            }
        }
    }
}

enum class Kind { IJK, IKJ, BLK };

static void dispatch(Kind kind, const int* A, const int* B, int* C, std::size_t N,
                     std::size_t i0, std::size_t i1, std::size_t BS) {
    switch (kind) {
        case Kind::IJK: ijk_rows(A, B, C, N, i0, i1); break;
        case Kind::IKJ: ikj_rows(A, B, C, N, i0, i1); break;
        case Kind::BLK: blocked_rows(A, B, C, N, i0, i1, BS); break;
    }
}

// 跑一次：把 i 行按线程数均分，每线程算自己那段；C 必须预先清零
static double run_parallel(Kind kind, const int* A, const int* B, int* C, std::size_t N,
                           std::size_t threads, std::size_t BS, std::size_t reps) {
    double best = std::numeric_limits<double>::max();
    for (std::size_t r = 0; r < reps; ++r) {
        std::fill(C, C + N * N, 0);
        std::vector<std::thread> pool;
        pool.reserve(threads);

        const auto t0 = Clock::now();
        for (std::size_t t = 0; t < threads; ++t) {
            pool.emplace_back([&, t] {
                const std::size_t i0 = N * t / threads;
                const std::size_t i1 = N * (t + 1) / threads;
                dispatch(kind, A, B, C, N, i0, i1, BS);
            });
        }
        for (auto& th : pool) th.join();
        const auto t1 = Clock::now();

        best = std::min(best, std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    return best;
}

int main() {
    constexpr std::size_t N = 4096;
    constexpr std::size_t SZ = N * N;
    constexpr std::size_t BS = 64;

    std::vector<int> A(SZ), Bm(SZ), C(SZ), REF(SZ);
    for (std::size_t i = 0; i < SZ; ++i) {
        A[i]  = static_cast<int>(i % 7) + 1;
        Bm[i] = static_cast<int>(i % 5) + 1;
    }

    const double ops = static_cast<double>(N) * N * N;
    const std::size_t thread_counts[] = {1, 4, 8};
    const std::size_t reps = 1;

    // 基准结果：单线程 i-k-j
    std::fill(C.begin(), C.end(), 0);
    ikj_rows(A.data(), Bm.data(), C.data(), N, 0, N);
    REF = C;

    std::cout << "matmul N = " << N << ", " << ops / 1e9 << " G op, threads = 1/4/8\n";
    std::cout << "each thread owns a contiguous slice of rows of C (no sharing)\n\n";
    std::cout << std::left << std::setw(16) << "kernel"
              << std::setw(9)  << "threads"
              << std::setw(12) << "time(ms)"
              << std::setw(12) << "Gop/s"
              << std::setw(11) << "speedup"
              << "match\n";

    struct Job { const char* name; Kind kind; };
    const Job jobs[] = {{"i-k-j", Kind::IKJ}, {"blocked 64", Kind::BLK}};

    for (const Job& job : jobs) {
        double base = 0.0;
        for (std::size_t t : thread_counts) {
            const double ms = run_parallel(job.kind, A.data(), Bm.data(), C.data(), N, t, BS, reps);
            if (base == 0.0) base = ms;
            const bool ok = std::equal(REF.begin(), REF.end(), C.begin());
            std::cout << std::left << std::setw(16) << job.name
                      << std::setw(9)  << t
                      << std::setw(12) << std::fixed << std::setprecision(2) << ms
                      << std::setw(12) << std::setprecision(2) << (ops / (ms * 1e6))
                      << std::setw(11) << std::setprecision(2) << (base / ms)
                      << (ok ? "YES" : "NO") << "\n";
        }
        std::cout << "\n";
    }

    std::cout << "Check the speedup column: the slow kernel should scale better than the fast ones.\n";
    return 0;
}
