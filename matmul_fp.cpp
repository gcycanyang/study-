// matmul_fp.cpp —— 元素变胖之后，分块的拐点会不会提前？
//
// 第 8 章的判据是按"字节"写的：块内工作集 3×BS²×4 ≤ L1 的一半、散布半径 BS×N×4 ≤ L2。
// 这一课把判据里的 4 换成 8（float → double），看拐点会不会提前。
//
// 关键思路：缓存不认识 int / float / double，它只认字节。
// double 版 N=1024 的工作集是 3×1024×8 = 24KB，和 float 版 N=2048 的 3×2048×4 = 24KB 同一个字节数，
// 所以两者应该表现相近 —— 验证这一条，就等于验证了"判据按字节写，不按 N 写"。
//
// 配置：{float, double} × N {1024, 2048} × {i-k-j, blocked 32/64/128}
// 同类型所有版本结果必须一致（float 允许 1e-3 相对误差，程序打 YES/NO）。
//
// 用 Release 跑，Ctrl+F5。全程约 30 秒。

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

template <class T>
static void fill_a(std::vector<T>& v) {
    for (std::size_t i = 0; i < v.size(); ++i) v[i] = static_cast<T>(i % 7 + 1);
}
template <class T>
static void fill_b(std::vector<T>& v) {
    for (std::size_t i = 0; i < v.size(); ++i) v[i] = static_cast<T>(i % 5 + 1);
}

// ---------- i-j-k：B 按列读（每步跨 N × sizeof(T) 字节）----------
template <class T>
static void mm_ijk(const T* A, const T* B, T* C, std::size_t N) {
    for (std::size_t i = 0; i < N; ++i) {
        const T* arow = A + i * N;
        for (std::size_t j = 0; j < N; ++j) {
            T s = static_cast<T>(0);
            for (std::size_t k = 0; k < N; ++k) s += arow[k] * B[k * N + j];
            C[i * N + j] = s;
        }
    }
}

// ---------- i-k-j：A、B、C 全按行读 ----------
template <class T>
static void mm_ikj(const T* A, const T* B, T* C, std::size_t N) {
    for (std::size_t i = 0; i < N; ++i) {
        T* crow = C + i * N;
        const T* arow = A + i * N;
        for (std::size_t k = 0; k < N; ++k) {
            const T a = arow[k];
            const T* brow = B + k * N;
            for (std::size_t j = 0; j < N; ++j) crow[j] += a * brow[j];
        }
    }
}

// ---------- i-k-j + BS×BS 分块 ----------
template <class T>
static void mm_blocked(const T* A, const T* B, T* C, std::size_t N, std::size_t BS) {
    for (std::size_t ii = 0; ii < N; ii += BS) {
        const std::size_t i_end = std::min(ii + BS, N);
        for (std::size_t kk = 0; kk < N; kk += BS) {
            const std::size_t k_end = std::min(kk + BS, N);
            for (std::size_t jj = 0; jj < N; jj += BS) {
                const std::size_t j_end = std::min(jj + BS, N);
                for (std::size_t i = ii; i < i_end; ++i) {
                    T* crow = C + i * N + jj;
                    const T* arow = A + i * N;
                    for (std::size_t k = kk; k < k_end; ++k) {
                        const T a = arow[k];
                        const T* brow = B + k * N + jj;
                        for (std::size_t j = 0; j < j_end - jj; ++j) crow[j] += a * brow[j];
                    }
                }
            }
        }
    }
}

// 浮点结果允许极小偏差：k 的累加顺序理论上一致，但向量化宽度不同时尾数会差一点
template <class T>
static bool nearly_same(const std::vector<T>& a, const std::vector<T>& b, double rel_tol) {
    double maxdiff = 0.0, maxval = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        maxdiff = std::max(maxdiff,
                           std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
        maxval = std::max(maxval, std::fabs(static_cast<double>(a[i])));
    }
    return (maxval > 0 ? maxdiff / maxval : 0.0) <= rel_tol;
}

template <class T>
static void run_case(std::size_t N) {
    const std::size_t SZ = N * N;
    std::vector<T> A(SZ), Bm(SZ), C(SZ, static_cast<T>(0)), REF(SZ, static_cast<T>(0));

    const double ops  = static_cast<double>(N) * N * N;
    const double elem = static_cast<double>(sizeof(T));
    const char*  tname = (sizeof(T) == 4) ? "float " : "double";

    const int reps = (ops > 4.0e9) ? 1 : 3;   // 大配置只跑一遍，小的跑三遍取最快

    std::cout << "----- " << tname << "  N = " << N << "   " << ops / 1e9 << " G op, reps = "
              << reps << " -----\n";
    std::cout << std::left << std::setw(12) << "kernel"
              << std::setw(8)  << "block"
              << std::setw(11) << "WS(KB)"
              << std::setw(12) << "span(KB)"
              << std::setw(12) << "time(ms)"
              << std::setw(11) << "ns/op"
              << std::setw(11) << "Gop/s"
              << std::setw(7)  << "match"
              << "vs i-k-j\n";

    double ikj_ms = 0.0;
    double best_ms = std::numeric_limits<double>::max();
    std::string best_name;

    // 计时助手：清零在计时外，只测乘法本身
    auto bench = [&](auto&& fn, std::vector<T>& out) {
        std::fill(C.begin(), C.end(), static_cast<T>(0));
        double best = std::numeric_limits<double>::max();
        for (int r = 0; r < reps; ++r) {
            auto t0 = Clock::now();
            fn();
            auto t1 = Clock::now();
            best = std::min(best, std::chrono::duration<double, std::milli>(t1 - t0).count());
            if (r + 1 < reps) std::fill(C.begin(), C.end(), static_cast<T>(0));
        }
        out = C;
        return best;
    };

    // ---- i-k-j（基准，同时提供校验用的 REF）----
    {
        const double ms = bench([&] { mm_ikj<T>(A.data(), Bm.data(), C.data(), N); }, REF);
        ikj_ms = ms;
        best_ms = ms; best_name = "i-k-j";
        std::cout << std::left << std::setw(12) << "i-k-j"
                  << std::setw(8)  << "-"
                  << std::setw(11) << std::fixed << std::setprecision(1) << (3.0 * N * elem / 1024)
                  << std::setw(12) << "-"
                  << std::setw(12) << std::setprecision(2) << ms
                  << std::setw(11) << std::setprecision(3) << (ms * 1e6 / ops)
                  << std::setw(11) << std::setprecision(2) << (ops / (ms * 1e6))
                  << std::setw(7)  << "ref"
                  << "1.00 x\n";
    }

    // ---- i-j-k ----
    {
        std::vector<T> out;
        const double ms = bench([&] { mm_ijk<T>(A.data(), Bm.data(), C.data(), N); }, out);
        const bool ok = nearly_same(out, REF, 1e-3);
        const double ws = static_cast<double>(N) * 64.0 / 1024;   // B 的列 = N 条 line
        std::cout << std::left << std::setw(12) << "i-j-k"
                  << std::setw(8)  << "-"
                  << std::setw(11) << std::fixed << std::setprecision(1) << ws
                  << std::setw(12) << "-"
                  << std::setw(12) << std::setprecision(2) << ms
                  << std::setw(11) << std::setprecision(3) << (ms * 1e6 / ops)
                  << std::setw(11) << std::setprecision(2) << (ops / (ms * 1e6))
                  << std::setw(7)  << (ok ? "YES" : "NO")
                  << std::setprecision(2) << (ms / ikj_ms) << " x\n";
    }

    // ---- blocked 32 / 64 / 128 ----
    for (std::size_t BS : {std::size_t{32}, std::size_t{64}, std::size_t{128}}) {
        std::vector<T> out;
        const double ms = bench([&] { mm_blocked<T>(A.data(), Bm.data(), C.data(), N, BS); }, out);
        const bool ok = nearly_same(out, REF, 1e-3);
        const double ws   = 3.0 * BS * BS * elem / 1024;              // 块内工作集
        const double span = static_cast<double>(BS) * N * elem / 1024; // 块的散布半径
        if (ms < best_ms) { best_ms = ms; best_name = "blocked " + std::to_string(BS); }
        std::cout << std::left << std::setw(12) << "blocked"
                  << std::setw(8)  << BS
                  << std::setw(11) << std::fixed << std::setprecision(1) << ws
                  << std::setw(12) << span
                  << std::setw(12) << std::setprecision(2) << ms
                  << std::setw(11) << std::setprecision(3) << (ms * 1e6 / ops)
                  << std::setw(11) << std::setprecision(2) << (ops / (ms * 1e6))
                  << std::setw(7)  << (ok ? "YES" : "NO")
                  << std::setprecision(2) << (ms / ikj_ms) << " x\n";
    }

    std::cout << "  -> fastest: " << best_name << "\n\n";
}

int main() {
    std::cout << "matmul with different element sizes\n";
    std::cout << "L1D = 48 KB (12 ways / 64 sets),  L2 ~ 1.25 MB\n";
    std::cout << "WS = live bytes inside one block     span = BS * N * sizeof(T)\n\n";

    run_case<float>(1024);
    run_case<float>(2048);
    run_case<double>(1024);
    run_case<double>(2048);

    std::cout << "Compare by bytes, not by N:\n";
    std::cout << "  float  N=2048  WS 24KB / span(BS=128) 1024KB\n";
    std::cout << "  double N=1024  WS 24KB / span(BS=128) 1024KB   -> should behave alike\n";
    std::cout << "  double N=2048  WS 48KB / span(BS=128) 2048KB   -> the 48KB / 2MB wall\n";
    return 0;
}
