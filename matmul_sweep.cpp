// matmul_sweep.cpp —— 矩阵乘法：N 和块边长一起扫，找出"分块什么时候真的赢"
//
// matmul_block.cpp 只测了 N=1024，结论是"分块反而慢 25%"。
// 原因是工作集本来就装得下：A 行 4KB + B 行 4KB + C 行 4KB = 12KB，L1 有 48KB。
// 这个程序把 N 拉到 4096，同时扫块边长 {32, 64, 128}，看什么时候
// i-k-j 开始掉速、分块开始反超。
//
// 唯一要盯的量是"工作集"（同时活着的数据）：
//   i-j-k   : B 的列 = N 条 Cache Line = N×64 字节   (N=1024→64KB, 2048→128KB, 4096→256KB)
//   i-k-j   : A 行 + B 行 + C 行 = 3×N×4 字节        (N=1024→12KB, 2048→24KB, 4096→48KB)
//   blocked : 三块 BS×BS 同时活着 = 3×BS×BS×4 字节  (BS=32→12KB, 64→48KB, 128→192KB)
// 本机 L1D = 48KB / 12 路 / 64 组，所以 48KB 就是那条"装得下 / 装不下"的分界线。
//
// 用 Release 跑，Ctrl+F5。全程约 2 分钟。
// N=4096 的 i-j-k 默认跳过（它单遍就要 3 分钟），想跑全表把 RUN_IJK_4096 改成 true。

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

static void fill_a(std::vector<int>& v) {
    for (std::size_t i = 0; i < v.size(); ++i) v[i] = static_cast<int>(i % 7) + 1;
}
static void fill_b(std::vector<int>& v) {
    for (std::size_t i = 0; i < v.size(); ++i) v[i] = static_cast<int>(i % 5) + 1;
}

// ---------- 版本 1：i-j-k，B 按列读（每步跨 N×4 字节）----------
static void mm_ijk(const int* A, const int* B, int* C, std::size_t N) {
    for (std::size_t i = 0; i < N; ++i) {
        const int* arow = A + i * N;
        for (std::size_t j = 0; j < N; ++j) {
            long long s = 0;
            for (std::size_t k = 0; k < N; ++k) {
                s += static_cast<long long>(arow[k]) * B[k * N + j];
            }
            C[i * N + j] = static_cast<int>(s);
        }
    }
}

// ---------- 版本 2：i-k-j，A、B、C 全部按行读 ----------
static void mm_ikj(const int* A, const int* B, int* C, std::size_t N) {
    for (std::size_t i = 0; i < N; ++i) {
        int* crow = C + i * N;
        const int* arow = A + i * N;
        for (std::size_t k = 0; k < N; ++k) {
            const int a = arow[k];
            const int* brow = B + k * N;
            for (std::size_t j = 0; j < N; ++j) {
                crow[j] += a * brow[j];
            }
        }
    }
}

// ---------- 版本 3：i-k-j + BS×BS 分块 ----------
static void mm_blocked(const int* A, const int* B, int* C, std::size_t N, std::size_t BS) {
    for (std::size_t ii = 0; ii < N; ii += BS) {
        const std::size_t i_end = std::min(ii + BS, N);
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
                        for (std::size_t j = 0; j < j_end - jj; ++j) {
                            crow[j] += a * brow[j];
                        }
                    }
                }
            }
        }
    }
}

// 每个配置跑几遍：大矩阵只跑 1 遍，小矩阵跑 2~3 遍取最快，把总耗时压到 2 分钟
static int reps_for(std::size_t N) {
    const double ops = static_cast<double>(N) * N * N;
    int r = static_cast<int>(std::round(2.0e9 / ops));
    if (r < 1) r = 1;
    if (r > 3) r = 3;
    return r;
}

struct Res {
    std::string name;
    std::size_t block = 0;
    double ms = 0.0;
    double ws_kb = 0.0;
    bool match = false;
    bool ran = false;
};

int main() {
    const std::size_t Ns[] = {1024, 2048, 4096};
    const std::size_t BSs[] = {32, 64, 128};
    const bool RUN_IJK_4096 = false;   // 改成 true 可跑全表，代价约 +3 分钟

    std::cout << "matmul sweep: C = A x B, int32\n";
    std::cout << "L1D = 48 KB / 12 ways / 64 sets   ->  48 KB is the 'fits or not' line\n\n";

    for (std::size_t N : Ns) {
        const std::size_t SZ = N * N;
        std::vector<int> A(SZ), Bm(SZ), C(SZ, 0), REF(SZ, 0);
        fill_a(A);
        fill_b(Bm);

        const double ops = static_cast<double>(N) * N * N;
        const int reps = reps_for(N);
        std::cout << "===== N = " << N << "   ops = " << std::fixed << std::setprecision(3)
                  << ops / 1e9 << " G   reps = " << reps << " =====\n";
        std::cout << std::left << std::setw(20) << "kernel"
                  << std::setw(8)  << "block"
                  << std::setw(11) << "WS(KB)"
                  << std::setw(12) << "time(ms)"
                  << std::setw(11) << "ns/op"
                  << std::setw(10) << "Gop/s"
                  << "match\n";

        std::vector<Res> res;

        auto run_into = [&](Res& r, auto&& fn) {
            std::fill(C.begin(), C.end(), 0);           // 清零放在计时外，保证只测乘法
            double best = std::numeric_limits<double>::max();
            for (int rep = 0; rep < reps; ++rep) {
                auto t0 = Clock::now();
                fn();
                auto t1 = Clock::now();
                best = std::min(best, std::chrono::duration<double, std::milli>(t1 - t0).count());
                if (rep + 1 < reps) std::fill(C.begin(), C.end(), 0);
            }
            r.ms = best;
            r.ran = true;
        };

        // ---- 先跑 i-k-j，它的结果同时作为校验基准 REF ----
        {
            Res r{"i-k-j (both row)"};
            r.ws_kb = 3.0 * N * 4 / 1024;
            run_into(r, [&] { mm_ikj(A.data(), Bm.data(), C.data(), N); });
            REF = C;
            r.match = true;
            res.push_back(r);
        }

        // ---- 再跑 i-j-k，跟 REF 比 ----
        {
            Res r{"i-j-k (B column)"};
            r.ws_kb = (static_cast<double>(N) * 64 + N * 4) / 1024;
            if (N == 4096 && !RUN_IJK_4096) {
                r.ran = false;
                r.ms = 0.0;
            } else {
                run_into(r, [&] { mm_ijk(A.data(), Bm.data(), C.data(), N); });
                r.match = std::equal(REF.begin(), REF.end(), C.begin());
            }
            res.push_back(r);
        }

        // ---- 最后扫块边长 ----
        for (std::size_t BS : BSs) {
            Res r{"blocked i-k-j"};
            r.block = BS;
            r.ws_kb = 3.0 * BS * BS * 4 / 1024;
            run_into(r, [&] { mm_blocked(A.data(), Bm.data(), C.data(), N, BS); });
            r.match = std::equal(REF.begin(), REF.end(), C.begin());
            res.push_back(r);
        }

        // ---- 打印并按 ns/op 排名 ----
        for (const Res& r : res) {
            std::cout << std::left << std::setw(20) << r.name
                      << std::setw(8)  << (r.block ? std::to_string(r.block) : "-")
                      << std::setw(11) << std::fixed << std::setprecision(1) << r.ws_kb;
            if (r.ran) {
                std::cout << std::setw(12) << std::setprecision(2) << r.ms
                          << std::setw(11) << std::setprecision(3) << (r.ms * 1e6 / ops)
                          << std::setw(10) << std::setprecision(2) << (ops / (r.ms * 1e6))
                          << (r.match ? "YES" : "NO");
            } else {
                std::cout << std::setw(12) << "skip" << std::setw(11) << "-"
                          << std::setw(10) << "-" << "-";
            }
            std::cout << "\n";
        }

        // ---- 本组小结：谁最快、分块相对 i-k-j 是赢是亏 ----
        const Res* best = nullptr;
        double ikj_ms = 0.0;
        for (const Res& r : res) {
            if (!r.ran) continue;
            if (r.name.rfind("i-k-j", 0) == 0 && r.block == 0) ikj_ms = r.ms;
            if (!best || r.ms < best->ms) best = &r;
        }
        std::cout << "  -> fastest: " << best->name;
        if (best->block) std::cout << " " << best->block;
        std::cout << "  (ikj = " << std::fixed << std::setprecision(2) << ikj_ms << " ms)\n";
        for (const Res& r : res) {
            if (!r.ran || r.name.rfind("blocked", 0) != 0) continue;
            std::cout << "     blocked " << std::setw(4) << r.block << " vs ikj: "
                      << std::setw(7) << std::setprecision(2) << (r.ms / ikj_ms)
                      << " x  (" << (r.ms < ikj_ms ? "WIN" : "LOSE") << ")\n";
        }
        std::cout << "\n";
    }

    std::cout << "Reading: compare each blocked row with i-k-j at the same N.\n";
    std::cout << "When the working set crosses 48 KB, ikj starts to miss; then baking wins.\n";
    return 0;
}
