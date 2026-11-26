// false_sharing.cpp —— 两个线程改"各自的变量"，为什么还是互相拖慢？
//
// 现象：两个线程各加各的计数器，逻辑上毫无关系，速度却掉好几倍。
// 原因：缓存的最小单位是 Cache Line（缓存行，64 字节），不是 4/8 字节。
//       两个变量住在同一条 line 里 → 核心 A 改自己的变量时，整条 line 变成"A 独占"，
//       核心 B 手里那条随之失效（invalidated）→ B 下次写还得先抢回整条 line → 来回搬家。
//       这叫 false sharing（伪共享）：数据没共享，共享的是 line。
//
// 为什么用 std::atomic 而不是 volatile：
//   volatile 只保证"每次都要访问内存"，但它不保证原子性，而且 MSVC 仍可能把整个循环
//   优化掉（实测单线程 0.24 ns/次，比 L1 的读写往返还快，明显不是真跑）。
//   std::atomic + memory_order_relaxed 保证每条自增都真的打到缓存行上，
//   而且不引入额外同步语义 —— 正好用来量 line 的搬家成本。
//
// 三组对照：
//   1) 一条 line 装 8 个计数器（8 × 8 字节 = 64 字节，正好一条 line）
//   2) 每个计数器独占一条 line（alignas(64) 补齐）
//   3) 线程数 1 / 2 / 4，看拖慢从几个线程开始
//
// 用 Release 跑，Ctrl+F5。全程约 3 秒。

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;

// 8 个 atomic<int64> = 64 字节，alignas(64) 保证从一条 line 的边界开始 → 全在同一条 line 里
struct alignas(64) SharedLine {
    std::atomic<std::int64_t> v[8];
};

// 每个计数器独占 64 字节 → 各自在自己那条 line 上
struct alignas(64) OwnLine {
    std::atomic<std::int64_t> v;
};

static const std::int64_t ITERS = 5000000;   // 每线程 500 万次自增

template <bool SameLine, class Layout>
static double run(std::size_t threads, std::vector<Layout>& mem) {
    double best = std::numeric_limits<double>::max();
    for (int round = 0; round < 2; ++round) {
        std::vector<std::thread> pool;
        pool.reserve(threads);

        const auto t0 = Clock::now();
        for (std::size_t t = 0; t < threads; ++t) {
            pool.emplace_back([&, t] {
                std::atomic<std::int64_t>* p = nullptr;
                if constexpr (SameLine) {
                    p = &mem[0].v[t];   // 同一条 line 里的第 t 个格子
                } else {
                    p = &mem[t].v;      // 第 t 条独立 line
                }
                for (std::int64_t i = 0; i < ITERS; ++i) {
                    p->fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        for (auto& th : pool) th.join();
        const auto t1 = Clock::now();

        best = std::min(best, std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    return best;
}

int main() {
    const std::size_t counts[] = {1, 2, 4};

    static_assert(sizeof(SharedLine) == 64, "SharedLine must be exactly one cache line");
    static_assert(sizeof(OwnLine) == 64, "OwnLine must be exactly one cache line");

    std::cout << "cache line = 64 B, atomic increments per thread = " << ITERS << "\n";
    std::cout << "sizeof(SharedLine) = " << sizeof(SharedLine)
              << "  sizeof(OwnLine) = " << sizeof(OwnLine) << "\n\n";

    double shared_ms[3] = {0, 0, 0};
    double owned_ms[3]  = {0, 0, 0};
    std::int64_t check_shared = 0, check_owned = 0;

    for (std::size_t k = 0; k < 3; ++k) {
        std::vector<SharedLine> one_line(1);
        for (int i = 0; i < 8; ++i) one_line[0].v[i].store(0);
        shared_ms[k] = run<true>(counts[k], one_line);
        for (std::size_t t = 0; t < counts[k]; ++t) check_shared += one_line[0].v[t].load();
    }
    for (std::size_t k = 0; k < 3; ++k) {
        std::vector<OwnLine> own_lines(8);
        for (int i = 0; i < 8; ++i) own_lines[i].v.store(0);
        owned_ms[k] = run<false>(counts[k], own_lines);
        for (std::size_t t = 0; t < counts[k]; ++t) check_owned += own_lines[t].v.load();
    }

    std::cout << std::left << std::setw(26) << "layout"
              << std::setw(10) << "threads"
              << std::setw(12) << "time(ms)"
              << std::setw(12) << "ns/inc"
              << "penalty\n";

    for (std::size_t k = 0; k < 3; ++k) {
        const double incs = static_cast<double>(ITERS) * counts[k];
        std::cout << std::left << std::setw(26) << "8 counters in ONE line"
                  << std::setw(10) << counts[k]
                  << std::setw(12) << std::fixed << std::setprecision(2) << shared_ms[k]
                  << std::setw(12) << std::setprecision(3) << (shared_ms[k] * 1e6 / incs)
                  << std::setprecision(2) << (shared_ms[k] / owned_ms[k]) << " x\n";
    }
    for (std::size_t k = 0; k < 3; ++k) {
        const double incs = static_cast<double>(ITERS) * counts[k];
        std::cout << std::left << std::setw(26) << "1 counter per own line"
                  << std::setw(10) << counts[k]
                  << std::setw(12) << std::fixed << std::setprecision(2) << owned_ms[k]
                  << std::setw(12) << std::setprecision(3) << (owned_ms[k] * 1e6 / incs)
                  << "1.00 x (baseline)\n";
    }

    std::cout << "\ncorrectness: shared total = " << check_shared
              << "  owned total = " << check_owned
              << "  (expect " << (std::int64_t)(ITERS * (1 + 2 + 4) * 2) << " each, 2 rounds)\n";
    std::cout << "\nLook at the 2-thread rows: same work, same instructions, only the line layout differs.\n";
    return 0;
}
