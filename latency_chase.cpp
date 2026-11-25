// latency_chase.cpp —— 量出内存的真实延迟（唯一可靠的办法：指针追逐）
//
// 为什么要这么绕：平时测"读一个数组"的耗时，CPU 会同时发很多请求（内存级并行），
// 单个请求的延迟被重叠掉了，你看到的 0.4 ns/次 根本不是延迟。
//
// 这里让"下一次读哪里"由"这次读回来的值"决定：p = buf[p]。
// 依赖关系把并行彻底掐死，剩下的时间就是一次真实的往返延迟。
//
// 用 Release 跑，Ctrl+F5（不要调试运行）。

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

int main() {
    const std::size_t sizes_kb[] = {8, 64, 512, 8192, 65536};   // 8KB / 64KB / 512KB / 8MB / 64MB
    const char* labels[] = {"8 KB", "64 KB", "512 KB", "8 MB", "64 MB"};
    const std::size_t HOPS = 2000000;   // 跳 200 万步

    std::cout << "pointer chasing: p = buf[p]  (each hop depends on the previous load)\n\n";
    std::cout << std::left << std::setw(12) << "chunk"
              << std::setw(14) << "time(ms)"
              << "ns/hop" << "\n";

    for (std::size_t s = 0; s < 5; ++s) {
        const std::size_t kb = sizes_kb[s];
        const std::size_t elems = kb * 1024 / sizeof(int);

        std::vector<int> buf(elems, 0);
        std::vector<std::size_t> idx(elems);
        std::iota(idx.begin(), idx.end(), 0);

        // 随机打乱，串成一个覆盖全部元素的环：buf[idx[i]] = idx[i+1]
        std::mt19937 rng(12345u + static_cast<unsigned>(s));
        std::shuffle(idx.begin(), idx.end(), rng);
        for (std::size_t i = 0; i < elems; ++i) {
            buf[idx[i]] = static_cast<int>(idx[(i + 1) % elems]);
        }

        double best_ms = std::numeric_limits<double>::max();
        std::uint64_t sink = 0;

        for (int round = 0; round < 3; ++round) {
            std::size_t p = idx[0];
            std::uint64_t sum = 0;
            auto start = std::chrono::steady_clock::now();
            for (std::size_t h = 0; h < HOPS; ++h) {
                p = static_cast<std::size_t>(buf[p]);   // 关键：下一次地址依赖这次的值
                sum += p;
            }
            auto end = std::chrono::steady_clock::now();
            sink = sum;
            best_ms = std::min(best_ms,
                               std::chrono::duration<double, std::milli>(end - start).count());
        }

        std::cout << std::left << std::setw(12) << labels[s]
                  << std::setw(14) << std::fixed << std::setprecision(2) << best_ms
                  << std::setprecision(2) << (best_ms * 1e6 / static_cast<double>(HOPS)) << "\n";
    }

    std::cout << "\n(sink = " << sink << ")\n";
    std::cout << "\nns/hop 就是一次真实的内存往返延迟：L1 约 1~2 ns，内存约 60~100 ns。\n";
    return 0;
}
