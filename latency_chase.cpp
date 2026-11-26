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
    // 采样点按"层级边界"放：L1 = 48KB，L2 ≈ 1.25MB，L3 ≈ 24MB，再往上就是内存
    const std::size_t sizes_kb[] = {8, 32, 48, 64, 256, 1024, 8192, 65536};
    const char* labels[] = {"8 KB", "32 KB", "48 KB", "64 KB", "256 KB", "1 MB", "8 MB", "64 MB"};
    const std::size_t HOPS = 2000000;   // 跳 200 万步

    std::cout << "pointer chasing: p = buf[p]  (each hop depends on the previous load)\n";
    std::cout << "L1D = 48 KB,  L2 ~ 1.25 MB,  so 48 -> 64 KB and 1 -> 8 MB are the two stairs\n\n";
    std::cout << std::left << std::setw(12) << "chunk"
              << std::setw(14) << "time(ms)"
              << "ns/hop" << "\n";

    std::uint64_t sink = 0;   // 放在循环外，最后统一输出，防止编译器把追逐链优化掉

    for (std::size_t s = 0; s < sizeof(sizes_kb) / sizeof(sizes_kb[0]); ++s) {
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
    std::cout << "\nns/hop is one real round trip. Expect L1 ~1-2 ns, L2 ~5-15 ns, DRAM ~60-100 ns.\n";
    std::cout << "If a size shows far less, the chain may have been collapsed by the compiler.\n";
    return 0;
}
