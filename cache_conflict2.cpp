// cache_conflict2.cpp —— 打破"加法依赖链"，才能真正看到内存的代价
//
// 上一版的 Measured 时间被 sum 这条"只能一个个加"的依赖链卡住了：
// 128 次串行加法本身就是 128 个周期，内存再慢也能被乱序执行"并行等"过去，
// 所以 A/C 只比 B 慢 2.8 倍，看不到真实的差距。
//
// 这一版把求和拆成 4 条互不相干的链（s0..s3），CPU 就能同时等 4 个内存请求，
// 于是"谁在等内存"会直接反映到时间上。

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

int main() {
    constexpr std::size_t COUNT  = 128;
    constexpr std::size_t SETS   = 64;
    constexpr std::size_t REPEAT = 31250;

    const std::size_t steps_in_int[] = {256, 272, 1024};   // 1024B / 1088B / 4096B
    const char* labels[] = {"A: skip 1024 B", "B: skip 1088 B", "C: skip 4096 B"};

    const std::size_t NEED = steps_in_int[2] * COUNT + 64;
    std::vector<int> arr(NEED, 1);

    std::cout << "working set = " << COUNT << " lines = " << COUNT * 64 / 1024 << " KB\n";
    std::cout << "accesses per case = " << COUNT * REPEAT << "\n\n";
    std::cout << std::left << std::setw(20) << "case"
              << std::setw(12) << "sets used"
              << std::setw(16) << "max lines/set"
              << std::setw(12) << "time(ms)"
              << "ns/access" << "\n";

    std::uint64_t sink = 0;

    for (std::size_t c = 0; c < 3; ++c) {
        const std::size_t step = steps_in_int[c];

        // 落组分布
        std::size_t per_set[64] = {0};
        for (std::size_t k = 0; k < COUNT; ++k) {
            const std::size_t addr_byte = k * step * sizeof(int);
            per_set[(addr_byte / 64) % SETS]++;
        }
        std::size_t sets_used = 0, max_per_set = 0;
        for (std::size_t s = 0; s < SETS; ++s) {
            if (per_set[s] > 0) sets_used++;
            max_per_set = std::max(max_per_set, per_set[s]);
        }

        double best_ms = std::numeric_limits<double>::max();

        for (int round = 0; round < 3; ++round) {
            // 4 条独立的累加链：互不等待，CPU 可以同时挂着 4 个内存请求
            std::uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            auto start = std::chrono::steady_clock::now();
            for (std::size_t r = 0; r < REPEAT; ++r) {
                for (std::size_t k = 0; k < COUNT; k += 4) {
                    s0 += arr[(k + 0) * step] + r;
                    s1 += arr[(k + 1) * step] + r;
                    s2 += arr[(k + 2) * step] + r;
                    s3 += arr[(k + 3) * step] + r;
                }
            }
            auto end = std::chrono::steady_clock::now();
            sink = s0 + s1 + s2 + s3;
            best_ms = std::min(best_ms,
                               std::chrono::duration<double, std::milli>(end - start).count());
        }

        const double accesses = static_cast<double>(COUNT) * REPEAT;
        std::cout << std::left << std::setw(20) << labels[c]
                  << std::setw(12) << sets_used
                  << std::setw(16) << max_per_set
                  << std::setw(12) << std::fixed << std::setprecision(2) << best_ms
                  << std::setprecision(2) << (best_ms * 1e6 / accesses) << "\n";
    }

    std::cout << "\n(sink = " << sink << ")\n";
    return 0;
}
