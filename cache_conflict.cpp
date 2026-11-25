// cache_conflict.cpp —— 容量明明够，为什么还是慢？
//
// 三个实验组，都只访问 128 个元素（128 条 Cache Line = 8 KB，只占 L1 的 25%），
// 唯一区别是每次往下跳多远：
//   A: 跳 1024 字节  → 每次落到同一批组（只用到 4 个组）→ 每个组挤 32 条
//   B: 跳 1088 字节  → 每步换一个组，走遍 64 个组        → 每个组 2 条
//   C: 跳 4096 字节  → 每次组号不变，还每次都换页        → 1 个组挤 128 条
//
// 工作集完全相同（8 KB），所以"容量"不是原因。差别只在"落组"。
// 程序会把每条 line 实际落在哪个组、每组挤几条打印出来，你不需要相信我，看代码算。

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

int main() {
    constexpr std::size_t COUNT   = 128;      // 每次扫 128 个元素
    constexpr std::size_t SETS    = 64;       // L1 组数（32KB / 64B / 8 路 = 64 组）
    constexpr std::size_t REPEAT  = 31250;    // 扫 31250 遍 → 共 400 万次访问，时间够长才测准

    const std::size_t steps_in_int[] = {256, 272, 1024};   // 1024B / 1088B / 4096B
    const char* labels[] = {"A: skip 1024 B", "B: skip 1088 B", "C: skip 4096 B"};

    const std::size_t NEED = steps_in_int[2] * COUNT + 64;
    std::vector<int> arr(NEED, 1);

    std::cout << "working set = " << COUNT << " lines = " << COUNT * 64 / 1024
              << " KB (only 25% of a 32 KB L1)\n";
    std::cout << "accesses per case = " << COUNT * REPEAT << "\n\n";

    std::cout << std::left << std::setw(20) << "case"
              << std::setw(12) << "sets used"
              << std::setw(16) << "max lines/set"
              << std::setw(12) << "time(ms)"
              << "ns/access" << "\n";

    std::uint64_t sink = 0;   // 放在循环外，最后统一输出，防止编译器把求和优化掉

    for (std::size_t c = 0; c < 3; ++c) {
        const std::size_t step = steps_in_int[c];

        // ---- 先算出"落组"分布：组号 = (地址 / 64字节) % 64 ----
        std::size_t per_set[64] = {0};
        for (std::size_t k = 0; k < COUNT; ++k) {
            const std::size_t addr_byte = k * step * sizeof(int);
            const std::size_t set_index = (addr_byte / 64) % SETS;
            per_set[set_index]++;
        }
        std::size_t sets_used = 0, max_per_set = 0;
        for (std::size_t s = 0; s < SETS; ++s) {
            if (per_set[s] > 0) sets_used++;
            max_per_set = std::max(max_per_set, per_set[s]);
        }

        // ---- 计时：同样 100 万+次访问，只改跳多远 ----
        double best_ms = std::numeric_limits<double>::max();
        for (int round = 0; round < 3; ++round) {
            std::uint64_t sum = 0;
            auto start = std::chrono::steady_clock::now();
            for (std::size_t r = 0; r < REPEAT; ++r) {
                for (std::size_t k = 0; k < COUNT; ++k) {
                    // 加上 r 是为了让每一遍的结果都不一样，
                    // 否则编译器可能发现"每遍都算同一个和"，直接把整层循环优化成 1 遍 × REPEAT
                    sum += arr[k * step] + static_cast<std::uint64_t>(r);
                }
            }
            auto end = std::chrono::steady_clock::now();
            sink = sum;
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
    std::cout << "\nMore sets used in few groups = lines pile up; max lines/set above 8 = overflow.\n";
    return 0;
}
