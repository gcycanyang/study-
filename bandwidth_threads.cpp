// bandwidth_threads.cpp —— 加核心，能不能顶破带宽墙？
//
// 你已经量出两件事：
//   ① 单核顺序读的带宽约 15~16 GB/s（matrix_scan 那节的 15.81 GB/s）
//   ② 内存的真实延迟约 105 ns（latency_chase 那节）
// 由 Little's law 反推：单核对内存的"在飞请求"只有十几条，远没吃饱。
// 所以这一课的问题很具体：**多开几个核，能把这个数推到多少？到哪一层就推不动了？**
//
// 两组实验：
//   A) 纯读带宽：每个线程扫自己那一段，只读不写（只有读流量）
//   B) 三数组 C = A + B：读两份、写一份（写会额外触发 RFO，流量比想象的更多）
//
// 线程数取 {1, 2, 4, 8, 14, 20}（本机 i5-13500HX = 6P + 8E = 14 核 20 线程）。
// 每个配置跑 3 轮，取最快（min）。
//
// 用 Release 跑，Ctrl+F5。全程约 2 秒。

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;

// 64 Mi 个 int = 256 MiB，比 L3（约 24 MB）大十倍，绝不会被缓存糊弄
static const std::size_t ELEMS = 64ull * 1024 * 1024;

// 全局"保活"变量：让编译器不敢把求和循环删掉
static volatile std::uint64_t g_sink = 0;

// ---------- A：纯读求和 ----------
static double run_read(const std::vector<int>& data, std::size_t threads, std::size_t reps) {
    const std::size_t n = data.size();
    double best = std::numeric_limits<double>::max();
    std::uint64_t sink = 0;
    for (std::size_t r = 0; r < reps; ++r) {
        std::vector<std::uint64_t> partial(threads, 0);
        std::vector<std::thread> pool;
        pool.reserve(threads);

        const auto t0 = Clock::now();
        for (std::size_t t = 0; t < threads; ++t) {
            pool.emplace_back([&, t] {
                const std::size_t begin = n * t / threads;
                const std::size_t end   = n * (t + 1) / threads;
                // 4 条独立累加链：一条链会被"加法依赖"限在 1 元素/周期，
                // 拆成 4 条后编译器才能打包成 SIMD，真正撞到内存墙
                int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                const int* p = data.data();
                std::size_t i = begin;
                for (; i + 3 < end; i += 4) {
                    s0 += p[i];
                    s1 += p[i + 1];
                    s2 += p[i + 2];
                    s3 += p[i + 3];
                }
                for (; i < end; ++i) s0 += p[i];
                partial[t] = static_cast<std::uint64_t>(s0 + s1 + s2 + s3);
            });
        }
        for (auto& th : pool) th.join();
        const auto t1 = Clock::now();

        for (std::size_t t = 0; t < threads; ++t) sink += partial[t];
        best = std::min(best, std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    g_sink = sink;   // 写进 volatile 变量，循环就不可能被优化掉
    return best;
}

// ---------- B：C = A + B（读 2 份、写 1 份）----------
static double run_triad(const std::vector<int>& A, const std::vector<int>& B, std::vector<int>& C,
                        std::size_t threads, std::size_t reps) {
    const std::size_t n = A.size();
    double best = std::numeric_limits<double>::max();
    for (std::size_t r = 0; r < reps; ++r) {
        std::vector<std::thread> pool;
        pool.reserve(threads);

        const auto t0 = Clock::now();
        for (std::size_t t = 0; t < threads; ++t) {
            pool.emplace_back([&, t] {
                const std::size_t begin = n * t / threads;
                const std::size_t end   = n * (t + 1) / threads;
                const int* pa = A.data();
                const int* pb = B.data();
                int*       pc = C.data();
                for (std::size_t i = begin; i < end; ++i) pc[i] = pa[i] + pb[i];
            });
        }
        for (auto& th : pool) th.join();
        const auto t1 = Clock::now();

        best = std::min(best, std::chrono::duration<double, std::milli>(t1 - t0).count());
        // 每轮结束清一次 C 的标记位无意义，这里不清零：C 只写不读，数值不参与计算
    }
    return best;
}

static void print_row(const char* tag, std::size_t threads, double ms, double bytes_per_elem,
                      double base_ms) {
    const double gb = static_cast<double>(ELEMS) * bytes_per_elem / 1e9;
    const double gbs = gb / (ms / 1000.0);
    std::cout << std::left << std::setw(8) << tag
              << std::setw(10) << threads
              << std::setw(12) << std::fixed << std::setprecision(2) << ms
              << std::setw(12) << std::setprecision(2) << gbs
              << std::setw(12) << std::setprecision(2) << (base_ms / ms)
              << std::setprecision(2) << (gbs / threads) << "\n";
}

int main() {
    const std::size_t thread_counts[] = {1, 2, 4, 8, 14, 20};
    const std::size_t reps = 3;

    std::cout << "hardware_concurrency = " << std::thread::hardware_concurrency() << "\n";
    std::cout << "array = " << ELEMS << " int = " << ELEMS * 4 / (1024 * 1024) << " MiB (L3 ~ 24 MB)\n\n";

    std::vector<int> A(ELEMS, 1), B(ELEMS, 2), C(ELEMS, 0);

    std::cout << "--- A) read-only bandwidth ---\n";
    std::cout << std::left << std::setw(8) << "case"
              << std::setw(10) << "threads"
              << std::setw(12) << "time(ms)"
              << std::setw(12) << "GB/s"
              << std::setw(12) << "speedup"
              << "GB/s per thread\n";

    double base_read = 0.0;
    for (std::size_t t : thread_counts) {
        const double ms = run_read(A, t, reps);
        if (base_read == 0.0) base_read = ms;
        print_row("read", t, ms, 4.0, base_read);
    }

    std::cout << "\n--- B) triad  C = A + B  (2 reads + 1 write) ---\n";
    std::cout << std::left << std::setw(8) << "case"
              << std::setw(10) << "threads"
              << std::setw(12) << "time(ms)"
              << std::setw(12) << "GB/s"
              << std::setw(12) << "speedup"
              << "GB/s per thread\n";

    double base_triad = 0.0;
    for (std::size_t t : thread_counts) {
        const double ms = run_triad(A, B, C, t, reps);
        if (base_triad == 0.0) base_triad = ms;
        print_row("triad", t, ms, 12.0, base_triad);
    }

    std::cout << "\nReading:\n";
    std::cout << "  speedup rises until GB/s stops rising -> that plateau is the DRAM wall.\n";
    std::cout << "  triad counts 12 B per element; with write-allocate (RFO) the real traffic is ~16 B.\n";
    return 0;
}
