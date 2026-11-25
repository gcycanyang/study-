
#include <chrono>
#include <cstdint>
#include <iostream>
#include <vector>

int main() {
    constexpr std::size_t N = 64 * 1024 * 1024;

    // 64M 个 int，约 256 MiB
    std::vector<int> arr(N, 1);

    volatile std::uint64_t result = 0;

    for (std::size_t stride : {1, 4, 16, 64, 256, 1024}) {
        auto start = std::chrono::steady_clock::now();

        std::uint64_t sum = 0;

        for (int repeat = 0; repeat < 3; ++repeat) {
            for (std::size_t i = 0; i < N; i += stride) {
                sum += arr[i];
            }
        }

        auto end = std::chrono::steady_clock::now();

        result = sum;

        auto elapsed =
                std::chrono::duration<double, std::milli>(
                        end - start
                ).count();

        std::cout
                << "stride = " << stride
                << ", time = " << elapsed << " ms"
                << ", sum = " << result
                << '\n';
    }

    return 0;
}
