#ifndef PERNIX_VALIDATION_EXECUTION_HPP
#define PERNIX_VALIDATION_EXECUTION_HPP

#include <atomic>
#include <cstdint>
#include <string_view>

#include <validation/workload.hpp>

#if defined(PERNIX_BENCHMARK_OPENMP)
#include <omp.h>
#endif

namespace pernix::validation {
enum class ExecutionPolicy : std::uint8_t {
    Sequential,
    OpenMp,
};

constexpr std::string_view execution_policy_name(const ExecutionPolicy policy) noexcept {
    return policy == ExecutionPolicy::Sequential ? "sequential" : "openmp";
}

template <typename Callback>
int execute_block_ranges(const ExecutionPolicy policy, const std::uint64_t blocks, const unsigned requested_threads, Callback&& callback,
                         unsigned* actual_threads = nullptr) {
    if (actual_threads != nullptr) {
        *actual_threads = 1;
    }
    if (policy == ExecutionPolicy::Sequential) {
        return callback(0, blocks);
    }
#if defined(PERNIX_BENCHMARK_OPENMP)
    if (requested_threads == 0) {
        return -1;
    }
    std::atomic<int> result{0};
    unsigned team_size = 1;
#pragma omp parallel num_threads(requested_threads) shared(team_size, result)
    {
        const auto team  = static_cast<std::uint64_t>(omp_get_num_threads());
        const auto index = static_cast<std::uint64_t>(omp_get_thread_num());
#pragma omp single
        team_size        = static_cast<unsigned>(team);
        const auto range = partition_blocks(blocks, team, index);
        if (range.count != 0) {
            const int status = callback(range.first, range.count);
            if (status != 0) {
                int expected = 0;
                static_cast<void>(result.compare_exchange_strong(expected, status));
            }
        }
    }
    if (actual_threads != nullptr) {
        *actual_threads = team_size;
    }
    return result.load();
#else
    static_cast<void>(blocks);
    static_cast<void>(requested_threads);
    static_cast<void>(callback);
    return -1;
#endif
}
}  // namespace pernix::validation

#endif  // PERNIX_VALIDATION_EXECUTION_HPP
