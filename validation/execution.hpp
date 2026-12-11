#ifndef PERNIX_VALIDATION_EXECUTION_HPP
#define PERNIX_VALIDATION_EXECUTION_HPP

#include <pernix/execution.hpp>
#include <cstdint>
#include <string_view>
#include <validation/workload.hpp>

namespace pernix::validation {
enum class ExecutionPolicy : std::uint8_t { Sequential, OpenMp };

constexpr std::string_view execution_policy_name(const ExecutionPolicy policy) noexcept {
    return policy == ExecutionPolicy::Sequential ? "sequential" : "openmp";
}

template <typename Callback>
int execute_block_ranges(const ExecutionPolicy policy, const std::uint64_t blocks, const unsigned requested_threads, Callback&& callback,
                         unsigned* actual_threads = nullptr) {
    execution::Report report;
    auto invoke = [&](const execution::Range range) { return callback(range.first, range.count); };
    pernix_status status;
    if (policy == ExecutionPolicy::Sequential) {
        status = execution::execute_ranges(execution::Sequential{}, blocks, 1, invoke, &report);
    } else {
        if (requested_threads == 0 || !execution::openmp_available()) return -1;
        status = execution::execute_ranges(execution::OpenMP{.threads = requested_threads, .min_bytes_per_thread = 0,
                                                               .force_parallel = true}, blocks, 1, invoke, &report);
    }
    if (actual_threads != nullptr) *actual_threads = report.actual_threads;
    return static_cast<int>(status);
}
}  // namespace pernix::validation

#endif  // PERNIX_VALIDATION_EXECUTION_HPP
