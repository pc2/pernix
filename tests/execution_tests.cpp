#include <pernix/detail/execution/partition.hpp>
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>

TEST(ExecutionPartitionTest, CoversRangesWithoutOverflow) {
    using pernix::detail::execution::partition;
    for (const auto count : std::array<std::uint64_t, 7>{0, 1, 2, 17, 101, 1000001, std::numeric_limits<std::uint64_t>::max()}) {
        for (const auto workers : std::array<std::uint64_t, 6>{1, 2, 3, 7, 17, 101}) {
            std::uint64_t next = 0;
            std::uint64_t smallest = std::numeric_limits<std::uint64_t>::max(), largest = 0;
            for (std::uint64_t index = 0; index < workers; ++index) {
                const auto range = partition(count, workers, index);
                ASSERT_EQ(range.first, next);
                ASSERT_LE(range.count, count - next);
                next += range.count;
                smallest = std::min(smallest, range.count);
                largest = std::max(largest, range.count);
            }
            EXPECT_EQ(next, count);
            EXPECT_LE(largest - smallest, 1U);
        }
    }
    EXPECT_EQ(partition(10, 0, 0).count, 0U);
    EXPECT_EQ(partition(10, 2, 2).count, 0U);
}

#include <pernix/execution.hpp>
#include <cfenv>
#include <stdexcept>
#include <thread>
#include <vector>
#if defined(_OPENMP)
#include <omp.h>
#endif

TEST(ExecutionPolicyTest, SequentialVisitsWholeRangeAndEmptyWorkIsNoop) {
    using namespace pernix::execution;
    unsigned calls = 0;
    Report report;
    auto callback = [&](Range range) {
        ++calls;
        EXPECT_EQ(range.first, 0U);
        EXPECT_EQ(range.count, 37U);
        return PERNIX_STATUS_OK;
    };
    EXPECT_EQ(execute_ranges(Sequential{}, 37, 1, callback, &report), PERNIX_STATUS_OK);
    EXPECT_EQ(calls, 1U);
    EXPECT_EQ(report.effective, EffectivePolicy::Sequential);
    EXPECT_EQ(execute_ranges(Sequential{}, 0, 1, callback, &report), PERNIX_STATUS_OK);
    EXPECT_EQ(calls, 1U);
    EXPECT_EQ(report.fallback, FallbackReason::Empty);
}

TEST(ExecutionPolicyTest, OpenMPAvailabilityFallbackAndBalancedExecution) {
    using namespace pernix::execution;
    std::array<unsigned, 103> values{};
    Report report;
    auto callback = [&](Range range) {
        for (auto index = range.first; index < range.first + range.count; ++index) ++values[index];
        return PERNIX_STATUS_OK;
    };
    OpenMP policy{.threads = 4, .min_bytes_per_thread = 65536, .force_parallel = false};
    const auto status = execute_ranges(policy, values.size(), sizeof(values[0]), callback, &report);
    if (!openmp_available()) {
        EXPECT_EQ(status, PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION);
        return;
    }
    ASSERT_EQ(status, PERNIX_STATUS_OK);
    EXPECT_EQ(report.effective, EffectivePolicy::Sequential);
    EXPECT_EQ(report.fallback, FallbackReason::Threshold);
    policy.force_parallel = true;
    ASSERT_EQ(execute_ranges(policy, values.size(), sizeof(values[0]), callback, &report), PERNIX_STATUS_OK);
    EXPECT_EQ(report.effective, EffectivePolicy::OpenMPExecution);
    EXPECT_EQ(report.requested_threads, 4U);
    EXPECT_GE(report.actual_threads, 1U);
    EXPECT_LE(report.actual_threads, 4U);
    for (auto value : values) EXPECT_EQ(value, 2U);
    policy.threads = 0;
    ASSERT_EQ(execute_ranges(policy, values.size(), sizeof(values[0]), callback, &report), PERNIX_STATUS_OK);
    EXPECT_EQ(report.requested_threads, 0U);
    EXPECT_GE(report.actual_threads, 1U);
    EXPECT_LE(report.actual_threads, values.size());
    for (auto value : values) EXPECT_EQ(value, 3U);
    policy.threads = std::numeric_limits<unsigned>::max();
    EXPECT_EQ(execute_ranges(policy, values.size(), sizeof(values[0]), callback), PERNIX_STATUS_INVALID_ARGUMENT);
}

TEST(ExecutionPolicyTest, WorkerFailuresAndExceptionsAreReported) {
    using namespace pernix::execution;
    if (!openmp_available()) GTEST_SKIP() << "OpenMP disabled";
    const OpenMP policy{.threads = 4, .min_bytes_per_thread = 0, .force_parallel = true};
    auto failing = [](Range range) -> pernix_status {
        return range.first == 0 ? PERNIX_STATUS_UNSUPPORTED_BACKEND : PERNIX_STATUS_INVALID_ARGUMENT;
    };
    EXPECT_EQ(execute_ranges(policy, 19, 1, failing), PERNIX_STATUS_UNSUPPORTED_BACKEND);
    auto throwing = [](Range) -> pernix_status { throw std::bad_alloc{}; };
    EXPECT_EQ(execute_ranges(policy, 19, 1, throwing), PERNIX_STATUS_OUT_OF_MEMORY);
}

TEST(ExecutionPolicyTest, OpenMPWorkersUseCallerRoundingMode) {
    using namespace pernix::execution;
    if (!openmp_available()) GTEST_SKIP() << "OpenMP disabled";
    const int initial = std::fegetround();
    ASSERT_NE(initial, -1);
    std::array<int, 64> seen{};
    const OpenMP policy{.threads = 4, .min_bytes_per_thread = 0, .force_parallel = true};
    for (const int mode : {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO}) {
        ASSERT_EQ(std::fesetround(mode), 0);
        auto callback = [&](Range range) {
            for (auto index = range.first; index < range.first + range.count; ++index) seen[index] = std::fegetround();
            return PERNIX_STATUS_OK;
        };
        ASSERT_EQ(execute_ranges(policy, seen.size(), sizeof(seen[0]), callback), PERNIX_STATUS_OK);
        EXPECT_TRUE(std::all_of(seen.begin(), seen.end(), [mode](int value) { return value == mode; }));
        EXPECT_EQ(std::fegetround(), mode);
    }
    EXPECT_EQ(std::fesetround(initial), 0);
}

TEST(ExecutionPolicyTest, IndependentConcurrentCallersUseDisjointOutputs) {
    using namespace pernix::execution;
    if (!openmp_available()) GTEST_SKIP() << "OpenMP disabled";
    constexpr unsigned clients = 4;
    std::array<std::array<unsigned, 257>, clients> outputs{};
    std::array<pernix_status, clients> statuses{};
    std::vector<std::thread> threads;
    for (unsigned client = 0; client < clients; ++client) {
        threads.emplace_back([&, client] {
            auto callback = [&](Range range) {
                for (auto i = range.first; i < range.first + range.count; ++i) outputs[client][i] = client + 1;
                return PERNIX_STATUS_OK;
            };
            statuses[client] = execute_ranges(OpenMP{.threads = 2, .min_bytes_per_thread = 0, .force_parallel = true},
                                               outputs[client].size(), sizeof(unsigned), callback);
        });
    }
    for (auto& thread : threads) thread.join();
    for (unsigned client = 0; client < clients; ++client) {
        EXPECT_EQ(statuses[client], PERNIX_STATUS_OK);
        EXPECT_TRUE(std::all_of(outputs[client].begin(), outputs[client].end(),
                                [client](unsigned value) { return value == client + 1; }));
    }
}

#if defined(_OPENMP)
TEST(ExecutionPolicyTest, NestedCallsUseCallerThreadWithoutNestedTeam) {
    using namespace pernix::execution;
    if (!openmp_available()) GTEST_SKIP() << "OpenMP disabled";
    std::array<Report, 2> reports{};
    std::array<int, 2> results{};
#pragma omp parallel num_threads(2) shared(reports, results)
    {
        const auto index = static_cast<unsigned>(omp_get_thread_num());
        if (index < reports.size()) {
            results[index] = execute_ranges(OpenMP{.threads = 4, .min_bytes_per_thread = 0, .force_parallel = true}, 17, 1,
                [&](Range range) { return range.first == 0 && range.count == 17 ? PERNIX_STATUS_OK : PERNIX_STATUS_INVALID_ARGUMENT; },
                &reports[index]);
        }
    }
    EXPECT_EQ(results[0], PERNIX_STATUS_OK);
    EXPECT_EQ(reports[0].fallback, FallbackReason::Nested);
    EXPECT_EQ(reports[0].effective, EffectivePolicy::Sequential);
}
#endif
