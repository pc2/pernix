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
