#ifndef PERNIX_DETAIL_EXECUTION_PARTITION_HPP
#define PERNIX_DETAIL_EXECUTION_PARTITION_HPP

#include <cstdint>

namespace pernix::detail::execution {
struct Range {
    std::uint64_t first = 0;
    std::uint64_t count = 0;
};

// A valid partition's start cannot exceed units: index * floor(units / workers)
// is bounded by units, so these operations cannot overflow uint64_t.
constexpr Range partition(const std::uint64_t units, const std::uint64_t workers,
                          const std::uint64_t index) noexcept {
    if (workers == 0 || index >= workers) {
        return {};
    }
    const auto base = units / workers;
    const auto remainder = units % workers;
    return {index * base + (index < remainder ? index : remainder), base + (index < remainder ? 1U : 0U)};
}
}  // namespace pernix::detail::execution

#endif  // PERNIX_DETAIL_EXECUTION_PARTITION_HPP
