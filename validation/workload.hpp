#ifndef PERNIX_VALIDATION_WORKLOAD_HPP
#define PERNIX_VALIDATION_WORKLOAD_HPP

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

#include <validation/operations.hpp>

namespace pernix::validation {
struct Workload {
    std::uint64_t nominal_bytes          = 0;
    std::uint64_t values                 = 0;
    std::uint32_t blocks                 = 0;
    std::uint64_t values_per_block       = 0;
    std::uint64_t logical_bytes          = 0;
    std::uint64_t input_bytes            = 0;
    std::uint64_t output_bytes           = 0;
    std::uint64_t buffer_footprint_bytes = 0;
    std::uint64_t compressed_bytes       = 0;
};

constexpr bool checked_multiply(const std::uint64_t lhs, const std::uint64_t rhs, std::uint64_t& output) noexcept {
    if (lhs != 0 && rhs > std::numeric_limits<std::uint64_t>::max() / lhs) {
        return false;
    }
    output = lhs * rhs;
    return true;
}

inline std::optional<Workload> make_workload(const Operation operation, const unsigned bit_width, const std::uint32_t block_bytes,
                                             const std::size_t float_bytes, const std::uint64_t nominal_bytes,
                                             const bool single_block = false) noexcept {
    if (bit_width == 0 || bit_width > 32 || block_bytes == 0 || float_bytes == 0) {
        return std::nullopt;
    }
    const std::uint64_t values_per_block        = (static_cast<std::uint64_t>(block_bytes) * 8U) / bit_width;
    const std::uint64_t logical_bytes_per_value = uses_float_values(operation) ? float_bytes : sizeof(std::uint32_t);
    std::uint64_t logical_bytes_per_block       = 0;
    if (values_per_block == 0 || !checked_multiply(values_per_block, logical_bytes_per_value, logical_bytes_per_block)) {
        return std::nullopt;
    }
    std::uint64_t blocks = 1;
    if (!single_block) {
        if (nominal_bytes == 0) {
            return std::nullopt;
        }
        blocks = nominal_bytes / logical_bytes_per_block + (nominal_bytes % logical_bytes_per_block != 0 ? 1U : 0U);
    }
    if (blocks == 0 || blocks > std::numeric_limits<std::uint32_t>::max()) {
        return std::nullopt;
    }

    Workload workload{};
    workload.nominal_bytes    = nominal_bytes;
    workload.blocks           = static_cast<std::uint32_t>(blocks);
    workload.values_per_block = values_per_block;
    if (!checked_multiply(blocks, values_per_block, workload.values) ||
        !checked_multiply(workload.values, logical_bytes_per_value, workload.logical_bytes) ||
        ((operation != Operation::Quantize && operation != Operation::Dequantize) &&
         !checked_multiply(blocks, block_bytes, workload.compressed_bytes))) {
        return std::nullopt;
    }

    switch (operation) {
        case Operation::Compress:
            workload.input_bytes  = workload.logical_bytes;
            workload.output_bytes = workload.compressed_bytes;
            break;
        case Operation::Decompress:
            workload.input_bytes  = workload.compressed_bytes;
            workload.output_bytes = workload.logical_bytes;
            break;
        case Operation::Quantize:
        case Operation::Pack:
            workload.input_bytes = workload.logical_bytes;
            if (!checked_multiply(workload.values, sizeof(std::uint32_t), workload.output_bytes)) {
                return std::nullopt;
            }
            if (operation == Operation::Pack) {
                workload.output_bytes = workload.compressed_bytes;
            }
            break;
        case Operation::Dequantize:
            if (!checked_multiply(workload.values, sizeof(std::uint32_t), workload.input_bytes)) {
                return std::nullopt;
            }
            workload.output_bytes = workload.logical_bytes;
            break;
        case Operation::Unpack:
            workload.input_bytes = workload.compressed_bytes;
            if (!checked_multiply(workload.values, sizeof(std::uint32_t), workload.output_bytes)) {
                return std::nullopt;
            }
            break;
    }
    if (workload.input_bytes > std::numeric_limits<std::uint64_t>::max() - workload.output_bytes) {
        return std::nullopt;
    }
    workload.buffer_footprint_bytes = workload.input_bytes + workload.output_bytes;
    return workload;
}

struct BlockRange {
    std::uint64_t first = 0;
    std::uint64_t count = 0;
};

constexpr BlockRange partition_blocks(const std::uint64_t blocks, const std::uint64_t partitions, const std::uint64_t partition) noexcept {
    if (partitions == 0 || partition >= partitions) {
        return {};
    }
    const std::uint64_t base         = blocks / partitions;
    const std::uint64_t remainder    = blocks % partitions;
    const std::uint64_t extra_before = partition < remainder ? partition : remainder;
    return {partition * base + extra_before, base + (partition < remainder ? 1U : 0U)};
}
}  // namespace pernix::validation

#endif  // PERNIX_VALIDATION_WORKLOAD_HPP
