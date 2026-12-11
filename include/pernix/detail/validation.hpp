#ifndef PERNIX_DETAIL_VALIDATION_HPP
#define PERNIX_DETAIL_VALIDATION_HPP

#include <pernix/detail/batch_sizes.hpp>
#include <pernix/detail/layout.hpp>
#include <pernix/pernix.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <span>

namespace pernix::detail {
template <typename InputT, typename OutputT>
inline bool spans_overlap(const std::span<const InputT> input, const std::span<OutputT> output) noexcept {
    if (input.empty() || output.empty()) return false;
    if (input.data() == nullptr || output.data() == nullptr) return true;
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    if (input.size() > max / sizeof(InputT) || output.size() > max / sizeof(OutputT)) return true;
    const auto first = reinterpret_cast<std::uintptr_t>(input.data());
    const auto second = reinterpret_cast<std::uintptr_t>(output.data());
    return first <= second ? second - first < input.size() * sizeof(InputT)
                           : first - second < output.size() * sizeof(OutputT);
}
template <typename FloatT>
inline bool is_valid_scale(const FloatT scale) noexcept {
    return std::isfinite(scale) && scale > FloatT{0};
}

template <typename FloatT>
inline pernix_status validate_compress_spans(const u8 bit_width, const u32 block_size, const std::span<const FloatT> input,
                                             const std::span<u8> output, const u32 blocks) noexcept {
    if (!is_valid_bit_width(bit_width)) {
        return PERNIX_STATUS_UNSUPPORTED_BIT_WIDTH;
    }
    if (!is_valid_block_size(block_size)) {
        return PERNIX_STATUS_UNSUPPORTED_BLOCK_SIZE;
    }
    if (blocks == 0) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }

    usize required_input  = 0;
    usize required_output = 0;
    if (!checked_batch_sizes(block_size, elements_per_block(bit_width, block_size), blocks, required_input, required_output)) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }
    return input.size() >= required_input && output.size() >= required_output ? PERNIX_STATUS_OK : PERNIX_STATUS_INVALID_ARGUMENT;
}

template <typename FloatT>
inline pernix_status validate_decompress_spans(const u8 bit_width, const u32 block_size, const std::span<const u8> input,
                                               const std::span<FloatT> output, const u32 blocks) noexcept {
    if (!is_valid_bit_width(bit_width)) {
        return PERNIX_STATUS_UNSUPPORTED_BIT_WIDTH;
    }
    if (!is_valid_block_size(block_size)) {
        return PERNIX_STATUS_UNSUPPORTED_BLOCK_SIZE;
    }
    if (blocks == 0) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }

    usize required_output = 0;
    usize required_input  = 0;
    if (!checked_batch_sizes(block_size, elements_per_block(bit_width, block_size), blocks, required_output, required_input)) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }
    return input.size() >= required_input && output.size() >= required_output ? PERNIX_STATUS_OK : PERNIX_STATUS_INVALID_ARGUMENT;
}
}  // namespace pernix::detail

#endif  // PERNIX_DETAIL_VALIDATION_HPP
