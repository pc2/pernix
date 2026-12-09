#ifndef PERNIX_VALIDATION_ORACLE_HPP
#define PERNIX_VALIDATION_ORACLE_HPP

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace pernix::validation {
constexpr std::uint32_t raw_value_mask(const unsigned bit_width) noexcept {
    return bit_width >= 32 ? std::numeric_limits<std::uint32_t>::max() : ((std::uint32_t{1} << bit_width) - 1U);
}

constexpr std::int64_t signed_minimum(const unsigned bit_width) noexcept {
    return bit_width == 1 ? 0 : -(std::int64_t{1} << (bit_width - 1U));
}

constexpr std::int64_t signed_maximum(const unsigned bit_width) noexcept {
    return bit_width == 1 ? 1 : ((std::int64_t{1} << (bit_width - 1U)) - 1);
}

template <typename FloatT>
std::int32_t quantize_oracle(const FloatT input, const FloatT inverse_scale, const unsigned bit_width) {
    const double scaled = static_cast<double>(input * inverse_scale);
    if (std::isnan(scaled)) {
        return 0;
    }
    const auto clamped = std::clamp(scaled, static_cast<double>(signed_minimum(bit_width)), static_cast<double>(signed_maximum(bit_width)));
    return static_cast<std::int32_t>(std::lrint(clamped));
}

inline bool pack_raw_values(const std::span<const std::uint32_t> values, const unsigned bit_width, const std::size_t block_bytes,
                            const std::span<std::uint8_t> output) {
    if (bit_width == 0 || bit_width > 32 || block_bytes == 0) {
        return false;
    }
    const std::size_t values_per_block = (block_bytes * 8U) / bit_width;
    if (values_per_block == 0 || values.size() % values_per_block != 0) {
        return false;
    }
    const std::size_t blocks = values.size() / values_per_block;
    if (blocks > std::numeric_limits<std::size_t>::max() / block_bytes || output.size() < blocks * block_bytes) {
        return false;
    }
    std::fill_n(output.begin(), blocks * block_bytes, std::uint8_t{0});

    for (std::size_t block = 0; block < blocks; ++block) {
        const auto output_offset = block * block_bytes;
        const auto input_offset  = block * values_per_block;
        for (std::size_t index = 0; index < values_per_block; ++index) {
            const std::uint32_t raw     = values[input_offset + index] & raw_value_mask(bit_width);
            const std::size_t first_bit = index * bit_width;
            for (unsigned bit = 0; bit < bit_width; ++bit) {
                if (((raw >> bit) & 1U) != 0U) {
                    const std::size_t output_bit = first_bit + bit;
                    output[output_offset + output_bit / 8U] |= static_cast<std::uint8_t>(1U << (output_bit % 8U));
                }
            }
        }
    }
    return true;
}

inline bool unpack_raw_values(const std::span<const std::uint8_t> input, const unsigned bit_width, const std::size_t block_bytes,
                              const std::size_t blocks, const std::span<std::uint32_t> output) {
    if (bit_width == 0 || bit_width > 32 || block_bytes == 0) {
        return false;
    }
    const std::size_t values_per_block = (block_bytes * 8U) / bit_width;
    if (values_per_block == 0 || blocks > std::numeric_limits<std::size_t>::max() / block_bytes ||
        blocks > std::numeric_limits<std::size_t>::max() / values_per_block || input.size() < blocks * block_bytes ||
        output.size() < blocks * values_per_block) {
        return false;
    }

    for (std::size_t block = 0; block < blocks; ++block) {
        const auto input_offset  = block * block_bytes;
        const auto output_offset = block * values_per_block;
        for (std::size_t index = 0; index < values_per_block; ++index) {
            const std::size_t first_bit = index * bit_width;
            std::uint32_t raw           = 0;
            for (unsigned bit = 0; bit < bit_width; ++bit) {
                const std::size_t input_bit = first_bit + bit;
                const std::uint32_t source  = input[input_offset + input_bit / 8U];
                raw |= ((source >> (input_bit % 8U)) & 1U) << bit;
            }
            output[output_offset + index] = raw;
        }
    }
    return true;
}

inline std::int32_t interpret_signed(const std::uint32_t raw_value, const unsigned bit_width) noexcept {
    const std::uint32_t raw = raw_value & raw_value_mask(bit_width);
    if (bit_width == 1) {
        return static_cast<std::int32_t>(raw);
    }
    if (bit_width == 32) {
        return std::bit_cast<std::int32_t>(raw);
    }
    const std::uint32_t sign_bit = std::uint32_t{1} << (bit_width - 1U);
    if ((raw & sign_bit) == 0U) {
        return static_cast<std::int32_t>(raw);
    }
    return static_cast<std::int32_t>(static_cast<std::int64_t>(raw) - (std::int64_t{1} << bit_width));
}

template <typename FloatT>
bool dequantize_oracle(const std::span<const std::uint8_t> input, const unsigned bit_width, const std::size_t block_bytes,
                       const std::size_t blocks, const FloatT scale, const bool sign_values, const std::span<FloatT> output) {
    if (bit_width == 0 || bit_width > 32 || block_bytes == 0 || block_bytes > std::numeric_limits<std::size_t>::max() / 8U) {
        return false;
    }
    const std::size_t values_per_block = (block_bytes * 8U) / bit_width;
    if (values_per_block == 0 || blocks > std::numeric_limits<std::size_t>::max() / values_per_block) {
        return false;
    }
    std::vector<std::uint32_t> raw(blocks * values_per_block);
    if (!unpack_raw_values(input, bit_width, block_bytes, blocks, raw) || output.size() < raw.size()) {
        return false;
    }
    for (std::size_t index = 0; index < raw.size(); ++index) {
        const FloatT value = sign_values ? static_cast<FloatT>(interpret_signed(raw[index], bit_width)) : static_cast<FloatT>(raw[index]);
        output[index]      = value * scale;
    }
    return true;
}

template <typename FloatT>
bool compress_oracle(const std::span<const FloatT> input, const unsigned bit_width, const std::size_t block_bytes,
                     const FloatT inverse_scale, const std::span<std::uint8_t> output) {
    if (bit_width == 0 || bit_width > 32 || block_bytes == 0) {
        return false;
    }
    const std::size_t values_per_block = (block_bytes * 8U) / bit_width;
    if (values_per_block == 0 || input.size() % values_per_block != 0) {
        return false;
    }
    std::vector<std::uint32_t> raw(input.size());
    for (std::size_t index = 0; index < input.size(); ++index) {
        raw[index] = static_cast<std::uint32_t>(quantize_oracle(input[index], inverse_scale, bit_width));
    }
    return pack_raw_values(raw, bit_width, block_bytes, output);
}
}  // namespace pernix::validation

#endif  // PERNIX_VALIDATION_ORACLE_HPP
