#ifndef PERNIX_DETAIL_LAYOUT_HPP
#define PERNIX_DETAIL_LAYOUT_HPP

#include <pernix/compat.h>

#include <array>
#include <bit>
#include <cstddef>

namespace pernix::detail {
inline constexpr u8 min_bit_width = 1;
inline constexpr u8 max_bit_width = 32;
inline constexpr usize supported_bit_width_count = static_cast<usize>(max_bit_width - min_bit_width) + 1U;
inline constexpr usize bit_width_table_size = supported_bit_width_count + 1U;

inline constexpr u32 min_block_bytes = 64;
inline constexpr u32 max_block_bytes = 1024;
inline constexpr usize supported_block_size_count =
    static_cast<usize>(std::bit_width(max_block_bytes) - std::bit_width(min_block_bytes)) + 1U;
inline constexpr u32 fixed_block_size = min_block_bytes;

inline constexpr std::array<u32, supported_block_size_count> supported_block_sizes = [] {
    std::array<u32, supported_block_size_count> sizes{};
    for (usize index = 0; index < sizes.size(); ++index) {
        sizes[index] = min_block_bytes << index;
    }
    return sizes;
}();

inline constexpr u16 supported_block_size_mask = static_cast<u16>((u32{1} << supported_block_size_count) - 1U);

constexpr bool is_valid_bit_width(const u8 bit_width) noexcept {
    return bit_width >= min_bit_width && bit_width <= max_bit_width;
}

constexpr usize bit_width_index(const u8 bit_width) noexcept {
    return is_valid_bit_width(bit_width) ? static_cast<usize>(bit_width - min_bit_width) : supported_bit_width_count;
}

constexpr bool is_valid_block_size(const usize block_size) noexcept {
    return block_size >= min_block_bytes && block_size <= max_block_bytes && std::has_single_bit(block_size);
}

// Unsupported values return supported_block_size_count, outside the valid index range.
constexpr usize block_size_index(const usize block_size) noexcept {
    return is_valid_block_size(block_size)
               ? static_cast<usize>(std::countr_zero(block_size) - std::countr_zero(min_block_bytes))
               : supported_block_size_count;
}

constexpr u32 block_size_from_index(const usize index) noexcept {
    return index < supported_block_size_count ? min_block_bytes << index : 0U;
}

constexpr u16 block_size_bit(const usize block_size) noexcept {
    const usize index = block_size_index(block_size);
    return index < supported_block_size_count ? static_cast<u16>(u16{1} << index) : u16{0};
}

constexpr u32 elements_per_block(const u8 bit_width, const u32 block_size = fixed_block_size) noexcept {
    return is_valid_bit_width(bit_width) && is_valid_block_size(block_size) ? (block_size * 8U) / bit_width : 0;
}

template <unsigned Bits, usize BlockBytes = fixed_block_size>
struct BlockLayout {
    static_assert(Bits >= min_bit_width && Bits <= max_bit_width, "PERNIX supports bit widths 1 through 32");
    static_assert(is_valid_block_size(BlockBytes), "unsupported PERNIX block size");

    static constexpr usize bytes   = BlockBytes;
    static constexpr usize values  = (BlockBytes * 8U) / Bits;
    static constexpr unsigned bits = Bits;
};

consteval bool block_geometry_is_consistent() {
    if (!std::has_single_bit(min_block_bytes) || !std::has_single_bit(max_block_bytes) ||
        supported_block_sizes.size() != supported_block_size_count ||
        block_size_from_index(0) != min_block_bytes ||
        block_size_from_index(supported_block_size_count - 1U) != max_block_bytes ||
        supported_block_size_mask != 0b11111U) {
        return false;
    }

    for (usize index = 0; index < supported_block_size_count; ++index) {
        const u32 bytes = block_size_from_index(index);
        if (supported_block_sizes[index] != bytes || !is_valid_block_size(bytes) || block_size_index(bytes) != index ||
            block_size_bit(bytes) != static_cast<u16>(u16{1} << index)) {
            return false;
        }
    }
    return true;
}

static_assert(supported_bit_width_count == 32);
static_assert(min_bit_width == 1 && max_bit_width == 32);
static_assert(min_block_bytes == 64 && max_block_bytes == 1024);
static_assert(block_geometry_is_consistent());
static_assert(!is_valid_block_size(0));
static_assert(!is_valid_block_size(32));
static_assert(!is_valid_block_size(96));
static_assert(!is_valid_block_size(2048));
}  // namespace pernix::detail

#endif  // PERNIX_DETAIL_LAYOUT_HPP
