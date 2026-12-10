#ifndef PERNIX_DETAIL_LAYOUT_HPP
#define PERNIX_DETAIL_LAYOUT_HPP

#include <pernix/compat.h>

namespace pernix::detail {
inline constexpr u8 min_bit_width     = 1;
inline constexpr u8 max_bit_width     = 32;
inline constexpr u32 fixed_block_size = 64;

constexpr bool is_valid_bit_width(const u8 bit_width) noexcept {
    return bit_width >= min_bit_width && bit_width <= max_bit_width;
}

constexpr bool is_valid_block_size(const u32 block_size) noexcept {
    return block_size == 64 || block_size == 128 || block_size == 256 || block_size == 512 || block_size == 1024;
}

constexpr u32 elements_per_block(const u8 bit_width, const u32 block_size = fixed_block_size) noexcept {
    return is_valid_bit_width(bit_width) && is_valid_block_size(block_size) ? (block_size * 8U) / bit_width : 0;
}

template <unsigned Bits, usize BlockBytes = fixed_block_size>
struct BlockLayout {
    static_assert(Bits >= min_bit_width && Bits <= max_bit_width, "PERNIX supports bit widths 1 through 32");
    static_assert(is_valid_block_size(static_cast<u32>(BlockBytes)), "unsupported PERNIX block size");

    static constexpr usize bytes   = BlockBytes;
    static constexpr usize values  = (BlockBytes * 8U) / Bits;
    static constexpr unsigned bits = Bits;
};
}  // namespace pernix::detail

#endif  // PERNIX_DETAIL_LAYOUT_HPP
