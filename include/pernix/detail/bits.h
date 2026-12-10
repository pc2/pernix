#ifndef PERNIX_DETAIL_BITS_H
#define PERNIX_DETAIL_BITS_H

#include <pernix/compat.h>
#include <pernix/detail/integer_representation.hpp>

namespace pernix::detail {
template <u8 BitWidth>
constexpr u32 low_bit_mask() {
    static_assert(BitWidth >= 1 && BitWidth <= 32, "low_bit_mask supports widths from 1 through 32");
    return bit_mask<BitWidth>();
}
}  // namespace pernix::detail

#endif  // PERNIX_DETAIL_BITS_H
