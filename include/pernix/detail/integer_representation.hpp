#ifndef PERNIX_DETAIL_INTEGER_REPRESENTATION_HPP
#define PERNIX_DETAIL_INTEGER_REPRESENTATION_HPP

#include <pernix/compat.h>
#include <pernix/detail/codec_contract.hpp>
#include <pernix/detail/layout.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace pernix::detail {
using SignedQuantizedValue   = i32;
using UnsignedQuantizedValue = u32;
using RawPackedValue         = u32;

template <unsigned Bits>
constexpr RawPackedValue bit_mask() noexcept {
    static_assert(Bits >= min_bit_width && Bits <= max_bit_width, "PERNIX supports bit widths 1 through 32");
    return static_cast<RawPackedValue>(codec_contract::raw_mask(Bits));
}

template <unsigned Bits>
constexpr SignedQuantizedValue sign_extend(const RawPackedValue value) noexcept {
    static_assert(Bits >= min_bit_width && Bits <= max_bit_width, "PERNIX supports bit widths 1 through 32");
    return static_cast<SignedQuantizedValue>(codec_contract::sign_extend(value, Bits));
}

template <unsigned Bits, typename FloatT>
    requires((Bits >= min_bit_width && Bits <= max_bit_width) && std::is_floating_point_v<FloatT>)
inline SignedQuantizedValue quantize_scalar(const FloatT input, const FloatT inverse_scale) noexcept {
    constexpr i64 minimum = codec_contract::signed_minimum(Bits);
    constexpr i64 maximum = codec_contract::signed_maximum(Bits);

    const FloatT scaled = input * inverse_scale;
    if (std::isnan(scaled)) {
        return 0;
    }

    // Compare in double so float32 values near a large width's endpoints are
    // tested against the exact integer limits. Casting the limits to FloatT
    // depends on the active rounding mode and can otherwise undersaturate.
    const double scaled_exact = static_cast<double>(scaled);
    if (scaled_exact <= static_cast<double>(minimum)) {
        return static_cast<SignedQuantizedValue>(minimum);
    }
    if (scaled_exact >= static_cast<double>(maximum)) {
        return static_cast<SignedQuantizedValue>(maximum);
    }
    return static_cast<SignedQuantizedValue>(std::lrint(scaled));
}

template <typename IntegerT, typename FloatT>
    requires(std::is_integral_v<IntegerT> && std::is_floating_point_v<FloatT>)
inline FloatT dequantize_scalar(const IntegerT input, const FloatT scale) noexcept {
    return static_cast<FloatT>(input) * scale;
}
}  // namespace pernix::detail

#endif  // PERNIX_DETAIL_INTEGER_REPRESENTATION_HPP
