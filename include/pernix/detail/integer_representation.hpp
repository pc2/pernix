#ifndef PERNIX_DETAIL_INTEGER_REPRESENTATION_HPP
#define PERNIX_DETAIL_INTEGER_REPRESENTATION_HPP

#include <pernix/compat.h>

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
    static_assert(Bits >= 1 && Bits <= 32, "PERNIX supports bit widths 1 through 32");
    if constexpr (Bits == 32) {
        return std::numeric_limits<RawPackedValue>::max();
    } else {
        return (RawPackedValue{1} << Bits) - RawPackedValue{1};
    }
}

template <unsigned Bits>
constexpr SignedQuantizedValue sign_extend(const RawPackedValue value) noexcept {
    static_assert(Bits >= 1 && Bits <= 32, "PERNIX supports bit widths 1 through 32");
    if constexpr (Bits == 1) {
        return static_cast<SignedQuantizedValue>(value & RawPackedValue{1});
    } else {
        constexpr RawPackedValue sign_bit = RawPackedValue{1} << (Bits - 1U);
        constexpr i64 modulus             = i64{1} << Bits;
        const RawPackedValue masked       = value & bit_mask<Bits>();
        const i64 extended                = (masked & sign_bit) != 0 ? static_cast<i64>(masked) - modulus
                                                                    : static_cast<i64>(masked);
        return static_cast<SignedQuantizedValue>(extended);
    }
}

template <unsigned Bits, typename FloatT>
    requires((Bits >= 1 && Bits <= 32) && std::is_floating_point_v<FloatT>)
inline SignedQuantizedValue quantize_scalar(const FloatT input, const FloatT inverse_scale) noexcept {
    constexpr i64 minimum = Bits == 1 ? i64{0} : -(i64{1} << (Bits - 1U));
    constexpr i64 maximum = Bits == 1 ? i64{1} : (i64{1} << (Bits - 1U)) - i64{1};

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
