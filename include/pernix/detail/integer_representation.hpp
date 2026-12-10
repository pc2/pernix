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

    // Keep the ordinary path in FloatT so float32 can use lrintf. Its width-32
    // maximum rounds to 2^31, so handle that boundary before integer conversion.
    const FloatT upper = static_cast<FloatT>(maximum);
    const FloatT lower = static_cast<FloatT>(minimum);
    if constexpr (Bits == 32 && std::is_same_v<FloatT, float>) {
        if (scaled >= upper) {
            return static_cast<SignedQuantizedValue>(maximum);
        }
        if (scaled <= lower) {
            return static_cast<SignedQuantizedValue>(minimum);
        }
        return static_cast<SignedQuantizedValue>(std::lrint(scaled));
    } else {
        const FloatT clamped = std::clamp(scaled, lower, upper);
        const long rounded   = std::lrint(clamped);
        if constexpr (std::numeric_limits<FloatT>::digits < Bits - 1U) {
            if (rounded < minimum) {
                return static_cast<SignedQuantizedValue>(minimum);
            }
            if (rounded > maximum) {
                return static_cast<SignedQuantizedValue>(maximum);
            }
        }
        return static_cast<SignedQuantizedValue>(rounded);
    }
}

template <typename IntegerT, typename FloatT>
    requires(std::is_integral_v<IntegerT> && std::is_floating_point_v<FloatT>)
inline FloatT dequantize_scalar(const IntegerT input, const FloatT scale) noexcept {
    return static_cast<FloatT>(input) * scale;
}
}  // namespace pernix::detail

#endif  // PERNIX_DETAIL_INTEGER_REPRESENTATION_HPP
