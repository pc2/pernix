#ifndef PERNIX_FALLBACK_COMMON_H
#define PERNIX_FALLBACK_COMMON_H

#include <pernix/compat.h>
#include <pernix/detail/batch_sizes.hpp>
#include <pernix/detail/integer_representation.hpp>

#include <algorithm>
#include <cmath>
#include <type_traits>

namespace pernix::internal {

template <u8 BIT_WIDTH, typename FloatT, typename T>
    requires(BIT_WIDTH >= 1 && BIT_WIDTH <= 32 && std::is_floating_point_v<FloatT> && std::is_integral_v<T>)
__always_inline T quantize_clamped(const FloatT input, const FloatT scale) {
    static_assert(std::is_same_v<T, i32>, "PERNIX quantization produces signed 32-bit values");
    return static_cast<T>(detail::quantize_scalar<BIT_WIDTH>(input, scale));
}

template <typename T, typename FloatT>
    requires(std::is_integral_v<T> && std::is_floating_point_v<FloatT>)
__always_inline FloatT dequantize(const T input, const FloatT scale) {
    return detail::dequantize_scalar(input, scale);
}

template <u8 BIT_WIDTH>
    requires(BIT_WIDTH >= 1 && BIT_WIDTH <= 32)
__always_inline constexpr i32 sign_extend(const u32 value) noexcept {
    return detail::sign_extend<BIT_WIDTH>(value);
}
}  // namespace pernix::internal

#endif  // PERNIX_FALLBACK_COMMON_H
