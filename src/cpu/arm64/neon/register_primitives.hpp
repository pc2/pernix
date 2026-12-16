#ifndef PERNIX_ARM64_NEON_REGISTER_PRIMITIVES_HPP
#define PERNIX_ARM64_NEON_REGISTER_PRIMITIVES_HPP

#include <pernix/detail/integer_representation.hpp>

#include <arm_neon.h>

#include <cstddef>
#include <limits>
#include <type_traits>

namespace pernix::internal::neon_register {

inline uint32x4_t accumulate_packed_fields(const uint32x4_t accumulated, const uint32x4_t values,
                                           const int32x4_t shifts) noexcept {
    return vorrq_u32(accumulated, vshlq_u32(values, shifts));
}

template <unsigned Bits>
inline constexpr i64 minimum = Bits == 1U ? i64{0} : -(i64{1} << (Bits - 1U));

template <unsigned Bits>
inline constexpr i64 maximum = Bits == 1U ? i64{1} : (i64{1} << (Bits - 1U)) - 1;

template <unsigned Bits>
inline int32x4_t quantize_f32(float32x4_t scaled) noexcept {
    const uint32x4_t not_nan = vceqq_f32(scaled, scaled);
    scaled = vbslq_f32(not_nan, scaled, vdupq_n_f32(0.0F));
    if constexpr (Bits == 32U) {
        const uint32x4_t high = vcgeq_f32(scaled, vdupq_n_f32(2147483648.0F));
        const uint32x4_t low = vcleq_f32(scaled, vdupq_n_f32(-2147483648.0F));
        const uint32x4_t ordinary = vmvnq_u32(vorrq_u32(high, low));
        const float32x4_t safe = vbslq_f32(ordinary, scaled, vdupq_n_f32(0.0F));
        int32x4_t result = vcvtq_s32_f32(vrndiq_f32(safe));
        result = vbslq_s32(high, vdupq_n_s32(std::numeric_limits<i32>::max()), result);
        return vbslq_s32(low, vdupq_n_s32(std::numeric_limits<i32>::min()), result);
    } else if constexpr (std::numeric_limits<float>::digits < Bits) {
        const float64x2_t low_values = vcvt_f64_f32(vget_low_f32(scaled));
        const float64x2_t high_values = vcvt_f64_f32(vget_high_f32(scaled));
        const uint64x2_t high_low = vcgeq_f64(low_values, vdupq_n_f64(static_cast<double>(maximum<Bits>)));
        const uint64x2_t high_high = vcgeq_f64(high_values, vdupq_n_f64(static_cast<double>(maximum<Bits>)));
        const uint64x2_t low_low = vcleq_f64(low_values, vdupq_n_f64(static_cast<double>(minimum<Bits>)));
        const uint64x2_t low_high = vcleq_f64(high_values, vdupq_n_f64(static_cast<double>(minimum<Bits>)));
        const uint32x4_t high_mask = vcombine_u32(vmovn_u64(high_low), vmovn_u64(high_high));
        const uint32x4_t low_mask = vcombine_u32(vmovn_u64(low_low), vmovn_u64(low_high));
        const uint32x4_t ordinary = vmvnq_u32(vorrq_u32(high_mask, low_mask));
        const float32x4_t safe = vbslq_f32(ordinary, scaled, vdupq_n_f32(0.0F));
        int32x4_t result = vcvtq_s32_f32(vrndiq_f32(safe));
        result = vbslq_s32(high_mask, vdupq_n_s32(static_cast<i32>(maximum<Bits>)), result);
        result = vbslq_s32(low_mask, vdupq_n_s32(static_cast<i32>(minimum<Bits>)), result);
        result = vmaxq_s32(result, vdupq_n_s32(static_cast<i32>(minimum<Bits>)));
        return vminq_s32(result, vdupq_n_s32(static_cast<i32>(maximum<Bits>)));
    } else {
        scaled = vminq_f32(vmaxq_f32(scaled, vdupq_n_f32(static_cast<float>(minimum<Bits>))),
                           vdupq_n_f32(static_cast<float>(maximum<Bits>)));
        int32x4_t result = vcvtq_s32_f32(vrndiq_f32(scaled));
        if constexpr (std::numeric_limits<float>::digits < Bits) {
            result = vmaxq_s32(result, vdupq_n_s32(static_cast<i32>(minimum<Bits>)));
            result = vminq_s32(result, vdupq_n_s32(static_cast<i32>(maximum<Bits>)));
        }
        return result;
    }
}

template <unsigned Bits>
inline int64x2_t quantize_f64(float64x2_t scaled) noexcept {
    const uint64x2_t not_nan = vceqq_f64(scaled, scaled);
    scaled = vbslq_f64(not_nan, scaled, vdupq_n_f64(0.0));
    scaled = vminq_f64(vmaxq_f64(scaled, vdupq_n_f64(static_cast<double>(minimum<Bits>))),
                       vdupq_n_f64(static_cast<double>(maximum<Bits>)));
    return vcvtq_s64_f64(vrndiq_f64(scaled));
}

inline uint32x4_t load_codes(const detail::SignedQuantizedValue* input) noexcept {
    return vreinterpretq_u32_s32(vld1q_s32(input));
}
inline uint32x4_t load_codes(const detail::RawPackedValue* input) noexcept { return vld1q_u32(input); }

template <typename IntegerT>
inline float32x4_t to_f32(const uint32x4_t raw) noexcept {
    if constexpr (std::is_same_v<IntegerT, detail::SignedQuantizedValue>)
        return vcvtq_f32_s32(vreinterpretq_s32_u32(raw));
    else
        return vcvtq_f32_u32(raw);
}

template <typename IntegerT>
inline float64x2_t to_f64(const uint32x2_t raw) noexcept {
    if constexpr (std::is_same_v<IntegerT, detail::SignedQuantizedValue>)
        return vcvtq_f64_s64(vmovl_s32(vreinterpret_s32_u32(raw)));
    else
        return vcvtq_f64_u64(vmovl_u32(raw));
}

inline u32 load_little_endian_word(const u8* input, const std::size_t input_bytes,
                                   const std::size_t word_index) noexcept {
    const std::size_t byte = word_index * sizeof(u32);
    u32 result = 0;
    for (std::size_t lane = 0; lane < sizeof(u32) && byte + lane < input_bytes; ++lane)
        result |= static_cast<u32>(input[byte + lane]) << (lane * 8U);
    return result;
}

template <unsigned Bits>
inline uint32x4_t unpack_four(const u8* input, const std::size_t input_bytes,
                              const std::size_t first_value) noexcept {
    uint32_t low[4]{};
    uint32_t high[4]{};
    int32_t low_shifts[4]{};
    int32_t high_shifts[4]{};
    for (std::size_t lane = 0; lane < 4U; ++lane) {
        const std::size_t bit_start = (first_value + lane) * Bits;
        const std::size_t word_index = bit_start / 32U;
        const unsigned offset = static_cast<unsigned>(bit_start % 32U);
        low[lane] = load_little_endian_word(input, input_bytes, word_index);
        high[lane] = load_little_endian_word(input, input_bytes, word_index + 1U);
        low_shifts[lane] = -static_cast<int32_t>(offset);
        high_shifts[lane] = static_cast<int32_t>(32U - offset);
    }
    uint32x4_t value = vorrq_u32(vshlq_u32(vld1q_u32(low), vld1q_s32(low_shifts)),
                                 vshlq_u32(vld1q_u32(high), vld1q_s32(high_shifts)));
    if constexpr (Bits < 32U) value = vandq_u32(value, vdupq_n_u32(detail::bit_mask<Bits>()));
    return value;
}

template <unsigned Bits>
inline u32 unpack_one(const u8* input, const std::size_t input_bytes,
                      const std::size_t value_index) noexcept {
    const std::size_t bit_start = value_index * Bits;
    const std::size_t word_index = bit_start / 32U;
    const unsigned offset = static_cast<unsigned>(bit_start % 32U);
    const u32 low = load_little_endian_word(input, input_bytes, word_index);
    const u32 high = offset == 0U ? 0U : load_little_endian_word(input, input_bytes, word_index + 1U);
    const u32 combined = (low >> offset) | (offset == 0U ? 0U : high << (32U - offset));
    return combined & detail::bit_mask<Bits>();
}

}  // namespace pernix::internal::neon_register

#endif  // PERNIX_ARM64_NEON_REGISTER_PRIMITIVES_HPP
