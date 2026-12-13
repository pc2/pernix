#include <pernix/backend/neon.hpp>
#include <pernix/detail/integer_representation.hpp>

#include <arm_neon.h>

#include <limits>
#include <span>
#include <type_traits>

namespace pernix::internal::neon_stage {
namespace {
template <unsigned Bits>
inline constexpr i64 kMinimum = Bits == 1U ? i64{0} : -(i64{1} << (Bits - 1U));

template <unsigned Bits>
inline constexpr i64 kMaximum = Bits == 1U ? i64{1} : (i64{1} << (Bits - 1U)) - 1;

template <unsigned Bits>
int32x4_t quantize_f32(float32x4_t scaled) noexcept {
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
    } else if constexpr (std::numeric_limits<float>::digits < Bits - 1U) {
        const float64x2_t low_values = vcvt_f64_f32(vget_low_f32(scaled));
        const float64x2_t high_values = vcvt_f64_f32(vget_high_f32(scaled));
        const uint64x2_t high_low = vcgeq_f64(low_values, vdupq_n_f64(static_cast<double>(kMaximum<Bits>)));
        const uint64x2_t high_high = vcgeq_f64(high_values, vdupq_n_f64(static_cast<double>(kMaximum<Bits>)));
        const uint64x2_t low_low = vcleq_f64(low_values, vdupq_n_f64(static_cast<double>(kMinimum<Bits>)));
        const uint64x2_t low_high = vcleq_f64(high_values, vdupq_n_f64(static_cast<double>(kMinimum<Bits>)));
        const uint32x4_t high = vcombine_u32(vmovn_u64(high_low), vmovn_u64(high_high));
        const uint32x4_t low = vcombine_u32(vmovn_u64(low_low), vmovn_u64(low_high));
        const uint32x4_t ordinary = vmvnq_u32(vorrq_u32(high, low));
        const float32x4_t safe = vbslq_f32(ordinary, scaled, vdupq_n_f32(0.0F));
        int32x4_t result = vcvtq_s32_f32(vrndiq_f32(safe));
        result = vbslq_s32(high, vdupq_n_s32(static_cast<i32>(kMaximum<Bits>)), result);
        result = vbslq_s32(low, vdupq_n_s32(static_cast<i32>(kMinimum<Bits>)), result);
        result = vmaxq_s32(result, vdupq_n_s32(static_cast<i32>(kMinimum<Bits>)));
        return vminq_s32(result, vdupq_n_s32(static_cast<i32>(kMaximum<Bits>)));
    } else {
        const float32x4_t lower = vdupq_n_f32(static_cast<float>(kMinimum<Bits>));
        const float32x4_t upper = vdupq_n_f32(static_cast<float>(kMaximum<Bits>));
        scaled = vminq_f32(vmaxq_f32(scaled, lower), upper);
        int32x4_t result = vcvtq_s32_f32(vrndiq_f32(scaled));
        if constexpr (std::numeric_limits<float>::digits < Bits - 1U) {
            result = vmaxq_s32(result, vdupq_n_s32(static_cast<i32>(kMinimum<Bits>)));
            result = vminq_s32(result, vdupq_n_s32(static_cast<i32>(kMaximum<Bits>)));
        }
        return result;
    }
}

template <unsigned Bits>
int64x2_t quantize_f64(float64x2_t scaled) noexcept {
    const uint64x2_t not_nan = vceqq_f64(scaled, scaled);
    scaled = vbslq_f64(not_nan, scaled, vdupq_n_f64(0.0));
    const float64x2_t lower = vdupq_n_f64(static_cast<double>(kMinimum<Bits>));
    const float64x2_t upper = vdupq_n_f64(static_cast<double>(kMaximum<Bits>));
    scaled = vminq_f64(vmaxq_f64(scaled, lower), upper);
    return vcvtq_s64_f64(vrndiq_f64(scaled));
}

template <unsigned Bits, typename FloatT>
void quantize_impl(const std::span<const FloatT> input, const FloatT inverse_scale,
                   const std::span<detail::SignedQuantizedValue> output) noexcept {
    std::size_t index = 0;
    if constexpr (std::is_same_v<FloatT, float>) {
        for (; index + 4U <= input.size(); index += 4U) {
            const float32x4_t values = vld1q_f32(input.data() + index);
            const int32x4_t result = quantize_f32<Bits>(vmulq_n_f32(values, inverse_scale));
            vst1q_s32(output.data() + index, result);
        }
    } else {
        for (; index + 2U <= input.size(); index += 2U) {
            const float64x2_t values = vld1q_f64(input.data() + index);
            const int64x2_t wide = quantize_f64<Bits>(vmulq_n_f64(values, inverse_scale));
            vst1_s32(output.data() + index, vmovn_s64(wide));
        }
    }
    for (; index < input.size(); ++index) {
        output[index] = detail::quantize_scalar<Bits>(input[index], inverse_scale);
    }
}
}  // namespace

template <unsigned Bits, typename FloatT>
void quantize_unchecked(const std::span<const FloatT> input, const FloatT inverse_scale,
                        const std::span<detail::SignedQuantizedValue> output) noexcept {
    quantize_impl<Bits>(input, inverse_scale, output);
}

#define PERNIX_NEON_INSTANTIATE_QUANTIZE(BITS) \
    template void quantize_unchecked<BITS, float>(std::span<const float>, float, std::span<detail::SignedQuantizedValue>) noexcept; \
    template void quantize_unchecked<BITS, double>(std::span<const double>, double, std::span<detail::SignedQuantizedValue>) noexcept

PERNIX_NEON_INSTANTIATE_QUANTIZE(1);
PERNIX_NEON_INSTANTIATE_QUANTIZE(2);
PERNIX_NEON_INSTANTIATE_QUANTIZE(3);
PERNIX_NEON_INSTANTIATE_QUANTIZE(4);
PERNIX_NEON_INSTANTIATE_QUANTIZE(5);
PERNIX_NEON_INSTANTIATE_QUANTIZE(6);
PERNIX_NEON_INSTANTIATE_QUANTIZE(7);
PERNIX_NEON_INSTANTIATE_QUANTIZE(8);
PERNIX_NEON_INSTANTIATE_QUANTIZE(9);
PERNIX_NEON_INSTANTIATE_QUANTIZE(10);
PERNIX_NEON_INSTANTIATE_QUANTIZE(11);
PERNIX_NEON_INSTANTIATE_QUANTIZE(12);
PERNIX_NEON_INSTANTIATE_QUANTIZE(13);
PERNIX_NEON_INSTANTIATE_QUANTIZE(14);
PERNIX_NEON_INSTANTIATE_QUANTIZE(15);
PERNIX_NEON_INSTANTIATE_QUANTIZE(16);
PERNIX_NEON_INSTANTIATE_QUANTIZE(17);
PERNIX_NEON_INSTANTIATE_QUANTIZE(18);
PERNIX_NEON_INSTANTIATE_QUANTIZE(19);
PERNIX_NEON_INSTANTIATE_QUANTIZE(20);
PERNIX_NEON_INSTANTIATE_QUANTIZE(21);
PERNIX_NEON_INSTANTIATE_QUANTIZE(22);
PERNIX_NEON_INSTANTIATE_QUANTIZE(23);
PERNIX_NEON_INSTANTIATE_QUANTIZE(24);
PERNIX_NEON_INSTANTIATE_QUANTIZE(25);
PERNIX_NEON_INSTANTIATE_QUANTIZE(26);
PERNIX_NEON_INSTANTIATE_QUANTIZE(27);
PERNIX_NEON_INSTANTIATE_QUANTIZE(28);
PERNIX_NEON_INSTANTIATE_QUANTIZE(29);
PERNIX_NEON_INSTANTIATE_QUANTIZE(30);
PERNIX_NEON_INSTANTIATE_QUANTIZE(31);
PERNIX_NEON_INSTANTIATE_QUANTIZE(32);
#undef PERNIX_NEON_INSTANTIATE_QUANTIZE
}  // namespace pernix::internal::neon_stage
