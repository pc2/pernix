#include <pernix/backend/neon.hpp>
#include "register_primitives.hpp"

#include <arm_neon.h>

#include <span>
#include <type_traits>

namespace pernix::internal::neon_stage {
using namespace neon_register;
namespace {
template <typename IntegerT, typename FloatT>
void dequantize_impl(const std::span<const IntegerT> input, const FloatT scale, const std::span<FloatT> output) noexcept {
    std::size_t index = 0;
    if constexpr (std::is_same_v<FloatT, float>) {
        const float32x4_t scale_vector = vdupq_n_f32(scale);
        for (; index + 4U <= input.size(); index += 4U) {
            const uint32x4_t codes = load_codes(input.data() + index);
            vst1q_f32(output.data() + index, vmulq_f32(to_f32<IntegerT>(codes), scale_vector));
        }
    } else {
        const float64x2_t scale_vector = vdupq_n_f64(scale);
        for (; index + 4U <= input.size(); index += 4U) {
            const uint32x4_t codes = load_codes(input.data() + index);
            vst1q_f64(output.data() + index, vmulq_f64(to_f64<IntegerT>(vget_low_u32(codes)), scale_vector));
            vst1q_f64(output.data() + index + 2U, vmulq_f64(to_f64<IntegerT>(vget_high_u32(codes)), scale_vector));
        }
    }
    for (; index < input.size(); ++index)
        output[index] = detail::dequantize_scalar(input[index], scale);
}
}  // namespace

template <typename IntegerT, typename FloatT>
void dequantize_unchecked(const std::span<const IntegerT> input, const FloatT scale, std::span<FloatT> output) noexcept {
    dequantize_impl(input, scale, output);
}

template void dequantize_unchecked<detail::SignedQuantizedValue, float>(
    std::span<const detail::SignedQuantizedValue>, float, std::span<float>) noexcept;
template void dequantize_unchecked<detail::SignedQuantizedValue, double>(
    std::span<const detail::SignedQuantizedValue>, double, std::span<double>) noexcept;
template void dequantize_unchecked<detail::RawPackedValue, float>(
    std::span<const detail::RawPackedValue>, float, std::span<float>) noexcept;
template void dequantize_unchecked<detail::RawPackedValue, double>(
    std::span<const detail::RawPackedValue>, double, std::span<double>) noexcept;
}  // namespace pernix::internal::neon_stage
