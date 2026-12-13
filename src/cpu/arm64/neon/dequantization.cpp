#include <pernix/backend/neon.hpp>
#include <pernix/detail/integer_representation.hpp>

#include <arm_neon.h>

#include <span>
#include <type_traits>

namespace pernix::internal::neon_stage {
namespace {
template <typename IntegerT>
uint32x4_t load_codes(const IntegerT* input) noexcept {
    if constexpr (std::is_same_v<IntegerT, detail::SignedQuantizedValue>)
        return vreinterpretq_u32_s32(vld1q_s32(input));
    else
        return vld1q_u32(input);
}

template <typename IntegerT>
float32x4_t to_f32(const uint32x4_t raw) noexcept {
    if constexpr (std::is_same_v<IntegerT, detail::SignedQuantizedValue>)
        return vcvtq_f32_s32(vreinterpretq_s32_u32(raw));
    else
        return vcvtq_f32_u32(raw);
}

template <typename IntegerT>
float64x2_t to_f64(const uint32x2_t raw) noexcept {
    if constexpr (std::is_same_v<IntegerT, detail::SignedQuantizedValue>)
        return vcvtq_f64_s64(vmovl_s32(vreinterpret_s32_u32(raw)));
    else
        return vcvtq_f64_u64(vmovl_u32(raw));
}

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
