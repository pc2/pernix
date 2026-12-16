#include <pernix/backend/neon.hpp>
#include "register_primitives.hpp"

#include <arm_neon.h>

#include <span>
#include <type_traits>

namespace pernix::internal::neon_stage {
using namespace neon_register;
namespace {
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
