#include <pernix/backend/avx2.hpp>
#include <pernix/detail/integer_representation.hpp>
#include "register_primitives.hpp"

#include <immintrin.h>

#include <cmath>
#include <limits>
#include <span>
#include <type_traits>

namespace pernix::internal::avx2_stage {
namespace {
template <unsigned Bits, typename FloatT>
void quantize_unchecked_impl(const std::span<const FloatT> input, const FloatT inverse_scale,
                             const std::span<detail::SignedQuantizedValue> output) noexcept {
    std::size_t index = 0;
    if constexpr (std::is_same_v<FloatT, float>) {
        for (; index + 16U <= input.size(); index += 16U) {
            const __m256i first = quantize_ps_register<Bits>(input.data() + index, inverse_scale);
            const __m256i second = quantize_ps_register<Bits>(input.data() + index + 8U, inverse_scale);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(output.data() + index), first);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(output.data() + index + 8U), second);
        }
        if (index + 8U <= input.size()) {
            const __m256i values = quantize_ps_register<Bits>(input.data() + index, inverse_scale);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(output.data() + index), values);
            index += 8U;
        }
    } else {
        for (; index + 8U <= input.size(); index += 8U) {
            const __m128i first = quantize_pd_register<Bits>(input.data() + index, inverse_scale);
            const __m128i second = quantize_pd_register<Bits>(input.data() + index + 4U, inverse_scale);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(output.data() + index), first);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(output.data() + index + 4U), second);
        }
        if (index + 4U <= input.size()) {
            const __m128i values = quantize_pd_register<Bits>(input.data() + index, inverse_scale);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(output.data() + index), values);
            index += 4U;
        }
    }
    for (; index < input.size(); ++index) {
        output[index] = detail::quantize_scalar<Bits>(input[index], inverse_scale);
    }
}

template <typename IntegerT>
__m256 dequantize_ps(const IntegerT* input, const float scale) noexcept {
    const __m256i values = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input));
    return dequantize_ps_register<IntegerT>(values, scale);
}

template <typename IntegerT>
__m256d dequantize_pd(const IntegerT* input, const double scale) noexcept {
    const __m128i values = _mm_loadu_si128(reinterpret_cast<const __m128i*>(input));
    return dequantize_pd_register<IntegerT>(values, scale);
}

template <typename IntegerT, typename FloatT>
void dequantize_unchecked_impl(const std::span<const IntegerT> input, const FloatT scale,
                              const std::span<FloatT> output) noexcept {
    std::size_t index = 0;
    if constexpr (std::is_same_v<FloatT, float>) {
        for (; index + 16U <= input.size(); index += 16U) {
            const __m256 first = dequantize_ps(input.data() + index, scale);
            const __m256 second = dequantize_ps(input.data() + index + 8U, scale);
            _mm256_storeu_ps(output.data() + index, first);
            _mm256_storeu_ps(output.data() + index + 8U, second);
        }
        if (index + 8U <= input.size()) {
            const __m256 values = dequantize_ps(input.data() + index, scale);
            _mm256_storeu_ps(output.data() + index, values);
            index += 8U;
        }
    } else {
        for (; index + 8U <= input.size(); index += 8U) {
            const __m256d first = dequantize_pd(input.data() + index, scale);
            const __m256d second = dequantize_pd(input.data() + index + 4U, scale);
            _mm256_storeu_pd(output.data() + index, first);
            _mm256_storeu_pd(output.data() + index + 4U, second);
        }
        if (index + 4U <= input.size()) {
            const __m256d values = dequantize_pd(input.data() + index, scale);
            _mm256_storeu_pd(output.data() + index, values);
            index += 4U;
        }
    }
    for (; index < input.size(); ++index) {
        output[index] = detail::dequantize_scalar(input[index], scale);
    }
}
}  // namespace

template <unsigned Bits>
__m256i quantize_ps_register(const float* input, const float inverse_scale) noexcept {
    return composition::quantize_avx2_ps_register<Bits>(input, inverse_scale);
}

template <unsigned Bits>
__m128i quantize_pd_register(const double* input, const double inverse_scale) noexcept {
    return composition::quantize_avx2_pd_register<Bits>(input, inverse_scale);
}

template <typename IntegerT>
__m256 dequantize_ps_register(const __m256i values, const float scale) noexcept {
    return composition::dequantize_avx2_ps_register<IntegerT>(values, scale);
}

template <typename IntegerT>
__m256d dequantize_pd_register(const __m128i values, const double scale) noexcept {
    return composition::dequantize_avx2_pd_register<IntegerT>(values, scale);
}

#define PERNIX_AVX2_INSTANTIATE_REGISTER_QUANTIZE(BITS) \
    template __m256i quantize_ps_register<BITS>(const float*, float) noexcept; \
    template __m128i quantize_pd_register<BITS>(const double*, double) noexcept
PERNIX_AVX2_INSTANTIATE_REGISTER_QUANTIZE(1);
PERNIX_AVX2_INSTANTIATE_REGISTER_QUANTIZE(2);
PERNIX_AVX2_INSTANTIATE_REGISTER_QUANTIZE(3);
PERNIX_AVX2_INSTANTIATE_REGISTER_QUANTIZE(4);
PERNIX_AVX2_INSTANTIATE_REGISTER_QUANTIZE(5);
PERNIX_AVX2_INSTANTIATE_REGISTER_QUANTIZE(6);
PERNIX_AVX2_INSTANTIATE_REGISTER_QUANTIZE(7);
PERNIX_AVX2_INSTANTIATE_REGISTER_QUANTIZE(8);
PERNIX_AVX2_INSTANTIATE_REGISTER_QUANTIZE(9);
PERNIX_AVX2_INSTANTIATE_REGISTER_QUANTIZE(10);
PERNIX_AVX2_INSTANTIATE_REGISTER_QUANTIZE(11);
PERNIX_AVX2_INSTANTIATE_REGISTER_QUANTIZE(12);
PERNIX_AVX2_INSTANTIATE_REGISTER_QUANTIZE(13);
PERNIX_AVX2_INSTANTIATE_REGISTER_QUANTIZE(14);
PERNIX_AVX2_INSTANTIATE_REGISTER_QUANTIZE(15);
PERNIX_AVX2_INSTANTIATE_REGISTER_QUANTIZE(16);
PERNIX_AVX2_INSTANTIATE_REGISTER_QUANTIZE(17);
PERNIX_AVX2_INSTANTIATE_REGISTER_QUANTIZE(18);
PERNIX_AVX2_INSTANTIATE_REGISTER_QUANTIZE(19);
PERNIX_AVX2_INSTANTIATE_REGISTER_QUANTIZE(20);
PERNIX_AVX2_INSTANTIATE_REGISTER_QUANTIZE(21);
PERNIX_AVX2_INSTANTIATE_REGISTER_QUANTIZE(22);
PERNIX_AVX2_INSTANTIATE_REGISTER_QUANTIZE(23);
PERNIX_AVX2_INSTANTIATE_REGISTER_QUANTIZE(24);
PERNIX_AVX2_INSTANTIATE_REGISTER_QUANTIZE(25);
PERNIX_AVX2_INSTANTIATE_REGISTER_QUANTIZE(26);
PERNIX_AVX2_INSTANTIATE_REGISTER_QUANTIZE(27);
PERNIX_AVX2_INSTANTIATE_REGISTER_QUANTIZE(28);
PERNIX_AVX2_INSTANTIATE_REGISTER_QUANTIZE(29);
PERNIX_AVX2_INSTANTIATE_REGISTER_QUANTIZE(30);
PERNIX_AVX2_INSTANTIATE_REGISTER_QUANTIZE(31);
PERNIX_AVX2_INSTANTIATE_REGISTER_QUANTIZE(32);
#undef PERNIX_AVX2_INSTANTIATE_REGISTER_QUANTIZE

template __m256 dequantize_ps_register<detail::SignedQuantizedValue>(__m256i, float) noexcept;
template __m256 dequantize_ps_register<detail::RawPackedValue>(__m256i, float) noexcept;
template __m256d dequantize_pd_register<detail::SignedQuantizedValue>(__m128i, double) noexcept;
template __m256d dequantize_pd_register<detail::RawPackedValue>(__m128i, double) noexcept;

template <unsigned Bits, typename FloatT>
void quantize_unchecked(const std::span<const FloatT> input, const FloatT inverse_scale,
                        const std::span<detail::SignedQuantizedValue> output) noexcept {
    quantize_unchecked_impl<Bits>(input, inverse_scale, output);
}

template <typename IntegerT, typename FloatT>
void dequantize_unchecked(const std::span<const IntegerT> input, const FloatT scale,
                          const std::span<FloatT> output) noexcept {
    dequantize_unchecked_impl(input, scale, output);
}

#define PERNIX_AVX2_INSTANTIATE_QUANTIZE(BITS)                                                              \
    template void quantize_unchecked<BITS, float>(std::span<const float>, float, std::span<detail::SignedQuantizedValue>) noexcept; \
    template void quantize_unchecked<BITS, double>(std::span<const double>, double, std::span<detail::SignedQuantizedValue>) noexcept

PERNIX_AVX2_INSTANTIATE_QUANTIZE(1);
PERNIX_AVX2_INSTANTIATE_QUANTIZE(2);
PERNIX_AVX2_INSTANTIATE_QUANTIZE(3);
PERNIX_AVX2_INSTANTIATE_QUANTIZE(4);
PERNIX_AVX2_INSTANTIATE_QUANTIZE(5);
PERNIX_AVX2_INSTANTIATE_QUANTIZE(6);
PERNIX_AVX2_INSTANTIATE_QUANTIZE(7);
PERNIX_AVX2_INSTANTIATE_QUANTIZE(8);
PERNIX_AVX2_INSTANTIATE_QUANTIZE(9);
PERNIX_AVX2_INSTANTIATE_QUANTIZE(10);
PERNIX_AVX2_INSTANTIATE_QUANTIZE(11);
PERNIX_AVX2_INSTANTIATE_QUANTIZE(12);
PERNIX_AVX2_INSTANTIATE_QUANTIZE(13);
PERNIX_AVX2_INSTANTIATE_QUANTIZE(14);
PERNIX_AVX2_INSTANTIATE_QUANTIZE(15);
PERNIX_AVX2_INSTANTIATE_QUANTIZE(16);
PERNIX_AVX2_INSTANTIATE_QUANTIZE(17);
PERNIX_AVX2_INSTANTIATE_QUANTIZE(18);
PERNIX_AVX2_INSTANTIATE_QUANTIZE(19);
PERNIX_AVX2_INSTANTIATE_QUANTIZE(20);
PERNIX_AVX2_INSTANTIATE_QUANTIZE(21);
PERNIX_AVX2_INSTANTIATE_QUANTIZE(22);
PERNIX_AVX2_INSTANTIATE_QUANTIZE(23);
PERNIX_AVX2_INSTANTIATE_QUANTIZE(24);
PERNIX_AVX2_INSTANTIATE_QUANTIZE(25);
PERNIX_AVX2_INSTANTIATE_QUANTIZE(26);
PERNIX_AVX2_INSTANTIATE_QUANTIZE(27);
PERNIX_AVX2_INSTANTIATE_QUANTIZE(28);
PERNIX_AVX2_INSTANTIATE_QUANTIZE(29);
PERNIX_AVX2_INSTANTIATE_QUANTIZE(30);
PERNIX_AVX2_INSTANTIATE_QUANTIZE(31);
PERNIX_AVX2_INSTANTIATE_QUANTIZE(32);
#undef PERNIX_AVX2_INSTANTIATE_QUANTIZE

template void dequantize_unchecked<detail::SignedQuantizedValue, float>(
    std::span<const detail::SignedQuantizedValue>, float, std::span<float>) noexcept;
template void dequantize_unchecked<detail::SignedQuantizedValue, double>(
    std::span<const detail::SignedQuantizedValue>, double, std::span<double>) noexcept;
template void dequantize_unchecked<detail::RawPackedValue, float>(
    std::span<const detail::RawPackedValue>, float, std::span<float>) noexcept;
template void dequantize_unchecked<detail::RawPackedValue, double>(
    std::span<const detail::RawPackedValue>, double, std::span<double>) noexcept;
}  // namespace pernix::internal::avx2_stage
