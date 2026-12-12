#include <pernix/backend/avx2.hpp>
#include <pernix/detail/integer_representation.hpp>

#include <immintrin.h>

#include <cmath>
#include <limits>
#include <span>
#include <type_traits>

namespace pernix::internal::avx2_stage {
namespace {
template <unsigned Bits>
inline constexpr i64 kMinimum = Bits == 1 ? i64{0} : -(i64{1} << (Bits - 1U));

template <unsigned Bits>
inline constexpr i64 kMaximum = Bits == 1 ? i64{1} : (i64{1} << (Bits - 1U)) - 1;

template <unsigned Bits>
__m256i quantize_ps(const float* input, const float inverse_scale) noexcept {
    const __m256 scaled = _mm256_mul_ps(_mm256_loadu_ps(input), _mm256_set1_ps(inverse_scale));
    const __m256 nan = _mm256_cmp_ps(scaled, scaled, _CMP_UNORD_Q);
    const __m256 clean = _mm256_blendv_ps(scaled, _mm256_setzero_ps(), nan);
    if constexpr (Bits == 32U) {
        const __m256 upper = _mm256_set1_ps(2147483648.0F);
        const __m256 lower = _mm256_set1_ps(-2147483648.0F);
        const __m256 high = _mm256_cmp_ps(clean, upper, _CMP_GE_OQ);
        const __m256 low = _mm256_cmp_ps(clean, lower, _CMP_LE_OQ);
        const __m256 exceptional = _mm256_or_ps(high, low);
        const __m256 safe = _mm256_blendv_ps(clean, _mm256_setzero_ps(), exceptional);
        __m256i rounded = _mm256_cvtps_epi32(safe);
        rounded = _mm256_blendv_epi8(rounded, _mm256_set1_epi32(std::numeric_limits<i32>::max()),
                                     _mm256_castps_si256(high));
        rounded = _mm256_blendv_epi8(rounded, _mm256_set1_epi32(std::numeric_limits<i32>::min()),
                                     _mm256_castps_si256(low));
        return rounded;
    } else {
        const __m256 lower = _mm256_set1_ps(static_cast<float>(kMinimum<Bits>));
        const __m256 upper = _mm256_set1_ps(static_cast<float>(kMaximum<Bits>));
        const __m256 clamped = _mm256_min_ps(_mm256_max_ps(clean, lower), upper);
        __m256i rounded = _mm256_cvtps_epi32(clamped);
        if constexpr (std::numeric_limits<float>::digits < Bits - 1U) {
            const __m256i minimum = _mm256_set1_epi32(static_cast<i32>(kMinimum<Bits>));
            const __m256i maximum = _mm256_set1_epi32(static_cast<i32>(kMaximum<Bits>));
            rounded = _mm256_max_epi32(rounded, minimum);
            rounded = _mm256_min_epi32(rounded, maximum);
        }
        return rounded;
    }
}

template <unsigned Bits>
__m128i quantize_pd(const double* input, const double inverse_scale) noexcept {
    const __m256d scaled = _mm256_mul_pd(_mm256_loadu_pd(input), _mm256_set1_pd(inverse_scale));
    const __m256d nan = _mm256_cmp_pd(scaled, scaled, _CMP_UNORD_Q);
    const __m256d clean = _mm256_blendv_pd(scaled, _mm256_setzero_pd(), nan);
    const __m256d lower = _mm256_set1_pd(static_cast<double>(kMinimum<Bits>));
    const __m256d upper = _mm256_set1_pd(static_cast<double>(kMaximum<Bits>));
    const __m256d clamped = _mm256_min_pd(_mm256_max_pd(clean, lower), upper);
    return _mm256_cvtpd_epi32(clamped);
}

template <unsigned Bits, typename FloatT>
void quantize_unchecked_impl(const std::span<const FloatT> input, const FloatT inverse_scale,
                             const std::span<detail::SignedQuantizedValue> output) noexcept {
    std::size_t index = 0;
    if constexpr (std::is_same_v<FloatT, float>) {
        for (; index + 16U <= input.size(); index += 16U) {
            const __m256i first = quantize_ps<Bits>(input.data() + index, inverse_scale);
            const __m256i second = quantize_ps<Bits>(input.data() + index + 8U, inverse_scale);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(output.data() + index), first);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(output.data() + index + 8U), second);
        }
        if (index + 8U <= input.size()) {
            const __m256i values = quantize_ps<Bits>(input.data() + index, inverse_scale);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(output.data() + index), values);
            index += 8U;
        }
    } else {
        for (; index + 8U <= input.size(); index += 8U) {
            const __m128i first = quantize_pd<Bits>(input.data() + index, inverse_scale);
            const __m128i second = quantize_pd<Bits>(input.data() + index + 4U, inverse_scale);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(output.data() + index), first);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(output.data() + index + 4U), second);
        }
        if (index + 4U <= input.size()) {
            const __m128i values = quantize_pd<Bits>(input.data() + index, inverse_scale);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(output.data() + index), values);
            index += 4U;
        }
    }
    for (; index < input.size(); ++index) {
        output[index] = detail::quantize_scalar<Bits>(input[index], inverse_scale);
    }
}

template <typename IntegerT>
__m256 unsigned_to_ps(const __m256i values) noexcept {
    if constexpr (std::is_same_v<IntegerT, detail::SignedQuantizedValue>) {
        return _mm256_cvtepi32_ps(values);
    } else {
        const __m256i high = _mm256_srli_epi32(values, 16);
        const __m256i low = _mm256_and_si256(values, _mm256_set1_epi32(0xffff));
        const __m256 high_float = _mm256_cvtepi32_ps(high);
        const __m256 low_float = _mm256_cvtepi32_ps(low);
        return _mm256_add_ps(_mm256_mul_ps(high_float, _mm256_set1_ps(65536.0F)), low_float);
    }
}

template <typename IntegerT>
__m256d four_to_pd(const __m128i values) noexcept {
    if constexpr (std::is_same_v<IntegerT, detail::SignedQuantizedValue>) {
        return _mm256_cvtepi32_pd(values);
    } else {
        const __m128i high = _mm_srli_epi32(values, 16);
        const __m128i low = _mm_and_si128(values, _mm_set1_epi32(0xffff));
        const __m256d high_double = _mm256_cvtepi32_pd(high);
        const __m256d low_double = _mm256_cvtepi32_pd(low);
        return _mm256_add_pd(_mm256_mul_pd(high_double, _mm256_set1_pd(65536.0)), low_double);
    }
}

template <typename IntegerT>
__m256 dequantize_ps(const IntegerT* input, const float scale) noexcept {
    const __m256i values = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input));
    return _mm256_mul_ps(unsigned_to_ps<IntegerT>(values), _mm256_set1_ps(scale));
}

template <typename IntegerT>
__m256d dequantize_pd(const IntegerT* input, const double scale) noexcept {
    const __m128i values = _mm_loadu_si128(reinterpret_cast<const __m128i*>(input));
    return _mm256_mul_pd(four_to_pd<IntegerT>(values), _mm256_set1_pd(scale));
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
