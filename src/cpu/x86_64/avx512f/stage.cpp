#include <pernix/backend/avx512f.hpp>
#include "register_primitives.hpp"
#include "register_compose.hpp"

#include <immintrin.h>

#include <limits>
#include <span>
#include <type_traits>

namespace pernix::internal::avx512f_stage {
namespace {
template <unsigned Bits>
inline constexpr i64 kMinimum = Bits == 1 ? i64{0} : -(i64{1} << (Bits - 1U));

template <unsigned Bits>
inline constexpr i64 kMaximum = Bits == 1 ? i64{1} : (i64{1} << (Bits - 1U)) - 1;

template <unsigned Bits>
__m512i quantize_ps(const __m512 scaled) noexcept {
    const __mmask16 nan = _mm512_cmp_ps_mask(scaled, scaled, _CMP_UNORD_Q);
    const __m512 clean = _mm512_mask_mov_ps(scaled, nan, _mm512_setzero_ps());
    if constexpr (Bits == 32U) {
        const __m512 upper = _mm512_set1_ps(2147483648.0F);
        const __m512 lower = _mm512_set1_ps(-2147483648.0F);
        const __mmask16 high = _mm512_cmp_ps_mask(clean, upper, _CMP_GE_OQ);
        const __mmask16 low = _mm512_cmp_ps_mask(clean, lower, _CMP_LE_OQ);
        const __mmask16 exceptional = static_cast<__mmask16>(high | low);
        const __m512 safe = _mm512_mask_mov_ps(clean, exceptional, _mm512_setzero_ps());
        __m512i rounded = _mm512_cvtps_epi32(safe);
        rounded = _mm512_mask_mov_epi32(rounded, high, _mm512_set1_epi32(std::numeric_limits<i32>::max()));
        rounded = _mm512_mask_mov_epi32(rounded, low, _mm512_set1_epi32(std::numeric_limits<i32>::min()));
        return rounded;
    } else {
        const __m512 lower = _mm512_set1_ps(static_cast<float>(kMinimum<Bits>));
        const __m512 upper = _mm512_set1_ps(static_cast<float>(kMaximum<Bits>));
        const __m512 clamped = _mm512_min_ps(_mm512_max_ps(clean, lower), upper);
        __m512i rounded = _mm512_cvtps_epi32(clamped);
        if constexpr (std::numeric_limits<float>::digits < Bits - 1U) {
            rounded = _mm512_max_epi32(rounded, _mm512_set1_epi32(static_cast<i32>(kMinimum<Bits>)));
            rounded = _mm512_min_epi32(rounded, _mm512_set1_epi32(static_cast<i32>(kMaximum<Bits>)));
        }
        return rounded;
    }
}

template <unsigned Bits>
__m256i quantize_pd(const __m512d scaled) noexcept {
    const __mmask8 nan = _mm512_cmp_pd_mask(scaled, scaled, _CMP_UNORD_Q);
    const __m512d clean = _mm512_mask_mov_pd(scaled, nan, _mm512_setzero_pd());
    const __m512d lower = _mm512_set1_pd(static_cast<double>(kMinimum<Bits>));
    const __m512d upper = _mm512_set1_pd(static_cast<double>(kMaximum<Bits>));
    const __m512d clamped = _mm512_min_pd(_mm512_max_pd(clean, lower), upper);
    return _mm512_cvtpd_epi32(clamped);
}

template <unsigned Bits, typename FloatT>
void quantize_unchecked_impl(const std::span<const FloatT> input, const FloatT inverse_scale,
                             const std::span<detail::SignedQuantizedValue> output) noexcept {
    std::size_t index = 0;
    if constexpr (std::is_same_v<FloatT, float>) {
        const __m512 scale = _mm512_set1_ps(inverse_scale);
        for (; index + 16U <= input.size(); index += 16U) {
            const __m512 scaled = _mm512_mul_ps(_mm512_loadu_ps(input.data() + index), scale);
            _mm512_storeu_si512(reinterpret_cast<void*>(output.data() + index), quantize_scaled_ps_register<Bits>(scaled));
        }
        if (index < input.size()) {
            const unsigned count = static_cast<unsigned>(input.size() - index);
            const __mmask16 mask = static_cast<__mmask16>((1U << count) - 1U);
            const __m512 values = _mm512_maskz_loadu_ps(mask, input.data() + index);
            const __m512 scaled = _mm512_mul_ps(values, scale);
            _mm512_mask_storeu_epi32(output.data() + index, mask, quantize_scaled_ps_register<Bits>(scaled));
        }
    } else {
        const __m512d scale = _mm512_set1_pd(inverse_scale);
        for (; index + 8U <= input.size(); index += 8U) {
            const __m512d scaled = _mm512_mul_pd(_mm512_loadu_pd(input.data() + index), scale);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(output.data() + index), quantize_scaled_pd_register<Bits>(scaled));
        }
        if (index < input.size()) {
            const unsigned count = static_cast<unsigned>(input.size() - index);
            const __mmask8 mask = static_cast<__mmask8>((1U << count) - 1U);
            const __m512d values = _mm512_maskz_loadu_pd(mask, input.data() + index);
            const __m512d scaled = _mm512_mul_pd(values, scale);
            const __m256i quantized = quantize_scaled_pd_register<Bits>(scaled);
            _mm512_mask_storeu_epi32(output.data() + index, static_cast<__mmask16>(mask), _mm512_castsi256_si512(quantized));
        }
    }
}

template <typename IntegerT>
__m512i load_i32x16(const IntegerT* input) noexcept {
    return _mm512_loadu_si512(reinterpret_cast<const void*>(input));
}

template <typename IntegerT>
__m512 unsigned_to_ps(const __m512i values) noexcept {
    if constexpr (std::is_same_v<IntegerT, detail::SignedQuantizedValue>)
        return _mm512_cvtepi32_ps(values);
    else
        return _mm512_cvtepu32_ps(values);
}

template <typename IntegerT>
__m512d eight_i32_to_pd(const __m256i values) noexcept {
    if constexpr (std::is_same_v<IntegerT, detail::SignedQuantizedValue>)
        return _mm512_cvtepi32_pd(values);
    else
        return _mm512_cvtepu32_pd(values);
}

template <typename IntegerT, typename FloatT>
void dequantize_unchecked_impl(const std::span<const IntegerT> input, const FloatT scale,
                               const std::span<FloatT> output) noexcept {
    std::size_t index = 0;
    if constexpr (std::is_same_v<FloatT, float>) {
        for (; index + 16U <= input.size(); index += 16U) {
            _mm512_storeu_ps(output.data() + index, dequantize_ps_register<IntegerT>(load_i32x16(input.data() + index), scale));
        }
        if (index < input.size()) {
            const unsigned count = static_cast<unsigned>(input.size() - index);
            const __mmask16 mask = static_cast<__mmask16>((1U << count) - 1U);
            const __m512i codes = _mm512_maskz_loadu_epi32(mask, input.data() + index);
            _mm512_mask_storeu_ps(output.data() + index, mask, dequantize_ps_register<IntegerT>(codes, scale));
        }
    } else {
        for (; index + 8U <= input.size(); index += 8U) {
            const __m256i codes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input.data() + index));
            _mm512_storeu_pd(output.data() + index, dequantize_pd_register<IntegerT>(codes, scale));
        }
        if (index < input.size()) {
            const unsigned count = static_cast<unsigned>(input.size() - index);
            const __mmask8 mask = static_cast<__mmask8>((1U << count) - 1U);
            const __mmask16 load_mask = static_cast<__mmask16>(mask);
            const __m512i loaded = _mm512_maskz_loadu_epi32(load_mask, input.data() + index);
            const __m256i codes = _mm512_castsi512_si256(loaded);
            _mm512_mask_storeu_pd(output.data() + index, mask, dequantize_pd_register<IntegerT>(codes, scale));
        }
    }
}
}  // namespace

template <unsigned Bits>
__m512i quantize_scaled_ps_register(const __m512 scaled) noexcept {
    return composition::quantize_scaled_ps_register<Bits>(scaled);
}

template <unsigned Bits>
__m256i quantize_scaled_pd_register(const __m512d scaled) noexcept {
    return composition::quantize_scaled_pd_register<Bits>(scaled);
}

template <unsigned Bits>
__m512i quantize_ps_register(const float* input, const float inverse_scale) noexcept {
    return composition::quantize_ps_register<Bits>(input, inverse_scale);
}

template <unsigned Bits>
__m256i quantize_pd_register(const double* input, const double inverse_scale) noexcept {
    return composition::quantize_pd_register<Bits>(input, inverse_scale);
}

template <typename IntegerT>
__m512 dequantize_ps_register(const __m512i values, const float scale) noexcept {
    return composition::dequantize_ps_register<IntegerT>(values, scale);
}

template <typename IntegerT>
__m512d dequantize_pd_register(const __m256i values, const double scale) noexcept {
    return composition::dequantize_pd_register<IntegerT>(values, scale);
}

#define PERNIX_AVX512F_INSTANTIATE_REGISTER_QUANTIZE(BITS) \
    template __m512i quantize_scaled_ps_register<BITS>(__m512) noexcept; \
    template __m256i quantize_scaled_pd_register<BITS>(__m512d) noexcept; \
    template __m512i quantize_ps_register<BITS>(const float*, float) noexcept; \
    template __m256i quantize_pd_register<BITS>(const double*, double) noexcept
PERNIX_AVX512F_INSTANTIATE_REGISTER_QUANTIZE(1);
PERNIX_AVX512F_INSTANTIATE_REGISTER_QUANTIZE(2);
PERNIX_AVX512F_INSTANTIATE_REGISTER_QUANTIZE(3);
PERNIX_AVX512F_INSTANTIATE_REGISTER_QUANTIZE(4);
PERNIX_AVX512F_INSTANTIATE_REGISTER_QUANTIZE(5);
PERNIX_AVX512F_INSTANTIATE_REGISTER_QUANTIZE(6);
PERNIX_AVX512F_INSTANTIATE_REGISTER_QUANTIZE(7);
PERNIX_AVX512F_INSTANTIATE_REGISTER_QUANTIZE(8);
PERNIX_AVX512F_INSTANTIATE_REGISTER_QUANTIZE(9);
PERNIX_AVX512F_INSTANTIATE_REGISTER_QUANTIZE(10);
PERNIX_AVX512F_INSTANTIATE_REGISTER_QUANTIZE(11);
PERNIX_AVX512F_INSTANTIATE_REGISTER_QUANTIZE(12);
PERNIX_AVX512F_INSTANTIATE_REGISTER_QUANTIZE(13);
PERNIX_AVX512F_INSTANTIATE_REGISTER_QUANTIZE(14);
PERNIX_AVX512F_INSTANTIATE_REGISTER_QUANTIZE(15);
PERNIX_AVX512F_INSTANTIATE_REGISTER_QUANTIZE(16);
PERNIX_AVX512F_INSTANTIATE_REGISTER_QUANTIZE(17);
PERNIX_AVX512F_INSTANTIATE_REGISTER_QUANTIZE(18);
PERNIX_AVX512F_INSTANTIATE_REGISTER_QUANTIZE(19);
PERNIX_AVX512F_INSTANTIATE_REGISTER_QUANTIZE(20);
PERNIX_AVX512F_INSTANTIATE_REGISTER_QUANTIZE(21);
PERNIX_AVX512F_INSTANTIATE_REGISTER_QUANTIZE(22);
PERNIX_AVX512F_INSTANTIATE_REGISTER_QUANTIZE(23);
PERNIX_AVX512F_INSTANTIATE_REGISTER_QUANTIZE(24);
PERNIX_AVX512F_INSTANTIATE_REGISTER_QUANTIZE(25);
PERNIX_AVX512F_INSTANTIATE_REGISTER_QUANTIZE(26);
PERNIX_AVX512F_INSTANTIATE_REGISTER_QUANTIZE(27);
PERNIX_AVX512F_INSTANTIATE_REGISTER_QUANTIZE(28);
PERNIX_AVX512F_INSTANTIATE_REGISTER_QUANTIZE(29);
PERNIX_AVX512F_INSTANTIATE_REGISTER_QUANTIZE(30);
PERNIX_AVX512F_INSTANTIATE_REGISTER_QUANTIZE(31);
PERNIX_AVX512F_INSTANTIATE_REGISTER_QUANTIZE(32);
#undef PERNIX_AVX512F_INSTANTIATE_REGISTER_QUANTIZE

template __m512 dequantize_ps_register<detail::SignedQuantizedValue>(__m512i, float) noexcept;
template __m512 dequantize_ps_register<detail::RawPackedValue>(__m512i, float) noexcept;
template __m512d dequantize_pd_register<detail::SignedQuantizedValue>(__m256i, double) noexcept;
template __m512d dequantize_pd_register<detail::RawPackedValue>(__m256i, double) noexcept;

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

#define PERNIX_AVX512F_INSTANTIATE_QUANTIZE(BITS) \
    template void quantize_unchecked<BITS, float>(std::span<const float>, float, std::span<detail::SignedQuantizedValue>) noexcept; \
    template void quantize_unchecked<BITS, double>(std::span<const double>, double, std::span<detail::SignedQuantizedValue>) noexcept

PERNIX_AVX512F_INSTANTIATE_QUANTIZE(1);
PERNIX_AVX512F_INSTANTIATE_QUANTIZE(2);
PERNIX_AVX512F_INSTANTIATE_QUANTIZE(3);
PERNIX_AVX512F_INSTANTIATE_QUANTIZE(4);
PERNIX_AVX512F_INSTANTIATE_QUANTIZE(5);
PERNIX_AVX512F_INSTANTIATE_QUANTIZE(6);
PERNIX_AVX512F_INSTANTIATE_QUANTIZE(7);
PERNIX_AVX512F_INSTANTIATE_QUANTIZE(8);
PERNIX_AVX512F_INSTANTIATE_QUANTIZE(9);
PERNIX_AVX512F_INSTANTIATE_QUANTIZE(10);
PERNIX_AVX512F_INSTANTIATE_QUANTIZE(11);
PERNIX_AVX512F_INSTANTIATE_QUANTIZE(12);
PERNIX_AVX512F_INSTANTIATE_QUANTIZE(13);
PERNIX_AVX512F_INSTANTIATE_QUANTIZE(14);
PERNIX_AVX512F_INSTANTIATE_QUANTIZE(15);
PERNIX_AVX512F_INSTANTIATE_QUANTIZE(16);
PERNIX_AVX512F_INSTANTIATE_QUANTIZE(17);
PERNIX_AVX512F_INSTANTIATE_QUANTIZE(18);
PERNIX_AVX512F_INSTANTIATE_QUANTIZE(19);
PERNIX_AVX512F_INSTANTIATE_QUANTIZE(20);
PERNIX_AVX512F_INSTANTIATE_QUANTIZE(21);
PERNIX_AVX512F_INSTANTIATE_QUANTIZE(22);
PERNIX_AVX512F_INSTANTIATE_QUANTIZE(23);
PERNIX_AVX512F_INSTANTIATE_QUANTIZE(24);
PERNIX_AVX512F_INSTANTIATE_QUANTIZE(25);
PERNIX_AVX512F_INSTANTIATE_QUANTIZE(26);
PERNIX_AVX512F_INSTANTIATE_QUANTIZE(27);
PERNIX_AVX512F_INSTANTIATE_QUANTIZE(28);
PERNIX_AVX512F_INSTANTIATE_QUANTIZE(29);
PERNIX_AVX512F_INSTANTIATE_QUANTIZE(30);
PERNIX_AVX512F_INSTANTIATE_QUANTIZE(31);
PERNIX_AVX512F_INSTANTIATE_QUANTIZE(32);
#undef PERNIX_AVX512F_INSTANTIATE_QUANTIZE

template void dequantize_unchecked<detail::SignedQuantizedValue, float>(
    std::span<const detail::SignedQuantizedValue>, float, std::span<float>) noexcept;
template void dequantize_unchecked<detail::SignedQuantizedValue, double>(
    std::span<const detail::SignedQuantizedValue>, double, std::span<double>) noexcept;
template void dequantize_unchecked<detail::RawPackedValue, float>(
    std::span<const detail::RawPackedValue>, float, std::span<float>) noexcept;
template void dequantize_unchecked<detail::RawPackedValue, double>(
    std::span<const detail::RawPackedValue>, double, std::span<double>) noexcept;
}  // namespace pernix::internal::avx512f_stage
