#ifndef PERNIX_CPU_X86_64_AVX512F_REGISTER_COMPOSE_HPP
#define PERNIX_CPU_X86_64_AVX512F_REGISTER_COMPOSE_HPP

#include <pernix/detail/integer_representation.hpp>

#include <immintrin.h>
#include <limits>
#include <type_traits>

namespace pernix::internal::avx512f_stage::composition {
template <unsigned Bits>
inline constexpr i64 kMinimum = Bits == 1U ? i64{0} : -(i64{1} << (Bits - 1U));

template <unsigned Bits>
inline constexpr i64 kMaximum = Bits == 1U ? i64{1} : (i64{1} << (Bits - 1U)) - 1;

template <unsigned Bits>
inline __m512i quantize_scaled_ps_register(const __m512 scaled) noexcept {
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
inline __m256i quantize_scaled_pd_register(const __m512d scaled) noexcept {
    const __mmask8 nan = _mm512_cmp_pd_mask(scaled, scaled, _CMP_UNORD_Q);
    const __m512d clean = _mm512_mask_mov_pd(scaled, nan, _mm512_setzero_pd());
    const __m512d lower = _mm512_set1_pd(static_cast<double>(kMinimum<Bits>));
    const __m512d upper = _mm512_set1_pd(static_cast<double>(kMaximum<Bits>));
    const __m512d clamped = _mm512_min_pd(_mm512_max_pd(clean, lower), upper);
    return _mm512_cvtpd_epi32(clamped);
}

template <unsigned Bits>
inline __m512i quantize_ps_values(const __m512 values, const float inverse_scale) noexcept {
    return quantize_scaled_ps_register<Bits>(_mm512_mul_ps(values, _mm512_set1_ps(inverse_scale)));
}

template <unsigned Bits>
inline __m256i quantize_pd_values(const __m512d values, const double inverse_scale) noexcept {
    return quantize_scaled_pd_register<Bits>(_mm512_mul_pd(values, _mm512_set1_pd(inverse_scale)));
}

template <unsigned Bits>
inline __m512i quantize_ps_register(const float* input, const float inverse_scale) noexcept {
    return quantize_ps_values<Bits>(_mm512_loadu_ps(input), inverse_scale);
}

template <unsigned Bits>
inline __m256i quantize_pd_register(const double* input, const double inverse_scale) noexcept {
    return quantize_pd_values<Bits>(_mm512_loadu_pd(input), inverse_scale);
}

template <typename IntegerT>
inline __m512 dequantize_ps_register(const __m512i values, const float scale) noexcept {
    if constexpr (std::is_same_v<IntegerT, detail::SignedQuantizedValue>) {
        return _mm512_mul_ps(_mm512_cvtepi32_ps(values), _mm512_set1_ps(scale));
    } else {
        return _mm512_mul_ps(_mm512_cvtepu32_ps(values), _mm512_set1_ps(scale));
    }
}

template <typename IntegerT>
inline __m512d dequantize_pd_register(const __m256i values, const double scale) noexcept {
    if constexpr (std::is_same_v<IntegerT, detail::SignedQuantizedValue>) {
        return _mm512_mul_pd(_mm512_cvtepi32_pd(values), _mm512_set1_pd(scale));
    } else {
        return _mm512_mul_pd(_mm512_cvtepu32_pd(values), _mm512_set1_pd(scale));
    }
}
}  // namespace pernix::internal::avx512f_stage::composition

#endif  // PERNIX_CPU_X86_64_AVX512F_REGISTER_COMPOSE_HPP
