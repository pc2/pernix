#ifndef PERNIX_CPU_X86_64_AVX512F_REGISTER_PRIMITIVES_HPP
#define PERNIX_CPU_X86_64_AVX512F_REGISTER_PRIMITIVES_HPP

#include <pernix/detail/integer_representation.hpp>

#include <immintrin.h>

namespace pernix::internal::avx512f_stage {
template <unsigned Bits>
__m512i quantize_scaled_ps_register(__m512 scaled) noexcept;
template <unsigned Bits>
__m256i quantize_scaled_pd_register(__m512d scaled) noexcept;
template <unsigned Bits>
__m512i quantize_ps_register(const float* input, float inverse_scale) noexcept;
template <unsigned Bits>
__m256i quantize_pd_register(const double* input, double inverse_scale) noexcept;
template <typename IntegerT>
__m512 dequantize_ps_register(__m512i values, float scale) noexcept;
template <typename IntegerT>
__m512d dequantize_pd_register(__m256i values, double scale) noexcept;
}  // namespace pernix::internal::avx512f_stage

#endif  // PERNIX_CPU_X86_64_AVX512F_REGISTER_PRIMITIVES_HPP
