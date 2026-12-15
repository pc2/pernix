#ifndef PERNIX_CPU_X86_64_AVX2_REGISTER_PRIMITIVES_HPP
#define PERNIX_CPU_X86_64_AVX2_REGISTER_PRIMITIVES_HPP

#include <pernix/detail/integer_representation.hpp>

#include <immintrin.h>

#include <cstddef>
#include <span>

#include "register_compose.hpp"

namespace pernix::internal::avx2_stage {
template <unsigned Bits>
__m256i quantize_ps_register(const float* input, float inverse_scale) noexcept;
template <unsigned Bits>
__m128i quantize_pd_register(const double* input, double inverse_scale) noexcept;
template <typename IntegerT>
__m256 dequantize_ps_register(__m256i values, float scale) noexcept;
template <typename IntegerT>
__m256d dequantize_pd_register(__m128i values, double scale) noexcept;
template <unsigned Bits>
void pack_group_register(__m256i values, u8* output) noexcept;
template <unsigned Bits>
__m256i unpack_group_register(std::span<const u8> input, std::size_t byte_offset) noexcept;
}  // namespace pernix::internal::avx2_stage

#endif  // PERNIX_CPU_X86_64_AVX2_REGISTER_PRIMITIVES_HPP
