#ifndef PERNIX_CPU_X86_64_AVX512VBMI_REGISTER_PRIMITIVES_HPP
#define PERNIX_CPU_X86_64_AVX512VBMI_REGISTER_PRIMITIVES_HPP

#include <pernix/detail/integer_representation.hpp>

#include <immintrin.h>

#include <cstddef>
#include <span>

namespace pernix::internal::avx512vbmi_stage {
template <unsigned Bits>
void pack_group_register(__m512i values, u8* output, unsigned output_bytes) noexcept;
template <unsigned Bits>
__m512i unpack_group_register(std::span<const u8> input, std::size_t byte_offset) noexcept;
}  // namespace pernix::internal::avx512vbmi_stage

#endif  // PERNIX_CPU_X86_64_AVX512VBMI_REGISTER_PRIMITIVES_HPP
