#ifndef PERNIX_CPU_X86_64_BMI2_REGISTER_PRIMITIVES_HPP
#define PERNIX_CPU_X86_64_BMI2_REGISTER_PRIMITIVES_HPP

#include <pernix/compat.h>

#include <immintrin.h>

#include <cstdint>
#include <limits>

namespace pernix::internal::bmi2_stage {
constexpr u64 low_mask(const unsigned count) noexcept {
    return count == 0 ? 0 : (count >= 64 ? std::numeric_limits<u64>::max() : (u64{1} << count) - 1U);
}

template <unsigned Bits>
constexpr u64 lane_mask(const unsigned lanes) noexcept {
    constexpr unsigned width = Bits <= 8U ? 8U : (Bits <= 16U ? 16U : 32U);
    constexpr u64 value_mask = low_mask(Bits);
    u64 mask = 0;
    for (unsigned lane = 0; lane < lanes; ++lane) mask |= value_mask << (lane * width);
    return mask;
}

template <unsigned Bits>
u64 pack_group_bits(const u64 spread, const unsigned lanes) noexcept {
    return _pext_u64(spread, lane_mask<Bits>(lanes));
}

template <unsigned Bits>
u64 unpack_group_bits(const u64 packed, const unsigned lanes) noexcept {
    return _pdep_u64(packed, lane_mask<Bits>(lanes));
}
}  // namespace pernix::internal::bmi2_stage

#endif  // PERNIX_CPU_X86_64_BMI2_REGISTER_PRIMITIVES_HPP
