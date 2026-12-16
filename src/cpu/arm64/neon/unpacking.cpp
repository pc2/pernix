#include <pernix/backend/neon.hpp>
#include "register_primitives.hpp"

#include <arm_neon.h>

#include <array>
#include <span>

namespace pernix::internal::neon_stage {
namespace {
template <unsigned Bits>
void unpack_impl(const std::span<const u8> input, const std::span<detail::RawPackedValue> output) noexcept {
    std::size_t index = 0;
    for (; index + 4U <= output.size(); index += 4U) {
        const uint32x4_t values = neon_register::unpack_four<Bits>(input.data(), input.size(), index);
        vst1q_u32(output.data() + index, values);
    }
    for (; index < output.size(); ++index)
        output[index] = neon_register::unpack_one<Bits>(input.data(), input.size(), index);
}
}  // namespace

template <unsigned Bits>
void unpack_unchecked(std::span<const u8> input, std::span<detail::RawPackedValue> output) noexcept {
    unpack_impl<Bits>(input, output);
}

#define PERNIX_NEON_INSTANTIATE_UNPACK(BITS) \
    template void unpack_unchecked<BITS>(std::span<const u8>, std::span<detail::RawPackedValue>) noexcept

PERNIX_NEON_INSTANTIATE_UNPACK(1);
PERNIX_NEON_INSTANTIATE_UNPACK(2);
PERNIX_NEON_INSTANTIATE_UNPACK(3);
PERNIX_NEON_INSTANTIATE_UNPACK(4);
PERNIX_NEON_INSTANTIATE_UNPACK(5);
PERNIX_NEON_INSTANTIATE_UNPACK(6);
PERNIX_NEON_INSTANTIATE_UNPACK(7);
PERNIX_NEON_INSTANTIATE_UNPACK(8);
PERNIX_NEON_INSTANTIATE_UNPACK(9);
PERNIX_NEON_INSTANTIATE_UNPACK(10);
PERNIX_NEON_INSTANTIATE_UNPACK(11);
PERNIX_NEON_INSTANTIATE_UNPACK(12);
PERNIX_NEON_INSTANTIATE_UNPACK(13);
PERNIX_NEON_INSTANTIATE_UNPACK(14);
PERNIX_NEON_INSTANTIATE_UNPACK(15);
PERNIX_NEON_INSTANTIATE_UNPACK(16);
PERNIX_NEON_INSTANTIATE_UNPACK(17);
PERNIX_NEON_INSTANTIATE_UNPACK(18);
PERNIX_NEON_INSTANTIATE_UNPACK(19);
PERNIX_NEON_INSTANTIATE_UNPACK(20);
PERNIX_NEON_INSTANTIATE_UNPACK(21);
PERNIX_NEON_INSTANTIATE_UNPACK(22);
PERNIX_NEON_INSTANTIATE_UNPACK(23);
PERNIX_NEON_INSTANTIATE_UNPACK(24);
PERNIX_NEON_INSTANTIATE_UNPACK(25);
PERNIX_NEON_INSTANTIATE_UNPACK(26);
PERNIX_NEON_INSTANTIATE_UNPACK(27);
PERNIX_NEON_INSTANTIATE_UNPACK(28);
PERNIX_NEON_INSTANTIATE_UNPACK(29);
PERNIX_NEON_INSTANTIATE_UNPACK(30);
PERNIX_NEON_INSTANTIATE_UNPACK(31);
PERNIX_NEON_INSTANTIATE_UNPACK(32);
#undef PERNIX_NEON_INSTANTIATE_UNPACK
}  // namespace pernix::internal::neon_stage
