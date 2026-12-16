#include <pernix/backend/sve.hpp>
#include "register_primitives.hpp"

#include <arm_sve.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

namespace pernix::internal::sve_stage {
namespace {
inline constexpr std::size_t kMaximumBlockBytes = 1024;
inline constexpr std::size_t kMaximumInputWords = kMaximumBlockBytes / sizeof(u32);

template <unsigned Bits>
void unpack_impl(const std::span<const u8> input, const std::span<detail::RawPackedValue> output) noexcept {
    std::array<u32, kMaximumInputWords> words{};
    std::memcpy(words.data(), input.data(), input.size());
    const std::size_t word_count = input.size() / sizeof(u32);
    const auto value_count = static_cast<std::uint64_t>(output.size());
    const std::size_t lanes = svcntw();

    for (std::size_t value = 0; value < output.size();) {
        const svbool_t pg = svwhilelt_b32_u64(static_cast<std::uint64_t>(value), value_count);
        const svuint32_t indices = svindex_u32(static_cast<u32>(value), 1U);
        const svuint32_t unpacked = sve_register::unpack_word_lanes<Bits>(
            pg, indices, words.data(), static_cast<u32>(word_count), 0U);
        svst1_u32(pg, output.data() + value, unpacked);

        const std::size_t remaining = output.size() - value;
        value += remaining < lanes ? remaining : lanes;
    }
}
}  // namespace

template <unsigned Bits>
void unpack_unchecked(const std::span<const u8> input, const std::span<detail::RawPackedValue> output) noexcept {
    unpack_impl<Bits>(input, output);
}

#define PERNIX_SVE_INSTANTIATE_UNPACK(BITS) \
    template void unpack_unchecked<BITS>(std::span<const u8>, std::span<detail::RawPackedValue>) noexcept

PERNIX_SVE_INSTANTIATE_UNPACK(1);
PERNIX_SVE_INSTANTIATE_UNPACK(2);
PERNIX_SVE_INSTANTIATE_UNPACK(3);
PERNIX_SVE_INSTANTIATE_UNPACK(4);
PERNIX_SVE_INSTANTIATE_UNPACK(5);
PERNIX_SVE_INSTANTIATE_UNPACK(6);
PERNIX_SVE_INSTANTIATE_UNPACK(7);
PERNIX_SVE_INSTANTIATE_UNPACK(8);
PERNIX_SVE_INSTANTIATE_UNPACK(9);
PERNIX_SVE_INSTANTIATE_UNPACK(10);
PERNIX_SVE_INSTANTIATE_UNPACK(11);
PERNIX_SVE_INSTANTIATE_UNPACK(12);
PERNIX_SVE_INSTANTIATE_UNPACK(13);
PERNIX_SVE_INSTANTIATE_UNPACK(14);
PERNIX_SVE_INSTANTIATE_UNPACK(15);
PERNIX_SVE_INSTANTIATE_UNPACK(16);
PERNIX_SVE_INSTANTIATE_UNPACK(17);
PERNIX_SVE_INSTANTIATE_UNPACK(18);
PERNIX_SVE_INSTANTIATE_UNPACK(19);
PERNIX_SVE_INSTANTIATE_UNPACK(20);
PERNIX_SVE_INSTANTIATE_UNPACK(21);
PERNIX_SVE_INSTANTIATE_UNPACK(22);
PERNIX_SVE_INSTANTIATE_UNPACK(23);
PERNIX_SVE_INSTANTIATE_UNPACK(24);
PERNIX_SVE_INSTANTIATE_UNPACK(25);
PERNIX_SVE_INSTANTIATE_UNPACK(26);
PERNIX_SVE_INSTANTIATE_UNPACK(27);
PERNIX_SVE_INSTANTIATE_UNPACK(28);
PERNIX_SVE_INSTANTIATE_UNPACK(29);
PERNIX_SVE_INSTANTIATE_UNPACK(30);
PERNIX_SVE_INSTANTIATE_UNPACK(31);
PERNIX_SVE_INSTANTIATE_UNPACK(32);
#undef PERNIX_SVE_INSTANTIATE_UNPACK
}  // namespace pernix::internal::sve_stage
