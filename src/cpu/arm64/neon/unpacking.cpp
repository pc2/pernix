#include <pernix/backend/neon.hpp>

#include <arm_neon.h>

#include <array>
#include <span>

namespace pernix::internal::neon_stage {
namespace {
template <unsigned Bits>
constexpr u32 value_mask() noexcept {
    if constexpr (Bits == 32U)
        return 0xffffffffU;
    else
        return (u32{1} << Bits) - 1U;
}

u32 load_little_endian_word(const std::span<const u8> input, const std::size_t word_index) noexcept {
    const std::size_t byte = word_index * sizeof(u32);
    if (byte + sizeof(u32) > input.size()) return 0U;
    return static_cast<u32>(input[byte]) | (static_cast<u32>(input[byte + 1U]) << 8U) |
           (static_cast<u32>(input[byte + 2U]) << 16U) | (static_cast<u32>(input[byte + 3U]) << 24U);
}

template <unsigned Bits>
u32 unpacked_value(const std::span<const u8> input, const std::size_t value_index) noexcept {
    const std::size_t bit_start = value_index * Bits;
    const std::size_t word_index = bit_start / 32U;
    const unsigned offset = static_cast<unsigned>(bit_start % 32U);
    const u32 low = load_little_endian_word(input, word_index);
    const u32 high = load_little_endian_word(input, word_index + 1U);
    const u32 high_bits = offset == 0U ? 0U : high << (32U - offset);
    return ((low >> offset) | high_bits) & value_mask<Bits>();
}

template <unsigned Bits>
void unpack_impl(const std::span<const u8> input, const std::span<detail::RawPackedValue> output) noexcept {
    std::size_t index = 0;
    for (; index + 4U <= output.size(); index += 4U) {
        std::array<u32, 4> low{};
        std::array<u32, 4> high{};
        std::array<i32, 4> low_shifts{};
        std::array<i32, 4> high_shifts{};
        for (std::size_t lane = 0; lane < 4U; ++lane) {
            const std::size_t bit_start = (index + lane) * Bits;
            const std::size_t word_index = bit_start / 32U;
            const unsigned offset = static_cast<unsigned>(bit_start % 32U);
            low[lane] = load_little_endian_word(input, word_index);
            high[lane] = load_little_endian_word(input, word_index + 1U);
            low_shifts[lane] = -static_cast<i32>(offset);
            high_shifts[lane] = static_cast<i32>(32U - offset);
        }
        const uint32x4_t first = vshlq_u32(vld1q_u32(low.data()), vld1q_s32(low_shifts.data()));
        const uint32x4_t second = vshlq_u32(vld1q_u32(high.data()), vld1q_s32(high_shifts.data()));
        const uint32x4_t values = vandq_u32(vorrq_u32(first, second), vdupq_n_u32(value_mask<Bits>()));
        vst1q_u32(output.data() + index, values);
    }
    for (; index < output.size(); ++index)
        output[index] = unpacked_value<Bits>(input, index);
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
