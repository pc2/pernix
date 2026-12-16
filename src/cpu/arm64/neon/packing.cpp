#include <pernix/backend/neon.hpp>
#include "register_primitives.hpp"

#include <arm_neon.h>

#include <array>
#include <span>
#include <type_traits>

namespace pernix::internal::neon_stage {
namespace {
template <unsigned Bits>
constexpr u32 value_mask() noexcept {
    if constexpr (Bits == 32U)
        return 0xffffffffU;
    else
        return (u32{1} << Bits) - 1U;
}

template <unsigned Bits, typename IntegerT>
u32 packed_word(const std::span<const IntegerT> input, const std::size_t word_index) noexcept {
    constexpr std::size_t kTerms = (32U + Bits - 1U) / Bits + 1U;
    const std::size_t bit_start = word_index * 32U;
    const std::size_t first_value = bit_start / Bits;
    const int first_offset = static_cast<int>(bit_start % Bits);
    u32 result = 0;
    for (std::size_t term = 0; term < kTerms; ++term) {
        const int shift = static_cast<int>(term * Bits) - first_offset;
        if (shift <= -32 || shift >= 32) continue;
        const std::size_t value_index = first_value + term;
        const u32 value = value_index < input.size() ? static_cast<u32>(input[value_index]) & value_mask<Bits>() : 0U;
        result |= shift < 0 ? value >> static_cast<unsigned>(-shift) : value << static_cast<unsigned>(shift);
    }
    return result;
}

template <unsigned Bits, typename IntegerT>
void pack_impl(const std::span<const IntegerT> input, const std::span<u8> output) noexcept {
    constexpr std::size_t kTerms = (32U + Bits - 1U) / Bits + 1U;
    const std::size_t word_count = output.size() / sizeof(u32);
    std::size_t word_base = 0;
    for (; word_base + 4U <= word_count; word_base += 4U) {
        uint32x4_t packed = vdupq_n_u32(0U);
        for (std::size_t term = 0; term < kTerms; ++term) {
            std::array<u32, 4> lanes{};
            std::array<i32, 4> shifts{};
            for (std::size_t lane = 0; lane < 4U; ++lane) {
                const std::size_t word_index = word_base + lane;
                const std::size_t bit_start = word_index * 32U;
                const std::size_t first_value = bit_start / Bits;
                const int offset = static_cast<int>(bit_start % Bits);
                const int shift = static_cast<int>(term * Bits) - offset;
                shifts[lane] = shift;
                const std::size_t value_index = first_value + term;
                if (shift > -32 && shift < 32 && value_index < input.size())
                    lanes[lane] = static_cast<u32>(input[value_index]) & value_mask<Bits>();
            }
            const uint32x4_t values = vld1q_u32(lanes.data());
            const int32x4_t shift_vector = vld1q_s32(shifts.data());
            packed = neon_register::accumulate_packed_fields(packed, values, shift_vector);
        }
        vst1q_u8(output.data() + word_base * sizeof(u32), vreinterpretq_u8_u32(packed));
    }
    for (; word_base < word_count; ++word_base) {
        const u32 word = packed_word<Bits>(input, word_base);
        const std::size_t byte = word_base * sizeof(u32);
        output[byte] = static_cast<u8>(word);
        output[byte + 1U] = static_cast<u8>(word >> 8U);
        output[byte + 2U] = static_cast<u8>(word >> 16U);
        output[byte + 3U] = static_cast<u8>(word >> 24U);
    }
}
}  // namespace

template <unsigned Bits, typename IntegerT>
void pack_unchecked(std::span<const IntegerT> input, std::span<u8> output) noexcept {
    pack_impl<Bits>(input, output);
}

#define PERNIX_NEON_INSTANTIATE_PACK(BITS) \
    template void pack_unchecked<BITS, detail::SignedQuantizedValue>(std::span<const detail::SignedQuantizedValue>, std::span<u8>) noexcept; \
    template void pack_unchecked<BITS, detail::RawPackedValue>(std::span<const detail::RawPackedValue>, std::span<u8>) noexcept

PERNIX_NEON_INSTANTIATE_PACK(1);
PERNIX_NEON_INSTANTIATE_PACK(2);
PERNIX_NEON_INSTANTIATE_PACK(3);
PERNIX_NEON_INSTANTIATE_PACK(4);
PERNIX_NEON_INSTANTIATE_PACK(5);
PERNIX_NEON_INSTANTIATE_PACK(6);
PERNIX_NEON_INSTANTIATE_PACK(7);
PERNIX_NEON_INSTANTIATE_PACK(8);
PERNIX_NEON_INSTANTIATE_PACK(9);
PERNIX_NEON_INSTANTIATE_PACK(10);
PERNIX_NEON_INSTANTIATE_PACK(11);
PERNIX_NEON_INSTANTIATE_PACK(12);
PERNIX_NEON_INSTANTIATE_PACK(13);
PERNIX_NEON_INSTANTIATE_PACK(14);
PERNIX_NEON_INSTANTIATE_PACK(15);
PERNIX_NEON_INSTANTIATE_PACK(16);
PERNIX_NEON_INSTANTIATE_PACK(17);
PERNIX_NEON_INSTANTIATE_PACK(18);
PERNIX_NEON_INSTANTIATE_PACK(19);
PERNIX_NEON_INSTANTIATE_PACK(20);
PERNIX_NEON_INSTANTIATE_PACK(21);
PERNIX_NEON_INSTANTIATE_PACK(22);
PERNIX_NEON_INSTANTIATE_PACK(23);
PERNIX_NEON_INSTANTIATE_PACK(24);
PERNIX_NEON_INSTANTIATE_PACK(25);
PERNIX_NEON_INSTANTIATE_PACK(26);
PERNIX_NEON_INSTANTIATE_PACK(27);
PERNIX_NEON_INSTANTIATE_PACK(28);
PERNIX_NEON_INSTANTIATE_PACK(29);
PERNIX_NEON_INSTANTIATE_PACK(30);
PERNIX_NEON_INSTANTIATE_PACK(31);
PERNIX_NEON_INSTANTIATE_PACK(32);
#undef PERNIX_NEON_INSTANTIATE_PACK
}  // namespace pernix::internal::neon_stage
