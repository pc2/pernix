#include <pernix/backend/bmi2.hpp>
#include <pernix/detail/scalar_codec.hpp>
#include "bit_stream.hpp"
#include "register_primitives.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstdint>
#include <span>

namespace pernix::internal::bmi2_stage {
namespace {
template <unsigned Bits>
inline constexpr unsigned kLaneWidth = Bits <= 8U ? 8U : (Bits <= 16U ? 16U : 32U);

template <unsigned Bits>
inline constexpr unsigned kGroupLanes = 64U / kLaneWidth<Bits>;

template <unsigned Bits, typename IntegerT>
void pack_block(const u32 block_bytes, const std::span<const IntegerT> input, const std::span<u8> output) noexcept {
    const usize values = static_cast<usize>(block_bytes) * 8U / Bits;
    if constexpr (Bits == 4U) {
        for (usize index = 0; index < values; index += 2U) {
            const u32 first = static_cast<u32>(input[index]) & 0x0fU;
            const u32 second = static_cast<u32>(input[index + 1U]) & 0x0fU;
            output[index / 2U] = static_cast<u8>(first | (second << 4U));
        }
        std::fill(output.begin() + static_cast<std::ptrdiff_t>((values + 1U) / 2U), output.end(), u8{0});
    } else if constexpr (Bits == 8U) {
        for (usize index = 0; index < values; ++index) {
            output[index] = static_cast<u8>(static_cast<u32>(input[index]));
        }
        std::fill(output.begin() + static_cast<std::ptrdiff_t>(values), output.end(), u8{0});
    } else if constexpr (Bits == 16U) {
        for (usize index = 0; index < values; index += 4U) {
            const u64 word = pernix::detail::scalar::pack_four_u16(static_cast<u32>(input[index]),
                                                                    static_cast<u32>(input[index + 1U]),
                                                                    static_cast<u32>(input[index + 2U]),
                                                                    static_cast<u32>(input[index + 3U]));
            pernix::detail::scalar::store_little_endian_word(word, output, (index / 4U) * sizeof(u64));
        }
        std::fill(output.begin() + static_cast<std::ptrdiff_t>(values * 2U), output.end(), u8{0});
    } else if constexpr (Bits == 32U) {
        for (usize index = 0; index < values; index += 2U) {
            const u64 word = pernix::detail::scalar::pack_two_u32(static_cast<u32>(input[index]),
                                                                  static_cast<u32>(input[index + 1U]));
            pernix::detail::scalar::store_little_endian_word(word, output, (index / 2U) * sizeof(u64));
        }
        std::fill(output.begin() + static_cast<std::ptrdiff_t>(values * 4U), output.end(), u8{0});
    } else {
        constexpr unsigned max_lanes = kGroupLanes<Bits>;
        constexpr unsigned container_width = kLaneWidth<Bits>;
        constexpr u64 value_mask = low_mask(Bits);
        StreamWriter writer(output);
        const usize full_groups = values / max_lanes;
        for (usize group = 0; group < full_groups; ++group) {
            u64 spread = 0;
            const usize first = group * max_lanes;
            for (unsigned lane = 0; lane < max_lanes; ++lane) {
                const u64 value = static_cast<u32>(input[first + lane]) & value_mask;
                spread |= value << (lane * container_width);
            }
            writer.push(pack_group_bits<Bits>(spread, max_lanes), max_lanes * Bits);
        }
        const unsigned tail_lanes = static_cast<unsigned>(values % max_lanes);
        if (tail_lanes != 0U) {
            u64 spread = 0;
            const usize first = full_groups * max_lanes;
            for (unsigned lane = 0; lane < tail_lanes; ++lane) {
                const u64 value = static_cast<u32>(input[first + lane]) & value_mask;
                spread |= value << (lane * container_width);
            }
            writer.push(pack_group_bits<Bits>(spread, tail_lanes), tail_lanes * Bits);
        }
        writer.finish();
    }
}

template <unsigned Bits>
void unpack_block(const u32 block_bytes, const std::span<const u8> input,
                  const std::span<detail::RawPackedValue> output) noexcept {
    const usize values = static_cast<usize>(block_bytes) * 8U / Bits;
    if constexpr (Bits == 4U) {
        for (usize index = 0; index < values; index += 2U) {
            const u8 packed = input[index / 2U];
            output[index] = static_cast<detail::RawPackedValue>(packed & 0x0fU);
            output[index + 1U] = static_cast<detail::RawPackedValue>(packed >> 4U);
        }
    } else if constexpr (Bits == 8U) {
        for (usize index = 0; index < values; ++index) {
            output[index] = input[index];
        }
    } else if constexpr (Bits == 16U) {
        for (usize index = 0; index < values; index += 4U) {
            const u64 word = pernix::detail::scalar::load_little_endian_word(input, (index / 4U) * sizeof(u64));
            output[index] = static_cast<detail::RawPackedValue>(word & 0xffffU);
            output[index + 1U] = static_cast<detail::RawPackedValue>((word >> 16U) & 0xffffU);
            output[index + 2U] = static_cast<detail::RawPackedValue>((word >> 32U) & 0xffffU);
            output[index + 3U] = static_cast<detail::RawPackedValue>((word >> 48U) & 0xffffU);
        }
    } else if constexpr (Bits == 32U) {
        for (usize index = 0; index < values; index += 2U) {
            const u64 word = pernix::detail::scalar::load_little_endian_word(input, (index / 2U) * sizeof(u64));
            output[index] = static_cast<detail::RawPackedValue>(word);
            output[index + 1U] = static_cast<detail::RawPackedValue>(word >> 32U);
        }
    } else {
        constexpr unsigned max_lanes = kGroupLanes<Bits>;
        constexpr unsigned container_width = kLaneWidth<Bits>;
        constexpr u64 value_mask = low_mask(Bits);
        StreamReader reader(input.first(block_bytes));
        const usize full_groups = values / max_lanes;
        for (usize group = 0; group < full_groups; ++group) {
            const u64 packed = reader.read(max_lanes * Bits);
            const u64 spread = unpack_group_bits<Bits>(packed, max_lanes);
            const usize first = group * max_lanes;
            for (unsigned lane = 0; lane < max_lanes; ++lane) {
                output[first + lane] = static_cast<detail::RawPackedValue>((spread >> (lane * container_width)) & value_mask);
            }
        }
        const unsigned tail_lanes = static_cast<unsigned>(values % max_lanes);
        if (tail_lanes != 0U) {
            const u64 packed = reader.read(tail_lanes * Bits);
            const u64 spread = unpack_group_bits<Bits>(packed, tail_lanes);
            const usize first = full_groups * max_lanes;
            for (unsigned lane = 0; lane < tail_lanes; ++lane) {
                output[first + lane] = static_cast<detail::RawPackedValue>((spread >> (lane * container_width)) & value_mask);
            }
        }
    }
}

}  // namespace

template <unsigned Bits, typename IntegerT>
void pack_block_unchecked(const u32 block_bytes, const std::span<const IntegerT> input,
                          const std::span<u8> output) noexcept {
    pack_block<Bits>(block_bytes, input, output);
}

template <unsigned Bits>
void unpack_block_unchecked(const u32 block_bytes, const std::span<const u8> input,
                            const std::span<detail::RawPackedValue> output) noexcept {
    unpack_block<Bits>(block_bytes, input, output);
}

#define PERNIX_BMI2_INSTANTIATE(BITS)                                                                                         \
    template void pack_block_unchecked<BITS, detail::SignedQuantizedValue>(                                                   \
        u32, std::span<const detail::SignedQuantizedValue>, std::span<u8>) noexcept;                                           \
    template void pack_block_unchecked<BITS, detail::RawPackedValue>(                                                         \
        u32, std::span<const detail::RawPackedValue>, std::span<u8>) noexcept;                                                \
    template void unpack_block_unchecked<BITS>(u32, std::span<const u8>, std::span<detail::RawPackedValue>) noexcept

PERNIX_BMI2_INSTANTIATE(1);
PERNIX_BMI2_INSTANTIATE(2);
PERNIX_BMI2_INSTANTIATE(3);
PERNIX_BMI2_INSTANTIATE(4);
PERNIX_BMI2_INSTANTIATE(5);
PERNIX_BMI2_INSTANTIATE(6);
PERNIX_BMI2_INSTANTIATE(7);
PERNIX_BMI2_INSTANTIATE(8);
PERNIX_BMI2_INSTANTIATE(9);
PERNIX_BMI2_INSTANTIATE(10);
PERNIX_BMI2_INSTANTIATE(11);
PERNIX_BMI2_INSTANTIATE(12);
PERNIX_BMI2_INSTANTIATE(13);
PERNIX_BMI2_INSTANTIATE(14);
PERNIX_BMI2_INSTANTIATE(15);
PERNIX_BMI2_INSTANTIATE(16);
PERNIX_BMI2_INSTANTIATE(17);
PERNIX_BMI2_INSTANTIATE(18);
PERNIX_BMI2_INSTANTIATE(19);
PERNIX_BMI2_INSTANTIATE(20);
PERNIX_BMI2_INSTANTIATE(21);
PERNIX_BMI2_INSTANTIATE(22);
PERNIX_BMI2_INSTANTIATE(23);
PERNIX_BMI2_INSTANTIATE(24);
PERNIX_BMI2_INSTANTIATE(25);
PERNIX_BMI2_INSTANTIATE(26);
PERNIX_BMI2_INSTANTIATE(27);
PERNIX_BMI2_INSTANTIATE(28);
PERNIX_BMI2_INSTANTIATE(29);
PERNIX_BMI2_INSTANTIATE(30);
PERNIX_BMI2_INSTANTIATE(31);
PERNIX_BMI2_INSTANTIATE(32);
#undef PERNIX_BMI2_INSTANTIATE
}  // namespace pernix::internal::bmi2_stage
