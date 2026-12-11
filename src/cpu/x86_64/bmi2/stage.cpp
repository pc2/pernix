#include <pernix/backend/bmi2.hpp>
#include <pernix/detail/scalar_codec.hpp>

#include <immintrin.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <span>

namespace pernix::internal::bmi2_stage {
namespace {
constexpr u64 low_mask(const unsigned count) noexcept {
    return count == 0 ? 0 : (count >= 64 ? std::numeric_limits<u64>::max() : (u64{1} << count) - 1U);
}

class StreamWriter {
public:
    explicit StreamWriter(const std::span<u8> output) noexcept : output_(output) {}

    void push(const u64 value, unsigned count) noexcept {
        const unsigned combined_bits = held_bits_ + count;
        word_ |= value << held_bits_;
        if (combined_bits >= 64U) {
            pernix::detail::scalar::store_little_endian_word(word_, output_, written_);
            written_ += sizeof(u64);
            held_bits_ = combined_bits - 64U;
            word_ = held_bits_ == 0 ? 0 : value >> (count - held_bits_);
        } else {
            held_bits_ = combined_bits;
        }
    }

    void finish() noexcept {
        const usize tail_bytes = (held_bits_ + 7U) / 8U;
        for (usize index = 0; index < tail_bytes; ++index) {
            output_[written_ + index] = static_cast<u8>(word_ >> (index * 8U));
        }
        written_ += tail_bytes;
        std::fill(output_.begin() + static_cast<std::ptrdiff_t>(written_), output_.end(), u8{0});
    }

private:
    std::span<u8> output_;
    usize written_ = 0;
    u64 word_ = 0;
    unsigned held_bits_ = 0;
};

class StreamReader {
public:
    explicit StreamReader(const std::span<const u8> input) noexcept : input_(input) {}

    u64 read(const unsigned count) noexcept {
        const usize byte_offset = bit_offset_ / 8U;
        const unsigned bit_shift = static_cast<unsigned>(bit_offset_ % 8U);
        u64 value = pernix::detail::scalar::load_little_endian_word(input_, byte_offset) >> bit_shift;
        if (bit_shift != 0U && count > 64U - bit_shift && byte_offset + sizeof(u64) < input_.size()) {
            value |= static_cast<u64>(input_[byte_offset + sizeof(u64)]) << (64U - bit_shift);
        }
        if (count < 64U) value &= low_mask(count);
        bit_offset_ += count;
        return value;
    }

private:
    std::span<const u8> input_;
    usize bit_offset_ = 0;
};

template <unsigned Bits>
inline constexpr unsigned kLaneWidth = Bits <= 8U ? 8U : (Bits <= 16U ? 16U : 32U);

template <unsigned Bits>
inline constexpr unsigned kGroupLanes = 64U / kLaneWidth<Bits>;

template <unsigned Bits>
constexpr u64 lane_mask(const unsigned lanes) noexcept {
    constexpr unsigned width = kLaneWidth<Bits>;
    constexpr u64 value_mask = low_mask(Bits);
    u64 mask = 0;
    for (unsigned lane = 0; lane < lanes; ++lane) {
        mask |= value_mask << (lane * width);
    }
    return mask;
}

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
        constexpr u64 positions = lane_mask<Bits>(max_lanes);
        StreamWriter writer(output);
        const usize full_groups = values / max_lanes;
        for (usize group = 0; group < full_groups; ++group) {
            u64 spread = 0;
            const usize first = group * max_lanes;
            for (unsigned lane = 0; lane < max_lanes; ++lane) {
                const u64 value = static_cast<u32>(input[first + lane]) & value_mask;
                spread |= value << (lane * container_width);
            }
            writer.push(_pext_u64(spread, positions), max_lanes * Bits);
        }
        const unsigned tail_lanes = static_cast<unsigned>(values % max_lanes);
        if (tail_lanes != 0U) {
            u64 spread = 0;
            const usize first = full_groups * max_lanes;
            for (unsigned lane = 0; lane < tail_lanes; ++lane) {
                const u64 value = static_cast<u32>(input[first + lane]) & value_mask;
                spread |= value << (lane * container_width);
            }
            writer.push(_pext_u64(spread, lane_mask<Bits>(tail_lanes)), tail_lanes * Bits);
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
        constexpr u64 positions = lane_mask<Bits>(max_lanes);
        StreamReader reader(input.first(block_bytes));
        const usize full_groups = values / max_lanes;
        for (usize group = 0; group < full_groups; ++group) {
            const u64 packed = reader.read(max_lanes * Bits);
            const u64 spread = _pdep_u64(packed, positions);
            const usize first = group * max_lanes;
            for (unsigned lane = 0; lane < max_lanes; ++lane) {
                output[first + lane] = static_cast<detail::RawPackedValue>((spread >> (lane * container_width)) & value_mask);
            }
        }
        const unsigned tail_lanes = static_cast<unsigned>(values % max_lanes);
        if (tail_lanes != 0U) {
            const u64 packed = reader.read(tail_lanes * Bits);
            const u64 spread = _pdep_u64(packed, lane_mask<Bits>(tail_lanes));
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
