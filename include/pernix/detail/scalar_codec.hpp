#ifndef PERNIX_DETAIL_SCALAR_CODEC_HPP
#define PERNIX_DETAIL_SCALAR_CODEC_HPP

#include <pernix/detail/batch_sizes.hpp>
#include <pernix/detail/integer_representation.hpp>
#include <pernix/detail/layout.hpp>
#include <pernix/detail/validation.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <type_traits>

namespace pernix::detail::scalar {
constexpr u64 byte_swap(u64 value) noexcept {
    value = ((value & 0x00ff00ff00ff00ffULL) << 8U) | ((value >> 8U) & 0x00ff00ff00ff00ffULL);
    value = ((value & 0x0000ffff0000ffffULL) << 16U) | ((value >> 16U) & 0x0000ffff0000ffffULL);
    return (value << 32U) | (value >> 32U);
}

inline u64 load_little_endian_word(const std::span<const u8> input, const usize offset) noexcept {
    const usize available = input.size() - offset;
    const usize count     = std::min<usize>(available, sizeof(u64));
    if (count == sizeof(u64)) {
        u64 word = 0;
        std::memcpy(&word, input.data() + offset, sizeof(word));
        if constexpr (std::endian::native == std::endian::big) {
            word = byte_swap(word);
        }
        return word;
    }

    u64 word = 0;
    for (usize index = 0; index < count; ++index) {
        word |= static_cast<u64>(input[offset + index]) << (index * 8U);
    }
    return word;
}

inline void store_little_endian_word(const u64 value, const std::span<u8> output, const usize offset) noexcept {
    u64 word = value;
    if constexpr (std::endian::native == std::endian::big) {
        word = byte_swap(word);
    }
    std::memcpy(output.data() + offset, &word, sizeof(word));
}

constexpr u64 low_mask(const unsigned bits) noexcept {
    return bits == 0 ? 0 : (bits >= 64 ? std::numeric_limits<u64>::max() : (u64{1} << bits) - u64{1});
}

constexpr u64 pack_four_u16(const u32 first, const u32 second, const u32 third, const u32 fourth) noexcept {
    constexpr u32 mask = std::numeric_limits<u16>::max();
    return static_cast<u64>(first & mask) | (static_cast<u64>(second & mask) << 16U) |
           (static_cast<u64>(third & mask) << 32U) | (static_cast<u64>(fourth & mask) << 48U);
}

constexpr u64 pack_two_u32(const u32 first, const u32 second) noexcept {
    return static_cast<u64>(first) | (static_cast<u64>(second) << 32U);
}

inline void pack_eight_u24(const std::array<u32, 8>& values, const std::span<u8> output, const usize offset) noexcept {
    constexpr u32 mask = 0x00ffffffU;
    const u64 v0 = static_cast<u64>(values[0] & mask);
    const u64 v1 = static_cast<u64>(values[1] & mask);
    const u64 v2 = static_cast<u64>(values[2] & mask);
    const u64 v3 = static_cast<u64>(values[3] & mask);
    const u64 v4 = static_cast<u64>(values[4] & mask);
    const u64 v5 = static_cast<u64>(values[5] & mask);
    const u64 v6 = static_cast<u64>(values[6] & mask);
    const u64 v7 = static_cast<u64>(values[7] & mask);

    store_little_endian_word(v0 | (v1 << 24U) | ((v2 & 0xffffU) << 48U), output, offset);
    store_little_endian_word((v2 >> 16U) | (v3 << 8U) | (v4 << 32U) | ((v5 & 0xffU) << 56U), output, offset + 8U);
    store_little_endian_word((v5 >> 8U) | (v6 << 16U) | (v7 << 40U), output, offset + 16U);
}

template <unsigned Bits, bool Checked = true>
class BitWriter {
    static_assert(Bits >= min_bit_width && Bits <= max_bit_width);

public:
    explicit BitWriter(const std::span<u8> output) noexcept : output_(output) {}

    bool push(const RawPackedValue input) noexcept {
        const u64 value              = static_cast<u64>(input & bit_mask<Bits>());
        const unsigned combined_bits = held_bits_ + Bits;
        if (combined_bits < 64U) {
            word_ |= value << held_bits_;
            held_bits_ = combined_bits;
            return true;
        }

        if (combined_bits == 64U) {
            word_ |= value << held_bits_;
            if (!emit_word()) {
                return false;
            }
            word_      = 0;
            held_bits_ = 0;
            return true;
        }

        const unsigned low_bits = 64U - held_bits_;
        word_ |= (value & low_mask(low_bits)) << held_bits_;
        if (!emit_word()) {
            return false;
        }
        word_      = value >> low_bits;
        held_bits_ = Bits - low_bits;
        return true;
    }

    bool finish() noexcept {
        const usize tail_bytes = (held_bits_ + 7U) / 8U;
        if constexpr (Checked) {
            if (written_ + tail_bytes > output_.size()) {
                return false;
            }
        }
        for (usize index = 0; index < tail_bytes; ++index) {
            output_[written_ + index] = static_cast<u8>(word_ >> (index * 8U));
        }
        written_ += tail_bytes;
        std::fill(output_.begin() + static_cast<std::ptrdiff_t>(written_), output_.end(), u8{0});
        return true;
    }

private:
    bool emit_word() noexcept {
        if constexpr (Checked) {
            if (written_ + sizeof(u64) > output_.size()) {
                return false;
            }
        }
        store_little_endian_word(word_, output_, written_);
        written_ += sizeof(u64);
        return true;
    }

    std::span<u8> output_;
    usize written_      = 0;
    u64 word_           = 0;
    unsigned held_bits_ = 0;
};

template <unsigned Bits, bool Checked = true>
class BitReader {
    static_assert(Bits >= min_bit_width && Bits <= max_bit_width);

public:
    explicit BitReader(const std::span<const u8> input) noexcept : input_(input) {}

    bool read(RawPackedValue& value) noexcept {
        if (available_bits_ < Bits) {
            const unsigned carried_bits = available_bits_;
            const u64 carried           = word_ & low_mask(carried_bits);
            if (!load_word()) {
                return false;
            }
            const unsigned needed = Bits - carried_bits;
            if constexpr (Checked) {
                if (available_bits_ < needed) {
                    return false;
                }
            }
            const u64 high = word_ & low_mask(needed);
            value          = static_cast<RawPackedValue>(carried | (high << carried_bits));
            word_ >>= needed;
            available_bits_ -= needed;
            return true;
        }

        value = static_cast<RawPackedValue>(word_ & bit_mask<Bits>());
        word_ >>= Bits;
        available_bits_ -= Bits;
        return true;
    }

private:
    bool load_word() noexcept {
        if constexpr (Checked) {
            if (byte_offset_ >= input_.size()) {
                return false;
            }
        }
        const usize byte_count = std::min<usize>(input_.size() - byte_offset_, sizeof(u64));
        word_                  = load_little_endian_word(input_, byte_offset_);
        byte_offset_ += byte_count;
        available_bits_ = static_cast<unsigned>(byte_count * 8U);
        return true;
    }

    std::span<const u8> input_;
    usize byte_offset_       = 0;
    u64 word_                = 0;
    unsigned available_bits_ = 0;
};

template <unsigned Bits, typename FloatT>
    requires((Bits >= min_bit_width && Bits <= max_bit_width) && std::is_floating_point_v<FloatT>)
void quantize_unchecked(const std::span<const FloatT> input, const FloatT inverse_scale,
                        const std::span<SignedQuantizedValue> output) noexcept {
    for (usize index = 0; index < input.size(); ++index) {
        output[index] = quantize_scalar<Bits>(input[index], inverse_scale);
    }
}

template <unsigned Bits, typename FloatT>
    requires((Bits >= min_bit_width && Bits <= max_bit_width) && std::is_floating_point_v<FloatT>)
pernix_status quantize(const std::span<const FloatT> input, const FloatT inverse_scale,
                       const std::span<SignedQuantizedValue> output) noexcept {
    if (!is_valid_scale(inverse_scale) || output.size() < input.size()) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }
    quantize_unchecked<Bits>(input, inverse_scale, output);
    return PERNIX_STATUS_OK;
}

template <unsigned Bits, typename IntegerT, typename FloatT>
    requires((Bits >= min_bit_width && Bits <= max_bit_width) && std::is_integral_v<IntegerT> && std::is_floating_point_v<FloatT>)
void dequantize_unchecked(const std::span<const IntegerT> input, const FloatT scale, const std::span<FloatT> output) noexcept {
    for (usize index = 0; index < input.size(); ++index) {
        output[index] = dequantize_scalar(input[index], scale);
    }
}

template <unsigned Bits, typename IntegerT, typename FloatT>
    requires((Bits >= min_bit_width && Bits <= max_bit_width) && std::is_integral_v<IntegerT> && std::is_floating_point_v<FloatT>)
pernix_status dequantize(const std::span<const IntegerT> input, const FloatT scale, const std::span<FloatT> output) noexcept {
    if (!is_valid_scale(scale) || output.size() < input.size()) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }
    dequantize_unchecked<Bits>(input, scale, output);
    return PERNIX_STATUS_OK;
}

template <unsigned Bits, typename IntegerT>
    requires((Bits >= min_bit_width && Bits <= max_bit_width) &&
             (std::is_same_v<IntegerT, SignedQuantizedValue> || std::is_same_v<IntegerT, RawPackedValue>))
bool pack_values(const std::span<const IntegerT> input, const std::span<u8> output) noexcept {
    BitWriter<Bits> writer(output);
    for (const IntegerT item : input) {
        if (!writer.push(static_cast<RawPackedValue>(item))) {
            return false;
        }
    }
    return writer.finish();
}

template <unsigned Bits, typename IntegerT>
    requires((Bits >= min_bit_width && Bits <= max_bit_width) &&
             (std::is_same_v<IntegerT, SignedQuantizedValue> || std::is_same_v<IntegerT, RawPackedValue>))
void pack_values_unchecked(const std::span<const IntegerT> input, const std::span<u8> output) noexcept {
    if constexpr (Bits == 4) {
        for (usize index = 0; index < input.size(); index += 2U) {
            const u32 first  = static_cast<RawPackedValue>(input[index]) & bit_mask<Bits>();
            const u32 second = static_cast<RawPackedValue>(input[index + 1U]) & bit_mask<Bits>();
            output[index / 2U] = static_cast<u8>(first | (second << Bits));
        }
    } else if constexpr (Bits == 8) {
        for (usize index = 0; index < input.size(); ++index) {
            output[index] = static_cast<u8>(static_cast<RawPackedValue>(input[index]));
        }
    } else if constexpr (Bits == 16) {
        for (usize index = 0; index < input.size(); index += 4U) {
            const u64 word = pack_four_u16(static_cast<RawPackedValue>(input[index]), static_cast<RawPackedValue>(input[index + 1U]),
                                           static_cast<RawPackedValue>(input[index + 2U]),
                                           static_cast<RawPackedValue>(input[index + 3U]));
            store_little_endian_word(word, output, (index / 4U) * sizeof(u64));
        }
    } else if constexpr (Bits == 24) {
        const usize groups = input.size() / 8U;
        for (usize group = 0; group < groups; ++group) {
            std::array<u32, 8> values{};
            for (usize item = 0; item < values.size(); ++item) {
                values[item] = static_cast<RawPackedValue>(input[group * values.size() + item]);
            }
            pack_eight_u24(values, output, group * 24U);
        }
        const usize first_tail = groups * 8U;
        BitWriter<Bits, false> writer(output.subspan(groups * 24U));
        for (usize index = first_tail; index < input.size(); ++index) {
            static_cast<void>(writer.push(static_cast<RawPackedValue>(input[index])));
        }
        static_cast<void>(writer.finish());
    } else if constexpr (Bits == 32) {
        for (usize index = 0; index < input.size(); index += 2U) {
            const u64 word = pack_two_u32(static_cast<RawPackedValue>(input[index]),
                                          static_cast<RawPackedValue>(input[index + 1U]));
            store_little_endian_word(word, output, (index / 2U) * sizeof(u64));
        }
    } else {
        BitWriter<Bits, false> writer(output);
        for (const IntegerT item : input) {
            static_cast<void>(writer.push(static_cast<RawPackedValue>(item)));
        }
        static_cast<void>(writer.finish());
    }
}

template <unsigned Bits>
bool unpack_values(const std::span<const u8> input, const std::span<RawPackedValue> output) noexcept {
    BitReader<Bits> reader(input);
    for (RawPackedValue& item : output) {
        if (!reader.read(item)) {
            return false;
        }
    }
    return true;
}

template <unsigned Bits>
void unpack_values_unchecked(const std::span<const u8> input, const std::span<RawPackedValue> output) noexcept {
    if constexpr (Bits == 4) {
        for (usize index = 0; index < output.size(); index += 2U) {
            const u8 packed = input[index / 2U];
            output[index] = static_cast<RawPackedValue>(packed & bit_mask<Bits>());
            output[index + 1U] = static_cast<RawPackedValue>(packed >> Bits);
        }
    } else if constexpr (Bits == 8) {
        for (usize index = 0; index < output.size(); ++index) {
            output[index] = input[index];
        }
    } else {
        BitReader<Bits, false> reader(input);
        for (RawPackedValue& value : output) {
            static_cast<void>(reader.read(value));
        }
    }
}

template <unsigned Bits, std::size_t BlockBytes>
    requires((Bits >= min_bit_width && Bits <= max_bit_width) && is_valid_block_size(BlockBytes))
void unpack_block_values_unchecked(const std::span<const u8> input, const std::span<RawPackedValue> output) noexcept {
    using Layout = BlockLayout<Bits, BlockBytes>;
    unpack_values_unchecked<Bits>(input.first(Layout::bytes), output.first(Layout::values));
}

template <unsigned Bits, typename FloatT>
    requires((Bits >= min_bit_width && Bits <= max_bit_width) && std::is_floating_point_v<FloatT>)
void compress_block_unchecked(const std::span<const FloatT> input, const FloatT inverse_scale, const std::span<u8> output) noexcept {
    if constexpr (Bits == 4) {
        for (usize index = 0; index < input.size(); index += 2U) {
            const RawPackedValue first = static_cast<RawPackedValue>(quantize_scalar<Bits>(input[index], inverse_scale));
            const RawPackedValue second = static_cast<RawPackedValue>(quantize_scalar<Bits>(input[index + 1U], inverse_scale));
            output[index / 2U] = static_cast<u8>((first & bit_mask<Bits>()) | ((second & bit_mask<Bits>()) << Bits));
        }
    } else if constexpr (Bits == 8) {
        for (usize index = 0; index < input.size(); ++index) {
            const auto quantized = quantize_scalar<Bits>(input[index], inverse_scale);
            output[index] = static_cast<u8>(static_cast<RawPackedValue>(quantized));
        }
    } else if constexpr (Bits == 16) {
        for (usize index = 0; index < input.size(); index += 4U) {
            const u32 first  = static_cast<RawPackedValue>(quantize_scalar<Bits>(input[index], inverse_scale));
            const u32 second = static_cast<RawPackedValue>(quantize_scalar<Bits>(input[index + 1U], inverse_scale));
            const u32 third  = static_cast<RawPackedValue>(quantize_scalar<Bits>(input[index + 2U], inverse_scale));
            const u32 fourth = static_cast<RawPackedValue>(quantize_scalar<Bits>(input[index + 3U], inverse_scale));
            store_little_endian_word(pack_four_u16(first, second, third, fourth), output, (index / 4U) * sizeof(u64));
        }
    } else if constexpr (Bits == 24) {
        const usize groups = input.size() / 8U;
        for (usize group = 0; group < groups; ++group) {
            std::array<u32, 8> values{};
            for (usize item = 0; item < values.size(); ++item) {
                values[item] = static_cast<RawPackedValue>(quantize_scalar<Bits>(input[group * values.size() + item], inverse_scale));
            }
            pack_eight_u24(values, output, group * 24U);
        }
        const usize first_tail = groups * 8U;
        BitWriter<Bits, false> writer(output.subspan(groups * 24U));
        for (usize index = first_tail; index < input.size(); ++index) {
            const auto quantized = quantize_scalar<Bits>(input[index], inverse_scale);
            static_cast<void>(writer.push(static_cast<RawPackedValue>(quantized)));
        }
        static_cast<void>(writer.finish());
    } else if constexpr (Bits == 32) {
        for (usize index = 0; index < input.size(); index += 2U) {
            const u32 first  = static_cast<RawPackedValue>(quantize_scalar<Bits>(input[index], inverse_scale));
            const u32 second = static_cast<RawPackedValue>(quantize_scalar<Bits>(input[index + 1U], inverse_scale));
            store_little_endian_word(pack_two_u32(first, second), output, (index / 2U) * sizeof(u64));
        }
    } else {
        BitWriter<Bits, false> writer(output);
        for (const FloatT value : input) {
            const auto quantized = quantize_scalar<Bits>(value, inverse_scale);
            static_cast<void>(writer.push(static_cast<RawPackedValue>(quantized)));
        }
        static_cast<void>(writer.finish());
    }
}

template <unsigned Bits, bool Signed, typename FloatT>
    requires((Bits >= min_bit_width && Bits <= max_bit_width) && std::is_floating_point_v<FloatT>)
void decompress_block_unchecked(const std::span<const u8> input, const FloatT scale, const std::span<FloatT> output) noexcept {
    if constexpr (Bits == 4) {
        for (usize index = 0; index < input.size(); ++index) {
            const RawPackedValue packed = input[index];
            const RawPackedValue first = packed & bit_mask<Bits>();
            const RawPackedValue second = packed >> Bits;
            if constexpr (Signed) {
                output[index * 2U] = dequantize_scalar(sign_extend<Bits>(first), scale);
                output[index * 2U + 1U] = dequantize_scalar(sign_extend<Bits>(second), scale);
            } else {
                output[index * 2U] = dequantize_scalar(first, scale);
                output[index * 2U + 1U] = dequantize_scalar(second, scale);
            }
        }
    } else if constexpr (Bits == 8) {
        for (usize index = 0; index < output.size(); ++index) {
            const RawPackedValue raw = input[index];
            if constexpr (Signed) {
                output[index] = dequantize_scalar(sign_extend<Bits>(raw), scale);
            } else {
                output[index] = dequantize_scalar(raw, scale);
            }
        }
    } else {
        BitReader<Bits, false> reader(input);
        for (FloatT& value : output) {
            RawPackedValue raw = 0;
            static_cast<void>(reader.read(raw));
            if constexpr (Signed) {
                value = dequantize_scalar(sign_extend<Bits>(raw), scale);
            } else {
                value = dequantize_scalar(raw, scale);
            }
        }
    }
}

template <unsigned Bits, std::size_t BlockBytes, typename IntegerT>
    requires((Bits >= min_bit_width && Bits <= max_bit_width) && is_valid_block_size(BlockBytes) &&
             (std::is_same_v<IntegerT, SignedQuantizedValue> || std::is_same_v<IntegerT, RawPackedValue>))
pernix_status pack_block(const std::span<const IntegerT> input, const std::span<u8> output) noexcept {
    using Layout = BlockLayout<Bits, BlockBytes>;
    if (input.size() < Layout::values || output.size() < Layout::bytes) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }
    pack_values_unchecked<Bits>(input.first(Layout::values), output.first(Layout::bytes));
    return PERNIX_STATUS_OK;
}

template <unsigned Bits, std::size_t BlockBytes, typename IntegerT>
    requires((Bits >= min_bit_width && Bits <= max_bit_width) && is_valid_block_size(BlockBytes) &&
             (std::is_same_v<IntegerT, SignedQuantizedValue> || std::is_same_v<IntegerT, RawPackedValue>))
void pack_block_unchecked(const std::span<const IntegerT> input, const std::span<u8> output) noexcept {
    using Layout = BlockLayout<Bits, BlockBytes>;
    pack_values_unchecked<Bits>(input.first(Layout::values), output.first(Layout::bytes));
}

template <unsigned Bits, std::size_t BlockBytes>
    requires((Bits >= min_bit_width && Bits <= max_bit_width) && is_valid_block_size(BlockBytes))
pernix_status unpack_block(const std::span<const u8> input, const std::span<RawPackedValue> output) noexcept {
    using Layout = BlockLayout<Bits, BlockBytes>;
    if (input.size() < Layout::bytes || output.size() < Layout::values) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }
    unpack_block_values_unchecked<Bits, BlockBytes>(input.first(Layout::bytes), output.first(Layout::values));
    return PERNIX_STATUS_OK;
}

template <unsigned Bits, std::size_t BlockBytes>
    requires((Bits >= min_bit_width && Bits <= max_bit_width) && is_valid_block_size(BlockBytes))
void unpack_block_unchecked(const std::span<const u8> input, const std::span<RawPackedValue> output) noexcept {
    using Layout = BlockLayout<Bits, BlockBytes>;
    unpack_block_values_unchecked<Bits, BlockBytes>(input.first(Layout::bytes), output.first(Layout::values));
}

template <unsigned Bits, std::size_t BlockBytes, typename IntegerT>
    requires((Bits >= min_bit_width && Bits <= max_bit_width) && is_valid_block_size(BlockBytes) &&
             (std::is_same_v<IntegerT, SignedQuantizedValue> || std::is_same_v<IntegerT, RawPackedValue>))
pernix_status pack_blocks(const std::span<const IntegerT> input, const std::span<u8> output, const u32 blocks) noexcept {
    using Layout = BlockLayout<Bits, BlockBytes>;
    usize required_values = 0;
    usize required_bytes  = 0;
    if (blocks == 0 || !checked_batch_sizes(static_cast<u32>(BlockBytes), static_cast<u32>(Layout::values), blocks, required_values,
                                            required_bytes) ||
        input.size() < required_values || output.size() < required_bytes) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }
    for (u32 block = 0; block < blocks; ++block) {
        const usize value_offset = static_cast<usize>(block) * Layout::values;
        const usize byte_offset  = static_cast<usize>(block) * Layout::bytes;
        pack_values_unchecked<Bits>(input.subspan(value_offset, Layout::values), output.subspan(byte_offset, Layout::bytes));
    }
    return PERNIX_STATUS_OK;
}

template <unsigned Bits, std::size_t BlockBytes, typename IntegerT>
    requires((Bits >= min_bit_width && Bits <= max_bit_width) && is_valid_block_size(BlockBytes) &&
             (std::is_same_v<IntegerT, SignedQuantizedValue> || std::is_same_v<IntegerT, RawPackedValue>))
void pack_blocks_unchecked(const std::span<const IntegerT> input, const std::span<u8> output, const u32 blocks) noexcept {
    using Layout = BlockLayout<Bits, BlockBytes>;
    for (u32 block = 0; block < blocks; ++block) {
        const usize value_offset = static_cast<usize>(block) * Layout::values;
        const usize byte_offset  = static_cast<usize>(block) * Layout::bytes;
        pack_values_unchecked<Bits>(input.subspan(value_offset, Layout::values), output.subspan(byte_offset, Layout::bytes));
    }
}

template <unsigned Bits, std::size_t BlockBytes>
    requires((Bits >= min_bit_width && Bits <= max_bit_width) && is_valid_block_size(BlockBytes))
pernix_status unpack_blocks(const std::span<const u8> input, const std::span<RawPackedValue> output, const u32 blocks) noexcept {
    using Layout = BlockLayout<Bits, BlockBytes>;
    usize required_values = 0;
    usize required_bytes  = 0;
    if (blocks == 0 || !checked_batch_sizes(static_cast<u32>(BlockBytes), static_cast<u32>(Layout::values), blocks, required_values,
                                            required_bytes) ||
        input.size() < required_bytes || output.size() < required_values) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }
    for (u32 block = 0; block < blocks; ++block) {
        const usize value_offset = static_cast<usize>(block) * Layout::values;
        const usize byte_offset  = static_cast<usize>(block) * Layout::bytes;
        unpack_block_values_unchecked<Bits, BlockBytes>(input.subspan(byte_offset, Layout::bytes),
                                                        output.subspan(value_offset, Layout::values));
    }
    return PERNIX_STATUS_OK;
}

template <unsigned Bits, std::size_t BlockBytes>
    requires((Bits >= min_bit_width && Bits <= max_bit_width) && is_valid_block_size(BlockBytes))
void unpack_blocks_unchecked(const std::span<const u8> input, const std::span<RawPackedValue> output, const u32 blocks) noexcept {
    using Layout = BlockLayout<Bits, BlockBytes>;
    for (u32 block = 0; block < blocks; ++block) {
        const usize value_offset = static_cast<usize>(block) * Layout::values;
        const usize byte_offset  = static_cast<usize>(block) * Layout::bytes;
        unpack_block_values_unchecked<Bits, BlockBytes>(input.subspan(byte_offset, Layout::bytes),
                                                        output.subspan(value_offset, Layout::values));
    }
}
}  // namespace pernix::detail::scalar

#endif  // PERNIX_DETAIL_SCALAR_CODEC_HPP
