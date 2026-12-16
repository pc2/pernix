#ifndef PERNIX_CPU_X86_64_FUSION_BIT_TAIL_HPP
#define PERNIX_CPU_X86_64_FUSION_BIT_TAIL_HPP

#include <pernix/detail/integer_representation.hpp>

#include <cstddef>
#include <span>

namespace pernix::internal::x86_fusion::bit_tail {
inline void zero_padding(const std::span<u8> output, const std::size_t written) noexcept {
    if (written >= output.size()) return;
    const std::size_t padding = output.size() - written;
    if (padding > 3U) {
        for (std::size_t byte = written; byte < output.size(); ++byte) output[byte] = u8{0};
        return;
    }
    output[written] = u8{0};
    if (padding >= 2U) output[written + 1U] = u8{0};
    if (padding >= 3U) output[written + 2U] = u8{0};
}

template <unsigned Bits, typename IntegerT>
inline void pack_signed_values(const std::span<const IntegerT> values, const std::span<u8> output) noexcept {
    u64 bit_buffer = 0;
    unsigned held_bits = 0;
    std::size_t output_index = 0;
    constexpr u64 mask = detail::bit_mask<Bits>();
    for (const IntegerT value : values) {
        bit_buffer |= (static_cast<u64>(static_cast<u32>(value)) & mask) << held_bits;
        held_bits += Bits;
        while (held_bits >= 8U) {
            output[output_index++] = static_cast<u8>(bit_buffer);
            bit_buffer >>= 8U;
            held_bits -= 8U;
        }
    }
    if (held_bits != 0U) output[output_index] = static_cast<u8>(bit_buffer);
}

template <unsigned Bits>
inline detail::RawPackedValue unpack_value(const std::span<const u8> input, const std::size_t byte_offset,
                                           const std::size_t value_index) noexcept {
    const std::size_t relative_bit_offset = value_index * Bits;
    const std::size_t relative_byte_offset = relative_bit_offset / 8U;
    const unsigned bit_shift = static_cast<unsigned>(relative_bit_offset % 8U);
    const unsigned byte_count = (bit_shift + Bits + 7U) / 8U;
    u64 bit_buffer = 0;
    for (unsigned byte = 0; byte < byte_count; ++byte) {
        bit_buffer |= static_cast<u64>(input[byte_offset + relative_byte_offset + byte]) << (byte * 8U);
    }
    return static_cast<detail::RawPackedValue>((bit_buffer >> bit_shift) & detail::bit_mask<Bits>());
}
}  // namespace pernix::internal::x86_fusion::bit_tail

#endif  // PERNIX_CPU_X86_64_FUSION_BIT_TAIL_HPP
