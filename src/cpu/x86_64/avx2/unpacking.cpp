#include <pernix/backend/avx2.hpp>
#include <pernix/detail/integer_representation.hpp>
#include "register_primitives.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <span>

namespace pernix::internal::avx2_stage {
namespace {
template <unsigned Bits>
void unpack_impl(const std::span<const u8> input, const std::span<detail::RawPackedValue> output) noexcept {
    static_assert(Bits >= 1U && Bits <= 32U);
    const std::size_t groups = output.size() / 8U;
    for (std::size_t group = 0; group < groups; ++group) {
        const __m256i values = unpack_group_register<Bits>(input, group * Bits);
        std::memcpy(output.data() + group * 8U, &values, sizeof(values));
    }

    const std::size_t tail_values = output.size() - groups * 8U;
    if (tail_values != 0U) {
        const std::size_t tail_bytes  = (tail_values * Bits + 7U) / 8U;
        const std::size_t byte_offset = groups * Bits;
        const std::size_t word_count  = (tail_bytes + 3U) / 4U;
        alignas(32) std::array<u32, 9> words{};
        std::memcpy(words.data(), input.data() + byte_offset, tail_bytes);
        for (std::size_t tail = 0; tail < tail_values; ++tail) {
            const std::size_t bit_start = tail * Bits;
            const unsigned word         = static_cast<unsigned>(bit_start / 32U);
            const unsigned shift        = static_cast<unsigned>(bit_start % 32U);
            u32 value                   = words[word] >> shift;
            if (shift != 0U && word + 1U < word_count) {
                value |= words[word + 1U] << (32U - shift);
            }
            output[groups * 8U + tail] = value & detail::bit_mask<Bits>();
        }
    }
}
}  // namespace

template <unsigned Bits>
__m256i unpack_group_register(const std::span<const u8> input, const std::size_t byte_offset) noexcept {
    return composition::unpack_avx2_register<Bits>(input, byte_offset);
}

template <unsigned Bits>
void unpack_unchecked(const std::span<const u8> input, const std::span<detail::RawPackedValue> output) noexcept {
    unpack_impl<Bits>(input, output);
}

#define PERNIX_AVX2_INSTANTIATE_UNPACK(BITS) \
    template void unpack_unchecked<BITS>(std::span<const u8>, std::span<detail::RawPackedValue>) noexcept

PERNIX_AVX2_INSTANTIATE_UNPACK(1);
PERNIX_AVX2_INSTANTIATE_UNPACK(2);
PERNIX_AVX2_INSTANTIATE_UNPACK(3);
PERNIX_AVX2_INSTANTIATE_UNPACK(4);
PERNIX_AVX2_INSTANTIATE_UNPACK(5);
PERNIX_AVX2_INSTANTIATE_UNPACK(6);
PERNIX_AVX2_INSTANTIATE_UNPACK(7);
PERNIX_AVX2_INSTANTIATE_UNPACK(8);
PERNIX_AVX2_INSTANTIATE_UNPACK(9);
PERNIX_AVX2_INSTANTIATE_UNPACK(10);
PERNIX_AVX2_INSTANTIATE_UNPACK(11);
PERNIX_AVX2_INSTANTIATE_UNPACK(12);
PERNIX_AVX2_INSTANTIATE_UNPACK(13);
PERNIX_AVX2_INSTANTIATE_UNPACK(14);
PERNIX_AVX2_INSTANTIATE_UNPACK(15);
PERNIX_AVX2_INSTANTIATE_UNPACK(16);
PERNIX_AVX2_INSTANTIATE_UNPACK(17);
PERNIX_AVX2_INSTANTIATE_UNPACK(18);
PERNIX_AVX2_INSTANTIATE_UNPACK(19);
PERNIX_AVX2_INSTANTIATE_UNPACK(20);
PERNIX_AVX2_INSTANTIATE_UNPACK(21);
PERNIX_AVX2_INSTANTIATE_UNPACK(22);
PERNIX_AVX2_INSTANTIATE_UNPACK(23);
PERNIX_AVX2_INSTANTIATE_UNPACK(24);
PERNIX_AVX2_INSTANTIATE_UNPACK(25);
PERNIX_AVX2_INSTANTIATE_UNPACK(26);
PERNIX_AVX2_INSTANTIATE_UNPACK(27);
PERNIX_AVX2_INSTANTIATE_UNPACK(28);
PERNIX_AVX2_INSTANTIATE_UNPACK(29);
PERNIX_AVX2_INSTANTIATE_UNPACK(30);
PERNIX_AVX2_INSTANTIATE_UNPACK(31);
PERNIX_AVX2_INSTANTIATE_UNPACK(32);
#undef PERNIX_AVX2_INSTANTIATE_UNPACK

#define PERNIX_AVX2_INSTANTIATE_UNPACK_GROUP(BITS) \
    template __m256i unpack_group_register<BITS>(std::span<const u8>, std::size_t) noexcept
PERNIX_AVX2_INSTANTIATE_UNPACK_GROUP(1);
PERNIX_AVX2_INSTANTIATE_UNPACK_GROUP(2);
PERNIX_AVX2_INSTANTIATE_UNPACK_GROUP(3);
PERNIX_AVX2_INSTANTIATE_UNPACK_GROUP(4);
PERNIX_AVX2_INSTANTIATE_UNPACK_GROUP(5);
PERNIX_AVX2_INSTANTIATE_UNPACK_GROUP(6);
PERNIX_AVX2_INSTANTIATE_UNPACK_GROUP(7);
PERNIX_AVX2_INSTANTIATE_UNPACK_GROUP(8);
PERNIX_AVX2_INSTANTIATE_UNPACK_GROUP(9);
PERNIX_AVX2_INSTANTIATE_UNPACK_GROUP(10);
PERNIX_AVX2_INSTANTIATE_UNPACK_GROUP(11);
PERNIX_AVX2_INSTANTIATE_UNPACK_GROUP(12);
PERNIX_AVX2_INSTANTIATE_UNPACK_GROUP(13);
PERNIX_AVX2_INSTANTIATE_UNPACK_GROUP(14);
PERNIX_AVX2_INSTANTIATE_UNPACK_GROUP(15);
PERNIX_AVX2_INSTANTIATE_UNPACK_GROUP(16);
PERNIX_AVX2_INSTANTIATE_UNPACK_GROUP(17);
PERNIX_AVX2_INSTANTIATE_UNPACK_GROUP(18);
PERNIX_AVX2_INSTANTIATE_UNPACK_GROUP(19);
PERNIX_AVX2_INSTANTIATE_UNPACK_GROUP(20);
PERNIX_AVX2_INSTANTIATE_UNPACK_GROUP(21);
PERNIX_AVX2_INSTANTIATE_UNPACK_GROUP(22);
PERNIX_AVX2_INSTANTIATE_UNPACK_GROUP(23);
PERNIX_AVX2_INSTANTIATE_UNPACK_GROUP(24);
PERNIX_AVX2_INSTANTIATE_UNPACK_GROUP(25);
PERNIX_AVX2_INSTANTIATE_UNPACK_GROUP(26);
PERNIX_AVX2_INSTANTIATE_UNPACK_GROUP(27);
PERNIX_AVX2_INSTANTIATE_UNPACK_GROUP(28);
PERNIX_AVX2_INSTANTIATE_UNPACK_GROUP(29);
PERNIX_AVX2_INSTANTIATE_UNPACK_GROUP(30);
PERNIX_AVX2_INSTANTIATE_UNPACK_GROUP(31);
PERNIX_AVX2_INSTANTIATE_UNPACK_GROUP(32);
#undef PERNIX_AVX2_INSTANTIATE_UNPACK_GROUP
}  // namespace pernix::internal::avx2_stage
