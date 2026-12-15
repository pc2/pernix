#include <pernix/backend/sve2.hpp>
#include <pernix/detail/integer_representation.hpp>

#include <arm_sve.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

namespace pernix::internal::sve2_stage {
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
        const std::size_t first_word = (value * Bits) / 32U;
        const std::size_t first_count = word_count - first_word < lanes ? word_count - first_word : lanes;
        const svbool_t pg_first = svwhilelt_b32_u64(0, static_cast<std::uint64_t>(first_count));
        const svuint32_t first = svld1_u32(pg_first, words.data() + first_word);

        const std::size_t second_word = first_word + lanes;
        svuint32_t second = svdup_n_u32(0);
        if (second_word < word_count) {
            const std::size_t second_count = word_count - second_word < lanes ? word_count - second_word : lanes;
            const svbool_t pg_second = svwhilelt_b32_u64(0, static_cast<std::uint64_t>(second_count));
            second = svld1_u32(pg_second, words.data() + second_word);
        }
        const svuint32x2_t source_words = svcreate2_u32(first, second);

        const svbool_t pg = svwhilelt_b32_u64(static_cast<std::uint64_t>(value), value_count);
        const svuint32_t indices = svindex_u32(static_cast<u32>(value), 1U);
        const svuint32_t bit_position = svmul_n_u32_x(pg, indices, Bits);
        const svuint32_t word_index = svlsr_n_u32_x(pg, bit_position, 5U);
        const svuint32_t relative_word = svsub_n_u32_x(pg, word_index, static_cast<u32>(first_word));
        const svuint32_t shift = svand_n_u32_x(pg, bit_position, 31U);
        const svuint32_t low_word = svtbl2_u32(source_words, relative_word);
        const svuint32_t low = svlsr_u32_x(pg, low_word, shift);

        const svbool_t crosses_word = svcmpgt_n_u32(pg, shift, 32U - Bits);
        const svuint32_t high_index = svadd_n_u32_x(pg, relative_word, 1U);
        const svuint32_t high_word = svtbl2_u32(source_words, high_index);
        const svuint32_t left_shift = svsub_u32_x(pg, svdup_n_u32(32U), shift);
        const svuint32_t safe_left_shift = svsel_u32(crosses_word, left_shift, svdup_n_u32(0));
        svuint32_t high = svlsl_u32_x(pg, high_word, safe_left_shift);
        high = svsel_u32(crosses_word, high, svdup_n_u32(0));
        const svuint32_t unpacked = svand_n_u32_x(pg, svorr_u32_x(pg, low, high), detail::bit_mask<Bits>());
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

#define PERNIX_SVE2_INSTANTIATE_UNPACK(BITS) \
    template void unpack_unchecked<BITS>(std::span<const u8>, std::span<detail::RawPackedValue>) noexcept

PERNIX_SVE2_INSTANTIATE_UNPACK(1);
PERNIX_SVE2_INSTANTIATE_UNPACK(2);
PERNIX_SVE2_INSTANTIATE_UNPACK(3);
PERNIX_SVE2_INSTANTIATE_UNPACK(4);
PERNIX_SVE2_INSTANTIATE_UNPACK(5);
PERNIX_SVE2_INSTANTIATE_UNPACK(6);
PERNIX_SVE2_INSTANTIATE_UNPACK(7);
PERNIX_SVE2_INSTANTIATE_UNPACK(8);
PERNIX_SVE2_INSTANTIATE_UNPACK(9);
PERNIX_SVE2_INSTANTIATE_UNPACK(10);
PERNIX_SVE2_INSTANTIATE_UNPACK(11);
PERNIX_SVE2_INSTANTIATE_UNPACK(12);
PERNIX_SVE2_INSTANTIATE_UNPACK(13);
PERNIX_SVE2_INSTANTIATE_UNPACK(14);
PERNIX_SVE2_INSTANTIATE_UNPACK(15);
PERNIX_SVE2_INSTANTIATE_UNPACK(16);
PERNIX_SVE2_INSTANTIATE_UNPACK(17);
PERNIX_SVE2_INSTANTIATE_UNPACK(18);
PERNIX_SVE2_INSTANTIATE_UNPACK(19);
PERNIX_SVE2_INSTANTIATE_UNPACK(20);
PERNIX_SVE2_INSTANTIATE_UNPACK(21);
PERNIX_SVE2_INSTANTIATE_UNPACK(22);
PERNIX_SVE2_INSTANTIATE_UNPACK(23);
PERNIX_SVE2_INSTANTIATE_UNPACK(24);
PERNIX_SVE2_INSTANTIATE_UNPACK(25);
PERNIX_SVE2_INSTANTIATE_UNPACK(26);
PERNIX_SVE2_INSTANTIATE_UNPACK(27);
PERNIX_SVE2_INSTANTIATE_UNPACK(28);
PERNIX_SVE2_INSTANTIATE_UNPACK(29);
PERNIX_SVE2_INSTANTIATE_UNPACK(30);
PERNIX_SVE2_INSTANTIATE_UNPACK(31);
PERNIX_SVE2_INSTANTIATE_UNPACK(32);
#undef PERNIX_SVE2_INSTANTIATE_UNPACK
}  // namespace pernix::internal::sve2_stage
