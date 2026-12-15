#include <pernix/backend/sve2.hpp>
#include <pernix/detail/integer_representation.hpp>

#include <arm_sve.h>

#include <array>
#include <cstddef>
#include <span>
#include <type_traits>
#include <utility>

namespace pernix::internal::sve2_stage {
namespace {
inline constexpr std::size_t kMaximumBlockBytes = 1024;
inline constexpr std::size_t kMaximumOutputWords = kMaximumBlockBytes / sizeof(u32);

template <unsigned Bits, unsigned Term, typename IntegerT>
svuint32_t add_pack_term(const svbool_t pg, const svuint32_t first_index, const svuint32_t bit_offset,
                         const IntegerT* input, const u32 input_count, const svuint32_t accumulated) noexcept {
    const svuint32_t source_index = svadd_n_u32_x(pg, first_index, Term);
    const svbool_t valid_source = svcmplt_n_u32(pg, source_index, input_count);
    svuint32_t source;
    if constexpr (std::is_same_v<IntegerT, detail::SignedQuantizedValue>) {
        source = svreinterpret_u32_s32(svld1_gather_u32index_s32(valid_source, input, source_index));
    } else {
        source = svld1_gather_u32index_u32(valid_source, input, source_index);
    }
    source = svsel_u32(valid_source, source, svdup_n_u32(0));
    source = svand_n_u32_x(pg, source, detail::bit_mask<Bits>());

    if constexpr (Term == 0) {
        return svorr_u32_x(pg, accumulated, svlsr_u32_x(pg, source, bit_offset));
    } else {
        constexpr u32 kBitStart = Term * Bits;
        const svuint32_t shift = svsub_u32_x(pg, svdup_n_u32(kBitStart), bit_offset);
        const svbool_t contributes = svcmplt_n_u32(pg, shift, 32U);
        const svuint32_t safe_shift = svsel_u32(contributes, shift, svdup_n_u32(0));
        svuint32_t contribution = svlsl_u32_x(pg, source, safe_shift);
        contribution = svsel_u32(contributes, contribution, svdup_n_u32(0));
        return svorr_u32_x(pg, accumulated, contribution);
    }
}

template <unsigned Bits, typename IntegerT, std::size_t... Terms>
svuint32_t pack_word_lanes(const svbool_t pg, const svuint32_t first_index, const svuint32_t bit_offset,
                           const IntegerT* input, const u32 input_count, const std::index_sequence<Terms...>) noexcept {
    svuint32_t result = svdup_n_u32(0);
    ((result = add_pack_term<Bits, static_cast<unsigned>(Terms)>(pg, first_index, bit_offset, input, input_count, result)), ...);
    return result;
}

svuint8_t narrow_exact_byte(const svuint32_t values) noexcept {
    const svuint16_t even_halfwords = svqxtnb_u32(values);
    const svuint16_t compact_halfwords = svuzp1_u16(even_halfwords, even_halfwords);
    const svuint8_t even_bytes = svqxtnb_u16(compact_halfwords);
    return svuzp1_u8(even_bytes, even_bytes);
}

template <unsigned Bits, typename IntegerT>
void pack_impl(const std::span<const IntegerT> input, const std::span<u8> output) noexcept {
    std::array<u32, kMaximumOutputWords> first_value{};
    std::array<u32, kMaximumOutputWords> bit_offset{};
    const std::size_t word_count = output.size() / sizeof(u32);
    for (std::size_t word = 0; word < word_count; ++word) {
        const std::size_t bit_position = word * 32U;
        first_value[word] = static_cast<u32>(bit_position / Bits);
        bit_offset[word] = static_cast<u32>(bit_position % Bits);
    }

    const auto count = static_cast<std::uint64_t>(word_count);
    const std::size_t lanes = svcntw();
    constexpr unsigned kMaximumTerm = (Bits + 30U) / Bits;
    for (std::size_t word = 0; word < word_count;) {
        const svbool_t pg_words = svwhilelt_b32_u64(static_cast<std::uint64_t>(word), count);
        const svuint32_t first = svld1_u32(pg_words, first_value.data() + word);
        const svuint32_t offset = svld1_u32(pg_words, bit_offset.data() + word);
        const svuint32_t packed = pack_word_lanes<Bits>(pg_words, first, offset, input.data(), static_cast<u32>(input.size()),
                                                        std::make_index_sequence<kMaximumTerm + 1U>{});

        const svuint32_t byte0 = svand_n_u32_x(pg_words, packed, 0xffU);
        const svuint32_t byte1 = svand_n_u32_x(pg_words, svlsr_n_u32_x(pg_words, packed, 8U), 0xffU);
        const svuint32_t byte2 = svand_n_u32_x(pg_words, svlsr_n_u32_x(pg_words, packed, 16U), 0xffU);
        const svuint32_t byte3 = svand_n_u32_x(pg_words, svlsr_n_u32_x(pg_words, packed, 24U), 0xffU);
        const svuint8x4_t packed_bytes = svcreate4_u8(narrow_exact_byte(byte0), narrow_exact_byte(byte1),
                                                      narrow_exact_byte(byte2), narrow_exact_byte(byte3));
        const std::size_t remaining = word_count - word;
        const std::size_t active_words = remaining < lanes ? remaining : lanes;
        const svbool_t pg_store = svwhilelt_b8_u64(0, static_cast<std::uint64_t>(active_words));
        svst4_u8(pg_store, output.data() + word * sizeof(u32), packed_bytes);
        word += active_words;
    }
}
}  // namespace

template <unsigned Bits, typename IntegerT>
void pack_unchecked(const std::span<const IntegerT> input, const std::span<u8> output) noexcept {
    pack_impl<Bits>(input, output);
}

usize current_vector_bytes() noexcept {
    return svcntb();
}

#define PERNIX_SVE2_INSTANTIATE_PACK(BITS)                                                                                  \
    template void pack_unchecked<BITS, detail::SignedQuantizedValue>(                                                       \
        std::span<const detail::SignedQuantizedValue>, std::span<u8>) noexcept;                                             \
    template void pack_unchecked<BITS, detail::RawPackedValue>(std::span<const detail::RawPackedValue>, std::span<u8>) noexcept

PERNIX_SVE2_INSTANTIATE_PACK(1);
PERNIX_SVE2_INSTANTIATE_PACK(2);
PERNIX_SVE2_INSTANTIATE_PACK(3);
PERNIX_SVE2_INSTANTIATE_PACK(4);
PERNIX_SVE2_INSTANTIATE_PACK(5);
PERNIX_SVE2_INSTANTIATE_PACK(6);
PERNIX_SVE2_INSTANTIATE_PACK(7);
PERNIX_SVE2_INSTANTIATE_PACK(8);
PERNIX_SVE2_INSTANTIATE_PACK(9);
PERNIX_SVE2_INSTANTIATE_PACK(10);
PERNIX_SVE2_INSTANTIATE_PACK(11);
PERNIX_SVE2_INSTANTIATE_PACK(12);
PERNIX_SVE2_INSTANTIATE_PACK(13);
PERNIX_SVE2_INSTANTIATE_PACK(14);
PERNIX_SVE2_INSTANTIATE_PACK(15);
PERNIX_SVE2_INSTANTIATE_PACK(16);
PERNIX_SVE2_INSTANTIATE_PACK(17);
PERNIX_SVE2_INSTANTIATE_PACK(18);
PERNIX_SVE2_INSTANTIATE_PACK(19);
PERNIX_SVE2_INSTANTIATE_PACK(20);
PERNIX_SVE2_INSTANTIATE_PACK(21);
PERNIX_SVE2_INSTANTIATE_PACK(22);
PERNIX_SVE2_INSTANTIATE_PACK(23);
PERNIX_SVE2_INSTANTIATE_PACK(24);
PERNIX_SVE2_INSTANTIATE_PACK(25);
PERNIX_SVE2_INSTANTIATE_PACK(26);
PERNIX_SVE2_INSTANTIATE_PACK(27);
PERNIX_SVE2_INSTANTIATE_PACK(28);
PERNIX_SVE2_INSTANTIATE_PACK(29);
PERNIX_SVE2_INSTANTIATE_PACK(30);
PERNIX_SVE2_INSTANTIATE_PACK(31);
PERNIX_SVE2_INSTANTIATE_PACK(32);
#undef PERNIX_SVE2_INSTANTIATE_PACK
}  // namespace pernix::internal::sve2_stage
