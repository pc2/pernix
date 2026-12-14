#include <pernix/backend/sve.hpp>
#include <pernix/detail/integer_representation.hpp>

#include <arm_sve.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <type_traits>
#include <utility>

namespace pernix::internal::sve_stage {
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
        const svuint32_t contribution = svlsr_u32_x(pg, source, bit_offset);
        return svorr_u32_x(pg, accumulated, contribution);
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
                           const IntegerT* input, const u32 input_count,
                           const std::index_sequence<Terms...>) noexcept {
    svuint32_t result = svdup_n_u32(0);
    ((result = add_pack_term<Bits, static_cast<unsigned>(Terms)>(pg, first_index, bit_offset, input, input_count,
                                                                 result)), ...);
    return result;
}

template <unsigned Bits, typename IntegerT>
void pack_impl(const std::span<const IntegerT> input, const std::span<u8> output) noexcept {
    std::array<u32, kMaximumOutputWords> first_value{};
    std::array<u32, kMaximumOutputWords> bit_offset{};
    std::array<u32, kMaximumOutputWords> words{};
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
        const svbool_t pg = svwhilelt_b32_u64(static_cast<std::uint64_t>(word), count);
        const svuint32_t first = svld1_u32(pg, first_value.data() + word);
        const svuint32_t offset = svld1_u32(pg, bit_offset.data() + word);
        const svuint32_t packed = pack_word_lanes<Bits>(pg, first, offset, input.data(), static_cast<u32>(input.size()),
                                                       std::make_index_sequence<kMaximumTerm + 1U>{});
        svst1_u32(pg, words.data() + word, packed);
        const std::size_t remaining = word_count - word;
        word += remaining < lanes ? remaining : lanes;
    }

    if constexpr (std::endian::native == std::endian::little) {
        std::memcpy(output.data(), words.data(), output.size());
    } else {
        for (std::size_t word = 0; word < word_count; ++word) {
            const u32 value = words[word];
            output[word * 4U] = static_cast<u8>(value);
            output[word * 4U + 1U] = static_cast<u8>(value >> 8U);
            output[word * 4U + 2U] = static_cast<u8>(value >> 16U);
            output[word * 4U + 3U] = static_cast<u8>(value >> 24U);
        }
    }
}
}  // namespace

template <unsigned Bits, typename IntegerT>
void pack_unchecked(const std::span<const IntegerT> input, const std::span<u8> output) noexcept {
    pack_impl<Bits>(input, output);
}

#define PERNIX_SVE_INSTANTIATE_PACK(BITS)                                                                                  \
    template void pack_unchecked<BITS, detail::SignedQuantizedValue>(                                                      \
        std::span<const detail::SignedQuantizedValue>, std::span<u8>) noexcept;                                            \
    template void pack_unchecked<BITS, detail::RawPackedValue>(std::span<const detail::RawPackedValue>, std::span<u8>) noexcept

PERNIX_SVE_INSTANTIATE_PACK(1);
PERNIX_SVE_INSTANTIATE_PACK(2);
PERNIX_SVE_INSTANTIATE_PACK(3);
PERNIX_SVE_INSTANTIATE_PACK(4);
PERNIX_SVE_INSTANTIATE_PACK(5);
PERNIX_SVE_INSTANTIATE_PACK(6);
PERNIX_SVE_INSTANTIATE_PACK(7);
PERNIX_SVE_INSTANTIATE_PACK(8);
PERNIX_SVE_INSTANTIATE_PACK(9);
PERNIX_SVE_INSTANTIATE_PACK(10);
PERNIX_SVE_INSTANTIATE_PACK(11);
PERNIX_SVE_INSTANTIATE_PACK(12);
PERNIX_SVE_INSTANTIATE_PACK(13);
PERNIX_SVE_INSTANTIATE_PACK(14);
PERNIX_SVE_INSTANTIATE_PACK(15);
PERNIX_SVE_INSTANTIATE_PACK(16);
PERNIX_SVE_INSTANTIATE_PACK(17);
PERNIX_SVE_INSTANTIATE_PACK(18);
PERNIX_SVE_INSTANTIATE_PACK(19);
PERNIX_SVE_INSTANTIATE_PACK(20);
PERNIX_SVE_INSTANTIATE_PACK(21);
PERNIX_SVE_INSTANTIATE_PACK(22);
PERNIX_SVE_INSTANTIATE_PACK(23);
PERNIX_SVE_INSTANTIATE_PACK(24);
PERNIX_SVE_INSTANTIATE_PACK(25);
PERNIX_SVE_INSTANTIATE_PACK(26);
PERNIX_SVE_INSTANTIATE_PACK(27);
PERNIX_SVE_INSTANTIATE_PACK(28);
PERNIX_SVE_INSTANTIATE_PACK(29);
PERNIX_SVE_INSTANTIATE_PACK(30);
PERNIX_SVE_INSTANTIATE_PACK(31);
PERNIX_SVE_INSTANTIATE_PACK(32);
#undef PERNIX_SVE_INSTANTIATE_PACK
}  // namespace pernix::internal::sve_stage
