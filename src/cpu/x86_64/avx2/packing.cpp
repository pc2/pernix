#include <pernix/backend/avx2.hpp>
#include <pernix/detail/integer_representation.hpp>
#include <pernix/detail/scalar_codec.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <span>
#include <type_traits>
#include <utility>

namespace pernix::internal::avx2_stage {
namespace {
template <unsigned Bits, unsigned Word, bool Left>
consteval std::array<int, 8> shift_counts() {
    std::array<int, 8> result{};
    constexpr unsigned word_start = Word * 32U;
    for (unsigned lane = 0; lane < result.size(); ++lane) {
        constexpr unsigned kWordBits = 32U;
        const unsigned value_start   = lane * Bits;
        if constexpr (Left) {
            result[lane] =
                value_start >= word_start && value_start < word_start + kWordBits ? static_cast<int>(value_start - word_start) : 32;
        } else {
            result[lane] = value_start < word_start && value_start + Bits > word_start ? static_cast<int>(word_start - value_start) : 32;
        }
    }
    return result;
}

template <unsigned Bits, bool High>
consteval std::array<int, 8> output_word_indices() {
    std::array<int, 8> result{};
    for (unsigned word = 0; word < result.size(); ++word) {
        const unsigned bit_start = word * 32U;
        const unsigned value = bit_start / Bits + (High ? 1U : 0U);
        result[word] = static_cast<int>(value < 8U ? value : 0U);
    }
    return result;
}

template <unsigned Bits, bool High>
consteval std::array<int, 8> output_word_shifts() {
    std::array<int, 8> result{};
    for (unsigned word = 0; word < result.size(); ++word) {
        const unsigned bit_start = word * 32U;
        const unsigned value = bit_start / Bits + (High ? 1U : 0U);
        if (value >= 8U) {
            result[word] = 32;
            continue;
        }
        const unsigned value_start = value * Bits;
        if constexpr (High) {
            result[word] = value_start > bit_start && value_start < bit_start + 32U
                               ? static_cast<int>(value_start - bit_start)
                               : 32;
        } else {
            result[word] = value_start <= bit_start && value_start + Bits > bit_start
                               ? static_cast<int>(bit_start - value_start)
                               : 32;
        }
    }
    return result;
}

template <unsigned Bits>
consteval bool has_third_output_word_source() {
    for (unsigned word = 0; word < 8U; ++word) {
        const unsigned bit_start = word * 32U;
        const unsigned value = bit_start / Bits + 2U;
        if (value < 8U && value * Bits < bit_start + 32U) return true;
    }
    return false;
}

template <unsigned Bits>
consteval std::array<int, 8> third_output_word_indices() {
    std::array<int, 8> result{};
    for (unsigned word = 0; word < result.size(); ++word) {
        const unsigned value = word * 32U / Bits + 2U;
        result[word] = static_cast<int>(value < 8U ? value : 0U);
    }
    return result;
}

template <unsigned Bits>
consteval std::array<int, 8> third_output_word_shifts() {
    std::array<int, 8> result{};
    for (unsigned word = 0; word < result.size(); ++word) {
        const unsigned bit_start = word * 32U;
        const unsigned value = bit_start / Bits + 2U;
        const unsigned value_start = value * Bits;
        result[word] = value < 8U && value_start < bit_start + 32U
                           ? static_cast<int>(value_start - bit_start)
                           : 32;
    }
    return result;
}

inline __m256i shift_vector(const std::array<int, 8>& shifts) noexcept {
    return _mm256_setr_epi32(shifts[0], shifts[1], shifts[2], shifts[3], shifts[4], shifts[5], shifts[6], shifts[7]);
}

inline u32 horizontal_sum(const __m256i values) noexcept {
    const __m256i pairs = _mm256_hadd_epi32(values, values);
    const __m256i quads = _mm256_hadd_epi32(pairs, pairs);
    const u32 lower     = static_cast<u32>(_mm_cvtsi128_si32(_mm256_castsi256_si128(quads)));
    const u32 upper     = static_cast<u32>(_mm_cvtsi128_si32(_mm256_extracti128_si256(quads, 1)));
    return lower + upper;
}

inline void store_little_word(const u32 word, u8* output, const unsigned bytes) noexcept {
    for (unsigned byte = 0; byte < bytes; ++byte) {
        output[byte] = static_cast<u8>(word >> (byte * 8U));
    }
}

template <unsigned Bits, unsigned Word>
void pack_group_generic(const __m256i values, u8* output) noexcept {
    constexpr auto left_counts     = shift_counts<Bits, Word, true>();
    constexpr auto right_counts    = shift_counts<Bits, Word, false>();
    const __m256i left             = _mm256_sllv_epi32(values, shift_vector(left_counts));
    const __m256i right            = _mm256_srlv_epi32(values, shift_vector(right_counts));
    const u32 packed               = horizontal_sum(_mm256_or_si256(left, right));
    constexpr unsigned byte_offset = Word * 4U;
    constexpr unsigned bytes       = Bits - byte_offset < 4U ? Bits - byte_offset : 4U;
    store_little_word(packed, output + byte_offset, bytes);
}

template <unsigned Bits>
void pack_group_high(const __m256i values, u8* output) noexcept {
    constexpr auto low_indices  = output_word_indices<Bits, false>();
    constexpr auto high_indices = output_word_indices<Bits, true>();
    constexpr auto low_shifts   = output_word_shifts<Bits, false>();
    constexpr auto high_shifts  = output_word_shifts<Bits, true>();
    const __m256i low_values    = _mm256_permutevar8x32_epi32(values, shift_vector(low_indices));
    const __m256i high_values   = _mm256_permutevar8x32_epi32(values, shift_vector(high_indices));
    const __m256i low           = _mm256_srlv_epi32(low_values, shift_vector(low_shifts));
    const __m256i high          = _mm256_sllv_epi32(high_values, shift_vector(high_shifts));
    __m256i packed              = _mm256_or_si256(low, high);
    if constexpr (has_third_output_word_source<Bits>()) {
        constexpr auto third_indices = third_output_word_indices<Bits>();
        constexpr auto third_shifts = third_output_word_shifts<Bits>();
        const __m256i third_values = _mm256_permutevar8x32_epi32(values, shift_vector(third_indices));
        const __m256i third = _mm256_sllv_epi32(third_values, shift_vector(third_shifts));
        packed = _mm256_or_si256(packed, third);
    }
    std::memcpy(output, &packed, Bits);
}

template <unsigned Bits>
void pack_group(const __m256i raw_values, u8* output) noexcept {
    const __m256i values = _mm256_and_si256(raw_values, _mm256_set1_epi32(static_cast<i32>(detail::bit_mask<Bits>())));
    if constexpr (Bits == 8U) {
        const __m128i words = _mm_packus_epi32(_mm256_castsi256_si128(values), _mm256_extracti128_si256(values, 1));
        const __m128i bytes = _mm_packus_epi16(words, _mm_setzero_si128());
        std::memcpy(output, &bytes, 8U);
    } else if constexpr (Bits == 16U) {
        // Biasing maps unsigned 16-bit values into the exact signed pack range;
        // adding the same bias back restores the raw bit pattern after packing.
        const __m256i biased = _mm256_sub_epi32(values, _mm256_set1_epi32(32768));
        const __m128i words  = _mm_packs_epi32(_mm256_castsi256_si128(biased), _mm256_extracti128_si256(biased, 1));
        const __m128i raw    = _mm_add_epi16(words, _mm_set1_epi16(-32768));
        std::memcpy(output, &raw, 16U);
    } else if constexpr (Bits == 24U) {
        const __m256i control = _mm256_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1, 0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13,
                                                 14, -1, -1, -1, -1);
        const __m256i packed  = _mm256_shuffle_epi8(values, control);
        alignas(32) std::array<u8, 32> lanes{};
        std::memcpy(lanes.data(), &packed, lanes.size());
        std::memcpy(output, lanes.data(), 12U);
        std::memcpy(output + 12U, lanes.data() + 16U, 12U);
    } else if constexpr (Bits == 32U) {
        std::memcpy(output, &raw_values, 32U);
    } else if constexpr (Bits >= 17U) {
        pack_group_high<Bits>(values, output);
    } else {
        [&]<unsigned... Words>(std::integer_sequence<unsigned, Words...>) {
            (pack_group_generic<Bits, Words>(values, output), ...);
        }(std::make_integer_sequence<unsigned, (Bits + 3U) / 4U>{});
    }
}

template <unsigned Bits>
void pack_impl(const void* input, const std::size_t value_count, const std::span<u8> output) noexcept {
    static_assert(Bits >= 1U && Bits <= 32U);
    std::fill(output.begin(), output.end(), u8{0});

    const auto* input_bytes  = static_cast<const u8*>(input);
    const std::size_t groups = value_count / 8U;
    for (std::size_t group = 0; group < groups; ++group) {
        __m256i values;
        std::memcpy(&values, input_bytes + group * 32U, sizeof(values));
        pack_group<Bits>(values, output.data() + group * Bits);
    }

    const std::size_t tail_values = value_count - groups * 8U;
    if (tail_values != 0U) {
        std::array<detail::RawPackedValue, 7> tail{};
        std::memcpy(tail.data(), input_bytes + groups * 32U, tail_values * sizeof(detail::RawPackedValue));
        detail::scalar::pack_values_unchecked<Bits>(std::span<const detail::RawPackedValue>(tail.data(), tail_values),
                                                    output.subspan(groups * Bits));
    }
}
}  // namespace

template <unsigned Bits, typename IntegerT>
void pack_unchecked(const std::span<const IntegerT> input, const std::span<u8> output) noexcept {
    static_assert(std::is_same_v<IntegerT, detail::SignedQuantizedValue> || std::is_same_v<IntegerT, detail::RawPackedValue>);
    pack_impl<Bits>(input.data(), input.size(), output);
}

#define PERNIX_AVX2_INSTANTIATE_PACK(BITS)                                                                          \
    template void pack_unchecked<BITS, detail::SignedQuantizedValue>(std::span<const detail::SignedQuantizedValue>, \
                                                                     std::span<u8>) noexcept;                       \
    template void pack_unchecked<BITS, detail::RawPackedValue>(std::span<const detail::RawPackedValue>, std::span<u8>) noexcept

PERNIX_AVX2_INSTANTIATE_PACK(1);
PERNIX_AVX2_INSTANTIATE_PACK(2);
PERNIX_AVX2_INSTANTIATE_PACK(3);
PERNIX_AVX2_INSTANTIATE_PACK(4);
PERNIX_AVX2_INSTANTIATE_PACK(5);
PERNIX_AVX2_INSTANTIATE_PACK(6);
PERNIX_AVX2_INSTANTIATE_PACK(7);
PERNIX_AVX2_INSTANTIATE_PACK(8);
PERNIX_AVX2_INSTANTIATE_PACK(9);
PERNIX_AVX2_INSTANTIATE_PACK(10);
PERNIX_AVX2_INSTANTIATE_PACK(11);
PERNIX_AVX2_INSTANTIATE_PACK(12);
PERNIX_AVX2_INSTANTIATE_PACK(13);
PERNIX_AVX2_INSTANTIATE_PACK(14);
PERNIX_AVX2_INSTANTIATE_PACK(15);
PERNIX_AVX2_INSTANTIATE_PACK(16);
PERNIX_AVX2_INSTANTIATE_PACK(17);
PERNIX_AVX2_INSTANTIATE_PACK(18);
PERNIX_AVX2_INSTANTIATE_PACK(19);
PERNIX_AVX2_INSTANTIATE_PACK(20);
PERNIX_AVX2_INSTANTIATE_PACK(21);
PERNIX_AVX2_INSTANTIATE_PACK(22);
PERNIX_AVX2_INSTANTIATE_PACK(23);
PERNIX_AVX2_INSTANTIATE_PACK(24);
PERNIX_AVX2_INSTANTIATE_PACK(25);
PERNIX_AVX2_INSTANTIATE_PACK(26);
PERNIX_AVX2_INSTANTIATE_PACK(27);
PERNIX_AVX2_INSTANTIATE_PACK(28);
PERNIX_AVX2_INSTANTIATE_PACK(29);
PERNIX_AVX2_INSTANTIATE_PACK(30);
PERNIX_AVX2_INSTANTIATE_PACK(31);
PERNIX_AVX2_INSTANTIATE_PACK(32);
#undef PERNIX_AVX2_INSTANTIATE_PACK
}  // namespace pernix::internal::avx2_stage
