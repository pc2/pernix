#include <pernix/backend/avx2.hpp>
#include <pernix/detail/integer_representation.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <span>

namespace pernix::internal::avx2_stage {
namespace {
template <unsigned Bits, bool High>
consteval std::array<int, 8> word_indices() {
    std::array<int, 8> result{};
    for (unsigned lane = 0; lane < result.size(); ++lane) {
        const unsigned bit_start = lane * Bits;
        const unsigned word      = bit_start / 32U;
        result[lane]             = static_cast<int>(word + (High ? 1U : 0U));
    }
    return result;
}

template <unsigned Bits, bool Left>
consteval std::array<int, 8> shift_counts() {
    std::array<int, 8> result{};
    for (unsigned lane = 0; lane < result.size(); ++lane) {
        const unsigned offset = (lane * Bits) % 32U;
        result[lane]          = static_cast<int>(Left ? (32U - offset) : offset);
    }
    return result;
}

inline __m256i constant_vector(const std::array<int, 8>& values) noexcept {
    return _mm256_setr_epi32(values[0], values[1], values[2], values[3], values[4], values[5], values[6], values[7]);
}

__m256i load_packed_group(const std::span<const u8> input, const std::size_t byte_offset) noexcept {
    __m256i packed;
    if (input.size() - byte_offset >= sizeof(packed)) {
        std::memcpy(&packed, input.data() + byte_offset, sizeof(packed));
    } else {
        alignas(32) std::array<u8, 32> bytes{};
        std::memcpy(bytes.data(), input.data() + byte_offset, input.size() - byte_offset < 32U ? input.size() - byte_offset : 32U);
        std::memcpy(&packed, bytes.data(), sizeof(packed));
    }
    return packed;
}

template <unsigned Bits>
void unpack_group_generic(const __m256i packed, detail::RawPackedValue* output) noexcept {
    constexpr auto low_indices  = word_indices<Bits, false>();
    constexpr auto high_indices = word_indices<Bits, true>();
    constexpr auto right_counts = shift_counts<Bits, false>();
    constexpr auto left_counts  = shift_counts<Bits, true>();
    const __m256i low_words     = _mm256_permutevar8x32_epi32(packed, constant_vector(low_indices));
    const __m256i high_words    = _mm256_permutevar8x32_epi32(packed, constant_vector(high_indices));
    const __m256i low           = _mm256_srlv_epi32(low_words, constant_vector(right_counts));
    const __m256i high          = _mm256_sllv_epi32(high_words, constant_vector(left_counts));
    const __m256i values = _mm256_and_si256(_mm256_or_si256(low, high), _mm256_set1_epi32(static_cast<i32>(detail::bit_mask<Bits>())));
    std::memcpy(output, &values, sizeof(values));
}

template <unsigned Bits>
void unpack_group(const std::span<const u8> input, const std::size_t byte_offset, detail::RawPackedValue* output) noexcept {
    if constexpr (Bits == 8U) {
        __m128i bytes = _mm_setzero_si128();
        std::memcpy(&bytes, input.data() + byte_offset, 8U);
        const __m256i values = _mm256_cvtepu8_epi32(bytes);
        std::memcpy(output, &values, sizeof(values));
    } else if constexpr (Bits == 16U) {
        __m128i words;
        std::memcpy(&words, input.data() + byte_offset, 16U);
        const __m256i values = _mm256_cvtepu16_epi32(words);
        std::memcpy(output, &values, sizeof(values));
    } else if constexpr (Bits == 24U) {
        const __m128i shuffle = _mm_setr_epi8(0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1);
        __m128i first         = _mm_setzero_si128();
        __m128i second        = _mm_setzero_si128();
        std::memcpy(&first, input.data() + byte_offset, 12U);
        std::memcpy(&second, input.data() + byte_offset + 12U, 12U);
        first          = _mm_shuffle_epi8(first, shuffle);
        second         = _mm_shuffle_epi8(second, shuffle);
        __m256i values = _mm256_castsi128_si256(first);
        values         = _mm256_inserti128_si256(values, second, 1);
        std::memcpy(output, &values, sizeof(values));
    } else if constexpr (Bits == 32U) {
        std::memcpy(output, input.data() + byte_offset, 32U);
    } else {
        unpack_group_generic<Bits>(load_packed_group(input, byte_offset), output);
    }
}

template <unsigned Bits>
void unpack_impl(const std::span<const u8> input, const std::span<detail::RawPackedValue> output) noexcept {
    static_assert(Bits >= 1U && Bits <= 32U);
    const std::size_t groups = output.size() / 8U;
    for (std::size_t group = 0; group < groups; ++group) {
        unpack_group<Bits>(input, group * Bits, output.data() + group * 8U);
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
}  // namespace pernix::internal::avx2_stage
