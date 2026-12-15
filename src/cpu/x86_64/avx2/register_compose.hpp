#ifndef PERNIX_CPU_X86_64_AVX2_REGISTER_COMPOSE_HPP
#define PERNIX_CPU_X86_64_AVX2_REGISTER_COMPOSE_HPP

#include <pernix/detail/integer_representation.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <span>
#include <type_traits>

namespace pernix::internal::avx2_stage::composition {
template <unsigned Bits>
inline constexpr i64 kComposeMinimum = Bits == 1U ? i64{0} : -(i64{1} << (Bits - 1U));

template <unsigned Bits>
inline constexpr i64 kComposeMaximum = Bits == 1U ? i64{1} : (i64{1} << (Bits - 1U)) - 1;

template <unsigned Bits>
inline __m256i quantize_avx2_ps_values(const __m256 values, const float inverse_scale) noexcept {
    const __m256 scaled = _mm256_mul_ps(values, _mm256_set1_ps(inverse_scale));
    const __m256 nan = _mm256_cmp_ps(scaled, scaled, _CMP_UNORD_Q);
    const __m256 clean = _mm256_blendv_ps(scaled, _mm256_setzero_ps(), nan);
    if constexpr (Bits == 32U) {
        const __m256 upper = _mm256_set1_ps(2147483648.0F);
        const __m256 lower = _mm256_set1_ps(-2147483648.0F);
        const __m256 high = _mm256_cmp_ps(clean, upper, _CMP_GE_OQ);
        const __m256 low = _mm256_cmp_ps(clean, lower, _CMP_LE_OQ);
        const __m256 exceptional = _mm256_or_ps(high, low);
        const __m256 safe = _mm256_blendv_ps(clean, _mm256_setzero_ps(), exceptional);
        __m256i rounded = _mm256_cvtps_epi32(safe);
        rounded = _mm256_blendv_epi8(rounded, _mm256_set1_epi32(std::numeric_limits<i32>::max()),
                                     _mm256_castps_si256(high));
        rounded = _mm256_blendv_epi8(rounded, _mm256_set1_epi32(std::numeric_limits<i32>::min()),
                                     _mm256_castps_si256(low));
        return rounded;
    } else {
        const __m256 lower = _mm256_set1_ps(static_cast<float>(kComposeMinimum<Bits>));
        const __m256 upper = _mm256_set1_ps(static_cast<float>(kComposeMaximum<Bits>));
        const __m256 clamped = _mm256_min_ps(_mm256_max_ps(clean, lower), upper);
        __m256i rounded = _mm256_cvtps_epi32(clamped);
        if constexpr (std::numeric_limits<float>::digits < Bits - 1U) {
            rounded = _mm256_max_epi32(rounded, _mm256_set1_epi32(static_cast<i32>(kComposeMinimum<Bits>)));
            rounded = _mm256_min_epi32(rounded, _mm256_set1_epi32(static_cast<i32>(kComposeMaximum<Bits>)));
        }
        return rounded;
    }
}

template <unsigned Bits>
inline __m128i quantize_avx2_pd_values(const __m256d values, const double inverse_scale) noexcept {
    const __m256d scaled = _mm256_mul_pd(values, _mm256_set1_pd(inverse_scale));
    const __m256d nan = _mm256_cmp_pd(scaled, scaled, _CMP_UNORD_Q);
    const __m256d clean = _mm256_blendv_pd(scaled, _mm256_setzero_pd(), nan);
    const __m256d lower = _mm256_set1_pd(static_cast<double>(kComposeMinimum<Bits>));
    const __m256d upper = _mm256_set1_pd(static_cast<double>(kComposeMaximum<Bits>));
    return _mm256_cvtpd_epi32(_mm256_min_pd(_mm256_max_pd(clean, lower), upper));
}

template <unsigned Bits>
inline __m256i quantize_avx2_ps_register(const float* input, const float inverse_scale) noexcept {
    return quantize_avx2_ps_values<Bits>(_mm256_loadu_ps(input), inverse_scale);
}

template <unsigned Bits>
inline __m128i quantize_avx2_pd_register(const double* input, const double inverse_scale) noexcept {
    return quantize_avx2_pd_values<Bits>(_mm256_loadu_pd(input), inverse_scale);
}

template <typename IntegerT>
inline __m256 dequantize_avx2_ps_register(const __m256i values, const float scale) noexcept {
    if constexpr (std::is_same_v<IntegerT, detail::SignedQuantizedValue>) {
        return _mm256_mul_ps(_mm256_cvtepi32_ps(values), _mm256_set1_ps(scale));
    } else {
        const __m256i high = _mm256_srli_epi32(values, 16);
        const __m256i low = _mm256_and_si256(values, _mm256_set1_epi32(0xffff));
        const __m256 high_float = _mm256_cvtepi32_ps(high);
        const __m256 low_float = _mm256_cvtepi32_ps(low);
        return _mm256_mul_ps(_mm256_add_ps(_mm256_mul_ps(high_float, _mm256_set1_ps(65536.0F)), low_float),
                             _mm256_set1_ps(scale));
    }
}

template <typename IntegerT>
inline __m256d dequantize_avx2_pd_register(const __m128i values, const double scale) noexcept {
    if constexpr (std::is_same_v<IntegerT, detail::SignedQuantizedValue>) {
        return _mm256_mul_pd(_mm256_cvtepi32_pd(values), _mm256_set1_pd(scale));
    } else {
        const __m128i high = _mm_srli_epi32(values, 16);
        const __m128i low = _mm_and_si128(values, _mm_set1_epi32(0xffff));
        const __m256d high_double = _mm256_cvtepi32_pd(high);
        const __m256d low_double = _mm256_cvtepi32_pd(low);
        return _mm256_mul_pd(_mm256_add_pd(_mm256_mul_pd(high_double, _mm256_set1_pd(65536.0)), low_double),
                             _mm256_set1_pd(scale));
    }
}

namespace compose_pack_detail {
template <unsigned Bits, unsigned Word, bool Left>
consteval std::array<int, 8> shift_counts() {
    std::array<int, 8> result{};
    constexpr unsigned word_start = Word * 32U;
    for (unsigned lane = 0; lane < result.size(); ++lane) {
        const unsigned value_start = lane * Bits;
        if constexpr (Left) {
            result[lane] = value_start >= word_start && value_start < word_start + 32U
                               ? static_cast<int>(value_start - word_start) : 32;
        } else {
            result[lane] = value_start < word_start && value_start + Bits > word_start
                               ? static_cast<int>(word_start - value_start) : 32;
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
                               ? static_cast<int>(value_start - bit_start) : 32;
        } else {
            result[word] = value_start <= bit_start && value_start + Bits > bit_start
                               ? static_cast<int>(bit_start - value_start) : 32;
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
                           ? static_cast<int>(value_start - bit_start) : 32;
    }
    return result;
}

inline __m256i shift_vector(const std::array<int, 8>& shifts) noexcept {
    return _mm256_setr_epi32(shifts[0], shifts[1], shifts[2], shifts[3], shifts[4], shifts[5], shifts[6], shifts[7]);
}

inline u32 horizontal_sum(const __m256i values) noexcept {
    const __m256i pairs = _mm256_hadd_epi32(values, values);
    const __m256i quads = _mm256_hadd_epi32(pairs, pairs);
    const u32 lower = static_cast<u32>(_mm_cvtsi128_si32(_mm256_castsi256_si128(quads)));
    const u32 upper = static_cast<u32>(_mm_cvtsi128_si32(_mm256_extracti128_si256(quads, 1)));
    return lower + upper;
}

inline void store_little_word(const u32 word, u8* output, const unsigned bytes) noexcept {
    for (unsigned byte = 0; byte < bytes; ++byte) output[byte] = static_cast<u8>(word >> (byte * 8U));
}

template <unsigned Bits, unsigned Word>
inline void pack_group_generic(const __m256i values, u8* output) noexcept {
    constexpr auto left_counts = shift_counts<Bits, Word, true>();
    constexpr auto right_counts = shift_counts<Bits, Word, false>();
    const __m256i left = _mm256_sllv_epi32(values, shift_vector(left_counts));
    const __m256i right = _mm256_srlv_epi32(values, shift_vector(right_counts));
    const u32 packed = horizontal_sum(_mm256_or_si256(left, right));
    constexpr unsigned byte_offset = Word * 4U;
    constexpr unsigned bytes = Bits - byte_offset < 4U ? Bits - byte_offset : 4U;
    store_little_word(packed, output + byte_offset, bytes);
}

template <unsigned Bits>
inline void pack_group_high(const __m256i values, u8* output) noexcept {
    constexpr auto low_indices = output_word_indices<Bits, false>();
    constexpr auto high_indices = output_word_indices<Bits, true>();
    constexpr auto low_shifts = output_word_shifts<Bits, false>();
    constexpr auto high_shifts = output_word_shifts<Bits, true>();
    const __m256i low_values = _mm256_permutevar8x32_epi32(values, shift_vector(low_indices));
    const __m256i high_values = _mm256_permutevar8x32_epi32(values, shift_vector(high_indices));
    const __m256i low = _mm256_srlv_epi32(low_values, shift_vector(low_shifts));
    const __m256i high = _mm256_sllv_epi32(high_values, shift_vector(high_shifts));
    __m256i packed = _mm256_or_si256(low, high);
    if constexpr (has_third_output_word_source<Bits>()) {
        constexpr auto third_indices = third_output_word_indices<Bits>();
        constexpr auto third_shifts = third_output_word_shifts<Bits>();
        const __m256i third_values = _mm256_permutevar8x32_epi32(values, shift_vector(third_indices));
        packed = _mm256_or_si256(packed, _mm256_sllv_epi32(third_values, shift_vector(third_shifts)));
    }
    std::memcpy(output, &packed, Bits);
}

template <unsigned Bits>
inline void pack_group(const __m256i raw_values, u8* output) noexcept {
    const __m256i values = _mm256_and_si256(raw_values, _mm256_set1_epi32(static_cast<i32>(detail::bit_mask<Bits>())));
    if constexpr (Bits == 8U) {
        const __m128i words = _mm_packus_epi32(_mm256_castsi256_si128(values), _mm256_extracti128_si256(values, 1));
        const __m128i bytes = _mm_packus_epi16(words, _mm_setzero_si128());
        std::memcpy(output, &bytes, 8U);
    } else if constexpr (Bits == 16U) {
        const __m256i biased = _mm256_sub_epi32(values, _mm256_set1_epi32(32768));
        const __m128i words = _mm_packs_epi32(_mm256_castsi256_si128(biased), _mm256_extracti128_si256(biased, 1));
        const __m128i raw = _mm_add_epi16(words, _mm_set1_epi16(-32768));
        std::memcpy(output, &raw, 16U);
    } else if constexpr (Bits == 24U) {
        const __m256i control = _mm256_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1,
                                                  0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);
        const __m256i packed = _mm256_shuffle_epi8(values, control);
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
}  // namespace compose_pack_detail

template <unsigned Bits>
inline void pack_avx2_register(const __m256i values, u8* output) noexcept {
    compose_pack_detail::pack_group<Bits>(values, output);
}

namespace compose_unpack_detail {
template <unsigned Bits, bool High>
consteval std::array<int, 8> word_indices() {
    std::array<int, 8> result{};
    for (unsigned lane = 0; lane < result.size(); ++lane) {
        const unsigned bit_start = lane * Bits;
        result[lane] = static_cast<int>(bit_start / 32U + (High ? 1U : 0U));
    }
    return result;
}

template <unsigned Bits, bool Left>
consteval std::array<int, 8> shift_counts() {
    std::array<int, 8> result{};
    for (unsigned lane = 0; lane < result.size(); ++lane) {
        const unsigned offset = (lane * Bits) % 32U;
        result[lane] = static_cast<int>(Left ? 32U - offset : offset);
    }
    return result;
}

inline __m256i constant_vector(const std::array<int, 8>& values) noexcept {
    return _mm256_setr_epi32(values[0], values[1], values[2], values[3], values[4], values[5], values[6], values[7]);
}

inline __m256i load_packed_group(const std::span<const u8> input, const std::size_t byte_offset) noexcept {
    __m256i packed;
    if (input.size() - byte_offset >= sizeof(packed)) {
        std::memcpy(&packed, input.data() + byte_offset, sizeof(packed));
    } else {
        alignas(32) std::array<u8, 32> bytes{};
        const std::size_t bytes_remaining = input.size() - byte_offset;
        std::memcpy(bytes.data(), input.data() + byte_offset, bytes_remaining < 32U ? bytes_remaining : 32U);
        std::memcpy(&packed, bytes.data(), sizeof(packed));
    }
    return packed;
}

template <unsigned Bits>
inline __m256i unpack_group_generic(const __m256i packed) noexcept {
    constexpr auto low_indices = word_indices<Bits, false>();
    constexpr auto high_indices = word_indices<Bits, true>();
    constexpr auto right_counts = shift_counts<Bits, false>();
    constexpr auto left_counts = shift_counts<Bits, true>();
    const __m256i low_words = _mm256_permutevar8x32_epi32(packed, constant_vector(low_indices));
    const __m256i high_words = _mm256_permutevar8x32_epi32(packed, constant_vector(high_indices));
    const __m256i low = _mm256_srlv_epi32(low_words, constant_vector(right_counts));
    const __m256i high = _mm256_sllv_epi32(high_words, constant_vector(left_counts));
    return _mm256_and_si256(_mm256_or_si256(low, high), _mm256_set1_epi32(static_cast<i32>(detail::bit_mask<Bits>())));
}

template <unsigned Bits>
inline __m256i unpack_group(const std::span<const u8> input, const std::size_t byte_offset) noexcept {
    if constexpr (Bits == 8U) {
        __m128i bytes = _mm_setzero_si128();
        std::memcpy(&bytes, input.data() + byte_offset, 8U);
        return _mm256_cvtepu8_epi32(bytes);
    } else if constexpr (Bits == 16U) {
        __m128i words;
        std::memcpy(&words, input.data() + byte_offset, 16U);
        return _mm256_cvtepu16_epi32(words);
    } else if constexpr (Bits == 24U) {
        const __m128i shuffle = _mm_setr_epi8(0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1);
        __m128i first = _mm_setzero_si128();
        __m128i second = _mm_setzero_si128();
        std::memcpy(&first, input.data() + byte_offset, 12U);
        std::memcpy(&second, input.data() + byte_offset + 12U, 12U);
        first = _mm_shuffle_epi8(first, shuffle);
        second = _mm_shuffle_epi8(second, shuffle);
        __m256i values = _mm256_castsi128_si256(first);
        return _mm256_inserti128_si256(values, second, 1);
    } else if constexpr (Bits == 32U) {
        __m256i values;
        std::memcpy(&values, input.data() + byte_offset, sizeof(values));
        return values;
    } else {
        return unpack_group_generic<Bits>(load_packed_group(input, byte_offset));
    }
}
}  // namespace compose_unpack_detail

template <unsigned Bits>
inline __m256i unpack_avx2_register(const std::span<const u8> input, const std::size_t byte_offset) noexcept {
    return compose_unpack_detail::unpack_group<Bits>(input, byte_offset);
}
}  // namespace pernix::internal::avx2_stage::composition

#endif  // PERNIX_CPU_X86_64_AVX2_REGISTER_COMPOSE_HPP
