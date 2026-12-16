#include "register_primitives.hpp"

#if defined(PERNIX_BUILD_ARM64_SVE_SVE2_FUSION_OBJECT)
#include "../sve2/register_primitives.hpp"
#endif

#include <pernix/detail/layout.hpp>
#include <pernix/detail/integer_representation.hpp>
#include <pernix/pernix.h>

#include <arm_sve.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace pernix::internal::arm_fusion {
namespace {
inline constexpr std::size_t kMaxWords = 1024U / sizeof(u32);
inline constexpr std::size_t kMaxVectorWords = 256U / sizeof(u32);
inline constexpr std::size_t kWordWindowWords = 2U * kMaxVectorWords;

u32 load_little_endian_word(const u8* input, const std::size_t input_bytes,
                            const std::size_t word_index) noexcept {
    const std::size_t byte = word_index * sizeof(u32);
    u32 value = 0;
    for (std::size_t lane = 0; lane < sizeof(u32) && byte + lane < input_bytes; ++lane)
        value |= static_cast<u32>(input[byte + lane]) << (lane * 8U);
    return value;
}

template <unsigned Bits, typename IndexT>
void prepare_word_metadata(const std::size_t word_count, std::array<IndexT, kMaxWords>& first,
                           std::array<IndexT, kMaxWords>& offset) noexcept {
    for (std::size_t word = 0; word < word_count; ++word) {
        const std::size_t bit_position = word * 32U;
        first[word] = static_cast<IndexT>(bit_position / Bits);
        offset[word] = static_cast<IndexT>(bit_position % Bits);
    }
}

void store_word_bytes(const u32* words, const std::size_t count, u8* output) noexcept {
    for (std::size_t word = 0; word < count; ++word) {
        const u32 value = words[word];
        const std::size_t byte = word * sizeof(u32);
        output[byte] = static_cast<u8>(value);
        output[byte + 1U] = static_cast<u8>(value >> 8U);
        output[byte + 2U] = static_cast<u8>(value >> 16U);
        output[byte + 3U] = static_cast<u8>(value >> 24U);
    }
}

template <unsigned Bits>
svuint32_t pack_f32_words(const svbool_t pg, const u32* first_values, const u32* bit_offsets,
                          const float* input, const u32 value_count, const float inverse_scale) noexcept {
    const svuint32_t first = svld1_u32(pg, first_values);
    const svuint32_t offset = svld1_u32(pg, bit_offsets);
    constexpr unsigned max_term = (32U + Bits - 1U) / Bits;
    return sve_register::pack_float_word_lanes_f32<Bits>(
        pg, first, offset, input, value_count, inverse_scale, std::make_index_sequence<max_term + 1U>{});
}

template <unsigned Bits>
svuint64_t pack_f64_words(const svbool_t pg, const u64* first_values, const u64* bit_offsets,
                          const double* input, const u32 value_count, const double inverse_scale) noexcept {
    const svuint64_t first = svld1_u64(pg, first_values);
    const svuint64_t offset = svld1_u64(pg, bit_offsets);
    constexpr unsigned max_term = (32U + Bits - 1U) / Bits;
    return sve_register::pack_float_word_lanes_f64<Bits>(
        pg, first, offset, input, value_count, inverse_scale, std::make_index_sequence<max_term + 1U>{});
}

#if defined(PERNIX_BUILD_ARM64_SVE_SVE2_FUSION_OBJECT)
void store_sve2_bytes(const svbool_t pg_words, const svuint32_t packed,
                      const std::size_t active_words, u8* output) noexcept {
    const svuint32_t byte0 = svand_n_u32_x(pg_words, packed, 0xffU);
    const svuint32_t byte1 = svand_n_u32_x(pg_words, svlsr_n_u32_x(pg_words, packed, 8U), 0xffU);
    const svuint32_t byte2 = svand_n_u32_x(pg_words, svlsr_n_u32_x(pg_words, packed, 16U), 0xffU);
    const svuint32_t byte3 = svand_n_u32_x(pg_words, svlsr_n_u32_x(pg_words, packed, 24U), 0xffU);
    const svuint8x4_t bytes = svcreate4_u8(sve2_register::narrow_exact_byte(byte0),
                                          sve2_register::narrow_exact_byte(byte1),
                                          sve2_register::narrow_exact_byte(byte2),
                                          sve2_register::narrow_exact_byte(byte3));
    const svbool_t pg_store = svwhilelt_b8_u64(0, static_cast<std::uint64_t>(active_words));
    svst4_u8(pg_store, output, bytes);
}
#endif

template <unsigned Bits, typename FloatT>
void compress_blocks(const FloatT* input, const FloatT inverse_scale, u8* output,
                     const u32 blocks, const u32 block_bytes) noexcept {
    using IndexT = std::conditional_t<std::is_same_v<FloatT, float>, u32, u64>;
    std::array<IndexT, kMaxWords> first;
    std::array<IndexT, kMaxWords> offset;
    std::array<u32, kMaxVectorWords> packed_words;
    const std::size_t word_count = block_bytes / sizeof(u32);
    const std::size_t values_per_block = (static_cast<std::size_t>(block_bytes) * 8U) / Bits;
    prepare_word_metadata<Bits>(word_count, first, offset);
    const std::size_t lanes32 = svcntw();
    const std::size_t lanes64 = svcntd();

    for (u32 block = 0; block < blocks; ++block) {
        const FloatT* block_input = input + static_cast<std::size_t>(block) * values_per_block;
        u8* block_output = output + static_cast<std::size_t>(block) * block_bytes;
        for (std::size_t word = 0; word < word_count;) {
            if constexpr (std::is_same_v<FloatT, float>) {
                const svbool_t pg = svwhilelt_b32_u64(static_cast<std::uint64_t>(word),
                                                       static_cast<std::uint64_t>(word_count));
                const svuint32_t packed = pack_f32_words<Bits>(pg, first.data() + word,
                    offset.data() + word, block_input, static_cast<u32>(values_per_block), inverse_scale);
#if defined(PERNIX_BUILD_ARM64_SVE_SVE2_FUSION_OBJECT)
                const std::size_t active_words = std::min(word_count - word, lanes32);
                store_sve2_bytes(pg, packed, active_words, block_output + word * sizeof(u32));
#else
                const std::size_t active_words = std::min(word_count - word, lanes32);
                svst1_u32(pg, packed_words.data(), packed);
                store_word_bytes(packed_words.data(), active_words, block_output + word * sizeof(u32));
#endif
                const std::size_t remaining = word_count - word;
                word += remaining < lanes32 ? remaining : lanes32;
            } else {
                const svbool_t pg = svwhilelt_b64_u64(static_cast<std::uint64_t>(word),
                                                       static_cast<std::uint64_t>(word_count));
                const svuint64_t packed64 = pack_f64_words<Bits>(pg, first.data() + word,
                    offset.data() + word, block_input, static_cast<u32>(values_per_block), inverse_scale);
                const std::size_t active_words = std::min(word_count - word, lanes64);
                svst1w_u64(pg, packed_words.data(), packed64);
                store_word_bytes(packed_words.data(), active_words, block_output + word * sizeof(u32));
                const std::size_t remaining = word_count - word;
                word += remaining < lanes64 ? remaining : lanes64;
            }
        }
    }
}

template <unsigned Bits>
svuint32_t unpack_values(const svbool_t pg, const std::uint64_t value,
                         const u32* words, const u32 word_count,
                         const std::size_t first_word) noexcept {
    const svuint32_t indices = svindex_u32(static_cast<u32>(value), 1U);
#if defined(PERNIX_BUILD_ARM64_SVE_SVE2_FUSION_OBJECT)
    const std::size_t lanes = svcntw();
    const std::size_t first_count = std::min(static_cast<std::size_t>(word_count), lanes);
    const svbool_t pg_first = svwhilelt_b32_u64(0, static_cast<std::uint64_t>(first_count));
    const svuint32_t first = svld1_u32(pg_first, words);
    svuint32_t second = svdup_n_u32(0);
    if (word_count > lanes) {
        const std::size_t second_count = std::min(static_cast<std::size_t>(word_count) - lanes, lanes);
        const svbool_t pg_second = svwhilelt_b32_u64(0, static_cast<std::uint64_t>(second_count));
        second = svld1_u32(pg_second, words + lanes);
    }
    const svuint32x2_t source = svcreate2_u32(first, second);
    const svuint32_t bit_position = svmul_n_u32_x(pg, indices, Bits);
    const svuint32_t word_index = svlsr_n_u32_x(pg, bit_position, 5U);
    const svuint32_t shift = svand_n_u32_x(pg, bit_position, 31U);
    return sve2_register::unpack_word_window<Bits>(pg, source, word_index, shift,
                                                    static_cast<u32>(first_word));
#else
    return sve_register::unpack_word_lanes<Bits>(pg, indices, words, word_count,
                                                 static_cast<u32>(first_word));
#endif
}

template <unsigned Bits, typename FloatT>
void decompress_blocks(const u8* input, const FloatT scale, FloatT* output,
                       const u32 blocks, const u32 block_bytes, const bool sign_values) noexcept {
    const std::size_t values_per_block = (static_cast<std::size_t>(block_bytes) * 8U) / Bits;
    const std::size_t lanes32 = svcntw();
    const std::size_t lanes64 = svcntd();
    for (u32 block = 0; block < blocks; ++block) {
        std::array<u32, kWordWindowWords> words;
        const u8* block_input = input + static_cast<std::size_t>(block) * block_bytes;
        FloatT* block_output = output + static_cast<std::size_t>(block) * values_per_block;
        for (std::size_t value = 0; value < values_per_block;) {
            const std::size_t active_values = std::min(values_per_block - value, lanes32);
            const std::size_t first_word = (value * Bits) / 32U;
            const std::size_t last_bit = (value + active_values) * Bits;
            const std::size_t last_word = (last_bit + 31U) / 32U;
            const std::size_t window_words = std::min(last_word - first_word, words.size());
            for (std::size_t word = 0; word < window_words; ++word)
                words[word] = load_little_endian_word(block_input, block_bytes, first_word + word);
            const svbool_t pg32 = svwhilelt_b32_u64(static_cast<std::uint64_t>(value),
                                                     static_cast<std::uint64_t>(values_per_block));
            const svuint32_t raw = unpack_values<Bits>(pg32, value, words.data(),
                static_cast<u32>(window_words), first_word);
            if constexpr (std::is_same_v<FloatT, float>) {
                const svfloat32_t numeric = sign_values
                    ? svcvt_f32_s32_x(pg32, sve_register::interpret_signed<Bits>(pg32, raw))
                    : svcvt_f32_u32_x(pg32, raw);
                svst1_f32(pg32, block_output + value, svmul_n_f32_x(pg32, numeric, scale));
                const std::size_t remaining = values_per_block - value;
                value += remaining < lanes32 ? remaining : lanes32;
            } else {
                if (sign_values) {
                    const svint32_t signed_codes = sve_register::interpret_signed<Bits>(pg32, raw);
                    const svbool_t pg_low = svwhilelt_b64_u64(static_cast<std::uint64_t>(value),
                                                               static_cast<std::uint64_t>(values_per_block));
                    const svbool_t pg_high = svwhilelt_b64_u64(static_cast<std::uint64_t>(value + lanes64),
                                                                static_cast<std::uint64_t>(values_per_block));
                    const svfloat64_t low = svmul_n_f64_x(pg_low,
                        svcvt_f64_s64_x(pg_low, svunpklo_s64(signed_codes)), scale);
                    const svfloat64_t high = svmul_n_f64_x(pg_high,
                        svcvt_f64_s64_x(pg_high, svunpkhi_s64(signed_codes)), scale);
                    svst1_f64(pg_low, block_output + value, low);
                    svst1_f64(pg_high, block_output + value + lanes64, high);
                } else {
                    const svbool_t pg_low = svwhilelt_b64_u64(static_cast<std::uint64_t>(value),
                                                               static_cast<std::uint64_t>(values_per_block));
                    const svbool_t pg_high = svwhilelt_b64_u64(static_cast<std::uint64_t>(value + lanes64),
                                                                static_cast<std::uint64_t>(values_per_block));
                    const svfloat64_t low = svmul_n_f64_x(pg_low,
                        svcvt_f64_u64_x(pg_low, svunpklo_u64(raw)), scale);
                    const svfloat64_t high = svmul_n_f64_x(pg_high,
                        svcvt_f64_u64_x(pg_high, svunpkhi_u64(raw)), scale);
                    svst1_f64(pg_low, block_output + value, low);
                    svst1_f64(pg_high, block_output + value + lanes64, high);
                }
                const std::size_t remaining = values_per_block - value;
                value += remaining < lanes32 ? remaining : lanes32;
            }
        }
    }
}

template <typename FloatT, unsigned Bits>
pernix_status dispatch_compress_bits(const u32 block_bytes, const FloatT* input,
                                     const FloatT inverse_scale, u8* output, const u32 blocks) noexcept {
    if (block_bytes != 64U && block_bytes != 128U && block_bytes != 256U && block_bytes != 512U && block_bytes != 1024U)
        return PERNIX_STATUS_INVALID_ARGUMENT;
    compress_blocks<Bits>(input, inverse_scale, output, blocks, block_bytes);
    return PERNIX_STATUS_OK;
}

template <typename FloatT>
pernix_status compress_width(const u8 bits, const u32 block_bytes, const FloatT* input,
                             const FloatT inverse_scale, u8* output, const u32 blocks) noexcept {
#define PERNIX_SVE_COMPRESS_CASE(BITS) case BITS: return dispatch_compress_bits<FloatT, BITS>(block_bytes, input, inverse_scale, output, blocks)
    switch (bits) {
        PERNIX_SVE_COMPRESS_CASE(1); PERNIX_SVE_COMPRESS_CASE(2); PERNIX_SVE_COMPRESS_CASE(3); PERNIX_SVE_COMPRESS_CASE(4);
        PERNIX_SVE_COMPRESS_CASE(5); PERNIX_SVE_COMPRESS_CASE(6); PERNIX_SVE_COMPRESS_CASE(7); PERNIX_SVE_COMPRESS_CASE(8);
        PERNIX_SVE_COMPRESS_CASE(9); PERNIX_SVE_COMPRESS_CASE(10); PERNIX_SVE_COMPRESS_CASE(11); PERNIX_SVE_COMPRESS_CASE(12);
        PERNIX_SVE_COMPRESS_CASE(13); PERNIX_SVE_COMPRESS_CASE(14); PERNIX_SVE_COMPRESS_CASE(15); PERNIX_SVE_COMPRESS_CASE(16);
        PERNIX_SVE_COMPRESS_CASE(17); PERNIX_SVE_COMPRESS_CASE(18); PERNIX_SVE_COMPRESS_CASE(19); PERNIX_SVE_COMPRESS_CASE(20);
        PERNIX_SVE_COMPRESS_CASE(21); PERNIX_SVE_COMPRESS_CASE(22); PERNIX_SVE_COMPRESS_CASE(23); PERNIX_SVE_COMPRESS_CASE(24);
        PERNIX_SVE_COMPRESS_CASE(25); PERNIX_SVE_COMPRESS_CASE(26); PERNIX_SVE_COMPRESS_CASE(27); PERNIX_SVE_COMPRESS_CASE(28);
        PERNIX_SVE_COMPRESS_CASE(29); PERNIX_SVE_COMPRESS_CASE(30); PERNIX_SVE_COMPRESS_CASE(31); PERNIX_SVE_COMPRESS_CASE(32);
        default: return PERNIX_STATUS_INVALID_ARGUMENT;
    }
#undef PERNIX_SVE_COMPRESS_CASE
}

template <typename FloatT, unsigned Bits>
pernix_status dispatch_decompress_bits(const u32 block_bytes, const u8* input, const FloatT scale,
                                       FloatT* output, const u32 blocks, const bool sign_values) noexcept {
    if (block_bytes != 64U && block_bytes != 128U && block_bytes != 256U && block_bytes != 512U && block_bytes != 1024U)
        return PERNIX_STATUS_INVALID_ARGUMENT;
    decompress_blocks<Bits>(input, scale, output, blocks, block_bytes, sign_values);
    return PERNIX_STATUS_OK;
}

template <typename FloatT>
pernix_status decompress_width(const u8 bits, const u32 block_bytes, const u8* input, const FloatT scale,
                               FloatT* output, const u32 blocks, const bool sign_values) noexcept {
#define PERNIX_SVE_DECOMPRESS_CASE(BITS) case BITS: return dispatch_decompress_bits<FloatT, BITS>(block_bytes, input, scale, output, blocks, sign_values)
    switch (bits) {
        PERNIX_SVE_DECOMPRESS_CASE(1); PERNIX_SVE_DECOMPRESS_CASE(2); PERNIX_SVE_DECOMPRESS_CASE(3); PERNIX_SVE_DECOMPRESS_CASE(4);
        PERNIX_SVE_DECOMPRESS_CASE(5); PERNIX_SVE_DECOMPRESS_CASE(6); PERNIX_SVE_DECOMPRESS_CASE(7); PERNIX_SVE_DECOMPRESS_CASE(8);
        PERNIX_SVE_DECOMPRESS_CASE(9); PERNIX_SVE_DECOMPRESS_CASE(10); PERNIX_SVE_DECOMPRESS_CASE(11); PERNIX_SVE_DECOMPRESS_CASE(12);
        PERNIX_SVE_DECOMPRESS_CASE(13); PERNIX_SVE_DECOMPRESS_CASE(14); PERNIX_SVE_DECOMPRESS_CASE(15); PERNIX_SVE_DECOMPRESS_CASE(16);
        PERNIX_SVE_DECOMPRESS_CASE(17); PERNIX_SVE_DECOMPRESS_CASE(18); PERNIX_SVE_DECOMPRESS_CASE(19); PERNIX_SVE_DECOMPRESS_CASE(20);
        PERNIX_SVE_DECOMPRESS_CASE(21); PERNIX_SVE_DECOMPRESS_CASE(22); PERNIX_SVE_DECOMPRESS_CASE(23); PERNIX_SVE_DECOMPRESS_CASE(24);
        PERNIX_SVE_DECOMPRESS_CASE(25); PERNIX_SVE_DECOMPRESS_CASE(26); PERNIX_SVE_DECOMPRESS_CASE(27); PERNIX_SVE_DECOMPRESS_CASE(28);
        PERNIX_SVE_DECOMPRESS_CASE(29); PERNIX_SVE_DECOMPRESS_CASE(30); PERNIX_SVE_DECOMPRESS_CASE(31); PERNIX_SVE_DECOMPRESS_CASE(32);
        default: return PERNIX_STATUS_INVALID_ARGUMENT;
    }
#undef PERNIX_SVE_DECOMPRESS_CASE
}

}  // namespace

#if defined(PERNIX_BUILD_ARM64_SVE_SVE2_FUSION_OBJECT)
pernix_status sve_sve2_compress_f32(const u8 bits, const u32 block_bytes, const f32* input, const f32 inverse_scale,
                                     u8* output, const u32 blocks) noexcept {
    return compress_width(bits, block_bytes, input, inverse_scale, output, blocks);
}
pernix_status sve_sve2_compress_f64(const u8 bits, const u32 block_bytes, const f64* input, const f64 inverse_scale,
                                     u8* output, const u32 blocks) noexcept {
    return compress_width(bits, block_bytes, input, inverse_scale, output, blocks);
}
pernix_status sve_sve2_decompress_f32(const u8 bits, const u32 block_bytes, const u8* input, const f32 scale,
                                       f32* output, const u32 blocks, const bool sign_values) noexcept {
    return decompress_width(bits, block_bytes, input, scale, output, blocks, sign_values);
}
pernix_status sve_sve2_decompress_f64(const u8 bits, const u32 block_bytes, const u8* input, const f64 scale,
                                       f64* output, const u32 blocks, const bool sign_values) noexcept {
    return decompress_width(bits, block_bytes, input, scale, output, blocks, sign_values);
}
#else
pernix_status sve_sve_compress_f32(const u8 bits, const u32 block_bytes, const f32* input, const f32 inverse_scale,
                                    u8* output, const u32 blocks) noexcept {
    return compress_width(bits, block_bytes, input, inverse_scale, output, blocks);
}
pernix_status sve_sve_compress_f64(const u8 bits, const u32 block_bytes, const f64* input, const f64 inverse_scale,
                                    u8* output, const u32 blocks) noexcept {
    return compress_width(bits, block_bytes, input, inverse_scale, output, blocks);
}
pernix_status sve_sve_decompress_f32(const u8 bits, const u32 block_bytes, const u8* input, const f32 scale,
                                      f32* output, const u32 blocks, const bool sign_values) noexcept {
    return decompress_width(bits, block_bytes, input, scale, output, blocks, sign_values);
}
pernix_status sve_sve_decompress_f64(const u8 bits, const u32 block_bytes, const u8* input, const f64 scale,
                                      f64* output, const u32 blocks, const bool sign_values) noexcept {
    return decompress_width(bits, block_bytes, input, scale, output, blocks, sign_values);
}
#endif

}  // namespace pernix::internal::arm_fusion
