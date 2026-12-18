#ifndef PERNIX_CPU_X86_64_FUSION_AVX2_COMMON_HPP
#define PERNIX_CPU_X86_64_FUSION_AVX2_COMMON_HPP

#include <pernix/detail/integer_representation.hpp>
#include <pernix/detail/layout.hpp>
#include <pernix/detail/scalar_codec.hpp>
#include "../bmi2/bit_stream.hpp"
#include "../bmi2/register_primitives.hpp"
#include "../avx2/register_compose.hpp"
#include "bit_tail.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>
#include <span>
#include <type_traits>
#include <utility>

namespace pernix::internal::x86_fusion::avx2_detail {
namespace avx2_compose = ::pernix::internal::avx2_stage::composition;

template <unsigned Bits>
class Avx2PackWriter {
public:
    explicit Avx2PackWriter(const std::span<u8> output) noexcept : output_(output) {}

    void push_register(const __m256i values) noexcept {
        avx2_compose::pack_avx2_register<Bits>(values, output_.data() + groups_ * Bits);
        ++groups_;
    }

    void push_scalar(const detail::SignedQuantizedValue value) noexcept {
        tail_[tail_values_++] = value;
    }

    void finish() noexcept {
        if (tail_values_ != 0U) {
            const std::size_t tail_bytes = (tail_values_ * Bits + 7U) / 8U;
            bit_tail::pack_signed_values<Bits>(
                std::span<const detail::SignedQuantizedValue>(tail_.data(), tail_values_),
                output_.subspan(groups_ * Bits, tail_bytes));
        }
        const std::size_t rounded_bytes = ((groups_ * 8U + tail_values_) * Bits + 7U) / 8U;
        bit_tail::zero_padding(output_, rounded_bytes);
    }

private:
    std::span<u8> output_;
    std::array<detail::SignedQuantizedValue, 7> tail_;
    std::size_t groups_ = 0;
    std::size_t tail_values_ = 0;
};

template <unsigned Lane>
static u32 extract_register_lane(const __m256i values) noexcept {
    return static_cast<u32>(_mm256_extract_epi32(values, static_cast<int>(Lane)));
}

template <unsigned Bits, unsigned Lanes, unsigned Offset, std::size_t... Indices>
u64 spread_register(const __m256i values, std::index_sequence<Indices...>) noexcept {
    constexpr unsigned container_width = Bits <= 8U ? 8U : (Bits <= 16U ? 16U : 32U);
    constexpr u64 value_mask = bmi2_stage::low_mask(Bits);
    return ((static_cast<u64>(extract_register_lane<Offset + static_cast<unsigned>(Indices)>(values) & value_mask)
             << (Indices * container_width)) | ... | u64{0});
}

template <unsigned Bits, unsigned Lanes, unsigned Offset = 0>
u64 pack_register_group(const __m256i values) noexcept {
    const u64 spread = spread_register<Bits, Lanes, Offset>(values, std::make_index_sequence<Lanes>{});
    return bmi2_stage::pack_group_bits<Bits>(spread, Lanes);
}

template <unsigned Bits, unsigned Lanes, unsigned Lane>
u32 unpacked_lane(const u64 spread) noexcept {
    constexpr unsigned container_width = Bits <= 8U ? 8U : (Bits <= 16U ? 16U : 32U);
    constexpr u64 value_mask = bmi2_stage::low_mask(Bits);
    if constexpr (Lane < Lanes) return static_cast<u32>((spread >> (Lane * container_width)) & value_mask);
    return 0;
}

template <unsigned Bits, unsigned Lanes>
__m256i unpack_register_group(const u64 packed) noexcept {
    const u64 spread = bmi2_stage::unpack_group_bits<Bits>(packed, Lanes);
    return _mm256_setr_epi32(
        static_cast<i32>(unpacked_lane<Bits, Lanes, 0>(spread)),
        static_cast<i32>(unpacked_lane<Bits, Lanes, 1>(spread)),
        static_cast<i32>(unpacked_lane<Bits, Lanes, 2>(spread)),
        static_cast<i32>(unpacked_lane<Bits, Lanes, 3>(spread)),
        static_cast<i32>(unpacked_lane<Bits, Lanes, 4>(spread)),
        static_cast<i32>(unpacked_lane<Bits, Lanes, 5>(spread)),
        static_cast<i32>(unpacked_lane<Bits, Lanes, 6>(spread)),
        static_cast<i32>(unpacked_lane<Bits, Lanes, 7>(spread)));
}

template <unsigned Bits>
class Bmi2PackWriter {
public:
    explicit Bmi2PackWriter(const std::span<u8> output) noexcept : writer_(output) {}

    void push_register(const __m256i values) noexcept {
        constexpr unsigned lanes = Bits <= 8U ? 8U : (Bits <= 16U ? 4U : 2U);
        constexpr unsigned groups = 8U / lanes;
        [&]<unsigned... Index>(std::integer_sequence<unsigned, Index...>) {
            (writer_.push(pack_register_group<Bits, lanes, Index * lanes>(values), lanes * Bits), ...);
        }(std::make_integer_sequence<unsigned, groups>{});
    }

    void push_scalar(const detail::SignedQuantizedValue value) noexcept {
        writer_.push(static_cast<u32>(value) & detail::bit_mask<Bits>(), Bits);
    }

    void finish() noexcept { writer_.finish(); }

private:
    bmi2_stage::StreamWriter writer_;
};

template <unsigned Bits, unsigned Lanes>
__m256i read_bmi2_chunk(bmi2_stage::StreamReader& reader) noexcept {
    return unpack_register_group<Bits, Lanes>(reader.read(Lanes * Bits));
}

template <unsigned Bits>
__m256i read_bmi2_eight(bmi2_stage::StreamReader& reader) noexcept {
    constexpr unsigned lanes = Bits <= 8U ? 8U : (Bits <= 16U ? 4U : 2U);
    if constexpr (lanes == 8U) {
        return read_bmi2_chunk<Bits, 8U>(reader);
    } else if constexpr (lanes == 4U) {
        const __m256i first = read_bmi2_chunk<Bits, 4U>(reader);
        const __m256i second = read_bmi2_chunk<Bits, 4U>(reader);
        return _mm256_setr_epi32(_mm256_extract_epi32(first, 0), _mm256_extract_epi32(first, 1),
                                 _mm256_extract_epi32(first, 2), _mm256_extract_epi32(first, 3),
                                 _mm256_extract_epi32(second, 0), _mm256_extract_epi32(second, 1),
                                 _mm256_extract_epi32(second, 2), _mm256_extract_epi32(second, 3));
    } else {
        const __m256i first = read_bmi2_chunk<Bits, 2U>(reader);
        const __m256i second = read_bmi2_chunk<Bits, 2U>(reader);
        const __m256i third = read_bmi2_chunk<Bits, 2U>(reader);
        const __m256i fourth = read_bmi2_chunk<Bits, 2U>(reader);
        return _mm256_setr_epi32(_mm256_extract_epi32(first, 0), _mm256_extract_epi32(first, 1),
                                 _mm256_extract_epi32(second, 0), _mm256_extract_epi32(second, 1),
                                 _mm256_extract_epi32(third, 0), _mm256_extract_epi32(third, 1),
                                 _mm256_extract_epi32(fourth, 0), _mm256_extract_epi32(fourth, 1));
    }
}

template <unsigned Bits, typename FloatT>
__m256i quantize_eight(const FloatT* input, const FloatT inverse_scale) noexcept {
    if constexpr (std::is_same_v<FloatT, f32>) {
        return avx2_compose::quantize_avx2_ps_register<Bits>(input, inverse_scale);
    } else {
        const __m128i first = avx2_compose::quantize_avx2_pd_register<Bits>(input, inverse_scale);
        const __m128i second = avx2_compose::quantize_avx2_pd_register<Bits>(input + 4U, inverse_scale);
        __m256i result = _mm256_castsi128_si256(first);
        return _mm256_inserti128_si256(result, second, 1);
    }
}

template <unsigned Bits, typename FloatT>
__m256i quantize_tail_eight(const FloatT* input, const FloatT inverse_scale, const std::size_t tail_values) noexcept {
    if constexpr (std::is_same_v<FloatT, f32>) {
        const __m256i mask = _mm256_setr_epi32(tail_values > 0U ? -1 : 0, tail_values > 1U ? -1 : 0,
                                               tail_values > 2U ? -1 : 0, tail_values > 3U ? -1 : 0,
                                               tail_values > 4U ? -1 : 0, tail_values > 5U ? -1 : 0,
                                               tail_values > 6U ? -1 : 0, tail_values > 7U ? -1 : 0);
        const __m256 values = _mm256_maskload_ps(input, mask);
        return avx2_compose::quantize_avx2_ps_values<Bits>(values, inverse_scale);
    } else {
        const std::size_t first_count = std::min<std::size_t>(tail_values, 4U);
        const std::size_t second_count = tail_values - first_count;
        const __m256i first_mask = _mm256_setr_epi64x(first_count > 0U ? -1LL : 0LL, first_count > 1U ? -1LL : 0LL,
                                                       first_count > 2U ? -1LL : 0LL, first_count > 3U ? -1LL : 0LL);
        const __m256i second_mask = _mm256_setr_epi64x(second_count > 0U ? -1LL : 0LL, second_count > 1U ? -1LL : 0LL,
                                                        second_count > 2U ? -1LL : 0LL, second_count > 3U ? -1LL : 0LL);
        const __m256d first_values = _mm256_maskload_pd(input, first_mask);
        const __m256d second_values = _mm256_maskload_pd(input + first_count, second_mask);
        const __m128i first = avx2_compose::quantize_avx2_pd_values<Bits>(first_values, inverse_scale);
        const __m128i second = avx2_compose::quantize_avx2_pd_values<Bits>(second_values, inverse_scale);
        return _mm256_inserti128_si256(_mm256_castsi128_si256(first), second, 1);
    }
}

template <unsigned Bits>
__m256i signed_or_unsigned_codes(const __m256i values, const bool sign_values) noexcept {
    if (!sign_values || Bits == 1U) return _mm256_and_si256(values, _mm256_set1_epi32(static_cast<i32>(detail::bit_mask<Bits>())));
    constexpr int shift = 32 - static_cast<int>(Bits);
    return _mm256_srai_epi32(_mm256_slli_epi32(values, shift), shift);
}

template <unsigned Bits, typename FloatT, template <unsigned> class PackWriter>
void compress_blocks_for_bits(const FloatT* input, const FloatT inverse_scale, u8* output,
                              const u32 block_bytes, const u32 blocks) noexcept {
    const std::size_t values_per_block = static_cast<std::size_t>(block_bytes) * 8U / Bits;
    for (u32 block = 0; block < blocks; ++block) {
        const FloatT* block_input = input + static_cast<std::size_t>(block) * values_per_block;
        const std::size_t output_offset = static_cast<std::size_t>(block) * block_bytes;
        PackWriter<Bits> writer(std::span<u8>(output + output_offset, block_bytes));
        const std::size_t groups = values_per_block / 8U;
        for (std::size_t group = 0; group < groups; ++group) {
            writer.push_register(quantize_eight<Bits>(block_input + group * 8U, inverse_scale));
        }
        const std::size_t tail_values = values_per_block - groups * 8U;
        if (tail_values != 0U) {
            const __m256i quantized = quantize_tail_eight<Bits>(block_input + groups * 8U, inverse_scale, tail_values);
            alignas(32) std::array<i32, 8> tail_codes;
            _mm256_store_si256(reinterpret_cast<__m256i*>(tail_codes.data()), quantized);
            for (std::size_t index = 0; index < tail_values; ++index) writer.push_scalar(tail_codes[index]);
        }
        writer.finish();
    }
}

struct Avx2Unpacker {
    explicit Avx2Unpacker(const std::span<const u8> input_span) noexcept : input(input_span) {}
    template <unsigned Bits>
    __m256i read(const std::size_t group) noexcept {
        return avx2_compose::unpack_avx2_register<Bits>(input, group * Bits);
    }
    std::span<const u8> input;
};

struct Bmi2Unpacker {
    explicit Bmi2Unpacker(const std::span<const u8> input) noexcept : reader(input) {}
    template <unsigned Bits>
    __m256i read(const std::size_t) noexcept {
        return read_bmi2_eight<Bits>(reader);
    }
    bmi2_stage::StreamReader reader;
};

template <unsigned Bits, typename FloatT, typename Unpacker>
void decompress_blocks_for_bits(const u8* input, const FloatT scale, FloatT* output, const u32 block_bytes,
                                const u32 blocks, const bool sign_values) noexcept {
    const std::size_t values_per_block = static_cast<std::size_t>(block_bytes) * 8U / Bits;
    for (u32 block = 0; block < blocks; ++block) {
        const std::size_t byte_offset = static_cast<std::size_t>(block) * block_bytes;
        const std::size_t value_offset = static_cast<std::size_t>(block) * values_per_block;
        const std::span<const u8> block_input(input + byte_offset, block_bytes);
        FloatT* block_output = output + value_offset;
        Unpacker unpacker(block_input);
        const std::size_t groups = values_per_block / 8U;
        for (std::size_t group = 0; group < groups; ++group) {
            const __m256i values = unpacker.template read<Bits>(group);
            const __m256i codes = signed_or_unsigned_codes<Bits>(values, sign_values);
            if constexpr (std::is_same_v<FloatT, f32>) {
                if (sign_values) {
                    _mm256_storeu_ps(block_output + group * 8U,
                        avx2_compose::dequantize_avx2_ps_register<detail::SignedQuantizedValue>(codes, scale));
                } else {
                    _mm256_storeu_ps(block_output + group * 8U,
                        avx2_compose::dequantize_avx2_ps_register<detail::RawPackedValue>(codes, scale));
                }
            } else {
                const __m128i first = _mm256_castsi256_si128(codes);
                const __m128i second = _mm256_extracti128_si256(codes, 1);
                if (sign_values) {
                    _mm256_storeu_pd(block_output + group * 8U,
                        avx2_compose::dequantize_avx2_pd_register<detail::SignedQuantizedValue>(first, scale));
                    _mm256_storeu_pd(block_output + group * 8U + 4U,
                        avx2_compose::dequantize_avx2_pd_register<detail::SignedQuantizedValue>(second, scale));
                } else {
                    _mm256_storeu_pd(block_output + group * 8U,
                        avx2_compose::dequantize_avx2_pd_register<detail::RawPackedValue>(first, scale));
                    _mm256_storeu_pd(block_output + group * 8U + 4U,
                        avx2_compose::dequantize_avx2_pd_register<detail::RawPackedValue>(second, scale));
                }
            }
        }
        const std::size_t tail_values = values_per_block - groups * 8U;
        if (tail_values != 0U) {
            const std::size_t tail_byte_offset = groups * Bits;
            for (std::size_t index = 0; index < tail_values; ++index) {
                const detail::RawPackedValue raw = bit_tail::unpack_value<Bits>(block_input, tail_byte_offset, index);
                if (sign_values) {
                    block_output[groups * 8U + index] = detail::dequantize_scalar(detail::sign_extend<Bits>(raw), scale);
                } else {
                    block_output[groups * 8U + index] = detail::dequantize_scalar(raw, scale);
                }
            }
        }
    }
}

template <unsigned Bits, typename FloatT, template <unsigned> class PackWriter>
pernix_status compress_dispatch(const u32 block_bytes, const FloatT* input, const FloatT inverse_scale,
                                u8* output, const u32 blocks) noexcept {
    if (input == nullptr || output == nullptr || blocks == 0U || !detail::is_valid_block_size(block_bytes))
        return PERNIX_STATUS_INVALID_ARGUMENT;
    compress_blocks_for_bits<Bits, FloatT, PackWriter>(input, inverse_scale, output, block_bytes, blocks);
    return PERNIX_STATUS_OK;
}

template <unsigned Bits, typename FloatT, typename Unpacker>
pernix_status decompress_dispatch(const u32 block_bytes, const u8* input, const FloatT scale, FloatT* output,
                                  const u32 blocks, const bool sign_values) noexcept {
    if (input == nullptr || output == nullptr || blocks == 0U || !detail::is_valid_block_size(block_bytes))
        return PERNIX_STATUS_INVALID_ARGUMENT;
    decompress_blocks_for_bits<Bits, FloatT, Unpacker>(input, scale, output, block_bytes, blocks, sign_values);
    return PERNIX_STATUS_OK;
}

template <typename FloatT, template <unsigned> class PackWriter>
pernix_status compress_width(const u8 bits, const u32 block_bytes, const FloatT* input, const FloatT inverse_scale,
                             u8* output, const u32 blocks) noexcept {
    switch (bits) {
#define PERNIX_FUSION_COMPRESS_CASE(BITS) case BITS: return compress_dispatch<BITS, FloatT, PackWriter>(block_bytes, input, inverse_scale, output, blocks)
        PERNIX_FUSION_COMPRESS_CASE(1); PERNIX_FUSION_COMPRESS_CASE(2); PERNIX_FUSION_COMPRESS_CASE(3); PERNIX_FUSION_COMPRESS_CASE(4);
        PERNIX_FUSION_COMPRESS_CASE(5); PERNIX_FUSION_COMPRESS_CASE(6); PERNIX_FUSION_COMPRESS_CASE(7); PERNIX_FUSION_COMPRESS_CASE(8);
        PERNIX_FUSION_COMPRESS_CASE(9); PERNIX_FUSION_COMPRESS_CASE(10); PERNIX_FUSION_COMPRESS_CASE(11); PERNIX_FUSION_COMPRESS_CASE(12);
        PERNIX_FUSION_COMPRESS_CASE(13); PERNIX_FUSION_COMPRESS_CASE(14); PERNIX_FUSION_COMPRESS_CASE(15); PERNIX_FUSION_COMPRESS_CASE(16);
        PERNIX_FUSION_COMPRESS_CASE(17); PERNIX_FUSION_COMPRESS_CASE(18); PERNIX_FUSION_COMPRESS_CASE(19); PERNIX_FUSION_COMPRESS_CASE(20);
        PERNIX_FUSION_COMPRESS_CASE(21); PERNIX_FUSION_COMPRESS_CASE(22); PERNIX_FUSION_COMPRESS_CASE(23); PERNIX_FUSION_COMPRESS_CASE(24);
        PERNIX_FUSION_COMPRESS_CASE(25); PERNIX_FUSION_COMPRESS_CASE(26); PERNIX_FUSION_COMPRESS_CASE(27); PERNIX_FUSION_COMPRESS_CASE(28);
        PERNIX_FUSION_COMPRESS_CASE(29); PERNIX_FUSION_COMPRESS_CASE(30); PERNIX_FUSION_COMPRESS_CASE(31); PERNIX_FUSION_COMPRESS_CASE(32);
#undef PERNIX_FUSION_COMPRESS_CASE
        default: return PERNIX_STATUS_UNSUPPORTED_BIT_WIDTH;
    }
}

template <typename FloatT, typename Unpacker>
pernix_status decompress_width(const u8 bits, const u32 block_bytes, const u8* input, const FloatT scale,
                               FloatT* output, const u32 blocks, const bool sign_values) noexcept {
    switch (bits) {
#define PERNIX_FUSION_DECOMPRESS_CASE(BITS) case BITS: return decompress_dispatch<BITS, FloatT, Unpacker>(block_bytes, input, scale, output, blocks, sign_values)
        PERNIX_FUSION_DECOMPRESS_CASE(1); PERNIX_FUSION_DECOMPRESS_CASE(2); PERNIX_FUSION_DECOMPRESS_CASE(3); PERNIX_FUSION_DECOMPRESS_CASE(4);
        PERNIX_FUSION_DECOMPRESS_CASE(5); PERNIX_FUSION_DECOMPRESS_CASE(6); PERNIX_FUSION_DECOMPRESS_CASE(7); PERNIX_FUSION_DECOMPRESS_CASE(8);
        PERNIX_FUSION_DECOMPRESS_CASE(9); PERNIX_FUSION_DECOMPRESS_CASE(10); PERNIX_FUSION_DECOMPRESS_CASE(11); PERNIX_FUSION_DECOMPRESS_CASE(12);
        PERNIX_FUSION_DECOMPRESS_CASE(13); PERNIX_FUSION_DECOMPRESS_CASE(14); PERNIX_FUSION_DECOMPRESS_CASE(15); PERNIX_FUSION_DECOMPRESS_CASE(16);
        PERNIX_FUSION_DECOMPRESS_CASE(17); PERNIX_FUSION_DECOMPRESS_CASE(18); PERNIX_FUSION_DECOMPRESS_CASE(19); PERNIX_FUSION_DECOMPRESS_CASE(20);
        PERNIX_FUSION_DECOMPRESS_CASE(21); PERNIX_FUSION_DECOMPRESS_CASE(22); PERNIX_FUSION_DECOMPRESS_CASE(23); PERNIX_FUSION_DECOMPRESS_CASE(24);
        PERNIX_FUSION_DECOMPRESS_CASE(25); PERNIX_FUSION_DECOMPRESS_CASE(26); PERNIX_FUSION_DECOMPRESS_CASE(27); PERNIX_FUSION_DECOMPRESS_CASE(28);
        PERNIX_FUSION_DECOMPRESS_CASE(29); PERNIX_FUSION_DECOMPRESS_CASE(30); PERNIX_FUSION_DECOMPRESS_CASE(31); PERNIX_FUSION_DECOMPRESS_CASE(32);
#undef PERNIX_FUSION_DECOMPRESS_CASE
        default: return PERNIX_STATUS_UNSUPPORTED_BIT_WIDTH;
    }
}
}  // namespace pernix::internal::x86_fusion::avx2_detail

#endif  // PERNIX_CPU_X86_64_FUSION_AVX2_COMMON_HPP
