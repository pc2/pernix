#ifndef PERNIX_CPU_X86_64_FUSION_AVX512F_VBMI_COMMON_HPP
#define PERNIX_CPU_X86_64_FUSION_AVX512F_VBMI_COMMON_HPP

#include <pernix/detail/integer_representation.hpp>
#include <pernix/detail/layout.hpp>
#include <pernix/detail/scalar_codec.hpp>
#include "../avx512f/register_compose.hpp"
#include "../avx512vbmi/register_compose.hpp"
#include "bit_tail.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <immintrin.h>
#include <span>
#include <type_traits>

namespace pernix::internal::x86_fusion::avx512_detail {
namespace avx512f_compose = ::pernix::internal::avx512f_stage::composition;
namespace vbmi_compose = ::pernix::internal::avx512vbmi_stage::composition;

template <unsigned Bits>
class VbmiPackWriter {
public:
    explicit VbmiPackWriter(const std::span<u8> output) noexcept : output_(output) {}

    void push_register(const __m512i values) noexcept {
        vbmi_compose::pack_vbmi_register<Bits>(values, output_.data() + groups_ * (2U * Bits), 2U * Bits);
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
                output_.subspan(groups_ * (2U * Bits), tail_bytes));
        }
        const std::size_t rounded_bytes = ((groups_ * 16U + tail_values_) * Bits + 7U) / 8U;
        for (std::size_t byte = rounded_bytes; byte < output_.size(); ++byte) output_[byte] = u8{0};
    }

private:
    std::span<u8> output_;
    std::array<detail::SignedQuantizedValue, 15> tail_;
    std::size_t groups_ = 0;
    std::size_t tail_values_ = 0;
};

template <unsigned Bits, typename FloatT>
__m512i quantize_sixteen(const FloatT* input, const FloatT inverse_scale) noexcept {
    if constexpr (std::is_same_v<FloatT, f32>) {
        return avx512f_compose::quantize_ps_register<Bits>(input, inverse_scale);
    } else {
        const __m256i first = avx512f_compose::quantize_pd_register<Bits>(input, inverse_scale);
        const __m256i second = avx512f_compose::quantize_pd_register<Bits>(input + 8U, inverse_scale);
        const __m512i second_twice = _mm512_permutexvar_epi32(
            _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7),
            _mm512_castsi256_si512(second));
        return _mm512_mask_mov_epi32(_mm512_castsi256_si512(first), static_cast<__mmask16>(0xff00U), second_twice);
    }
}

template <unsigned Bits, typename FloatT>
__m512i quantize_tail_sixteen(const FloatT* input, const FloatT inverse_scale, const std::size_t tail_values) noexcept {
    if constexpr (std::is_same_v<FloatT, f32>) {
        const __mmask16 mask = static_cast<__mmask16>((u32{1} << tail_values) - 1U);
        const __m512 values = _mm512_maskz_loadu_ps(mask, input);
        return avx512f_compose::quantize_ps_values<Bits>(values, inverse_scale);
    } else {
        const std::size_t first_count = std::min<std::size_t>(tail_values, 8U);
        const std::size_t second_count = tail_values - first_count;
        const __mmask8 first_mask = static_cast<__mmask8>((u32{1} << first_count) - 1U);
        const __mmask8 second_mask = static_cast<__mmask8>((u32{1} << second_count) - 1U);
        const __m512d first_values = _mm512_maskz_loadu_pd(first_mask, input);
        const __m512d second_values = _mm512_maskz_loadu_pd(second_mask, input + first_count);
        const __m256i first = avx512f_compose::quantize_pd_values<Bits>(first_values, inverse_scale);
        const __m256i second = avx512f_compose::quantize_pd_values<Bits>(second_values, inverse_scale);
        const __m512i second_twice = _mm512_permutexvar_epi32(
            _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7),
            _mm512_castsi256_si512(second));
        return _mm512_mask_mov_epi32(_mm512_castsi256_si512(first), static_cast<__mmask16>(0xff00U), second_twice);
    }
}

template <unsigned Bits>
__m512i signed_or_unsigned_codes(const __m512i values, const bool sign_values) noexcept {
    const __m512i mask = _mm512_set1_epi32(static_cast<i32>(detail::bit_mask<Bits>()));
    if (!sign_values || Bits == 1U) return _mm512_and_si512(values, mask);
    constexpr int shift = 32 - static_cast<int>(Bits);
    return _mm512_srai_epi32(_mm512_slli_epi32(values, shift), shift);
}

struct VbmiUnpacker {
    explicit VbmiUnpacker(const std::span<const u8> input_span) noexcept : input(input_span) {}
    template <unsigned Bits>
    __m512i read(const std::size_t group) noexcept {
        return vbmi_compose::unpack_vbmi_register<Bits>(input, group * (2U * Bits));
    }
    std::span<const u8> input;
};

template <unsigned Bits, typename FloatT>
void compress_blocks_for_bits(const FloatT* input, const FloatT inverse_scale, u8* output,
                              const u32 block_bytes, const u32 blocks) noexcept {
    const std::size_t values_per_block = static_cast<std::size_t>(block_bytes) * 8U / Bits;
    for (u32 block = 0; block < blocks; ++block) {
        const FloatT* block_input = input + static_cast<std::size_t>(block) * values_per_block;
        const std::size_t output_offset = static_cast<std::size_t>(block) * block_bytes;
        VbmiPackWriter<Bits> writer(std::span<u8>(output + output_offset, block_bytes));
        const std::size_t groups = values_per_block / 16U;
        for (std::size_t group = 0; group < groups; ++group) {
            writer.push_register(quantize_sixteen<Bits>(block_input + group * 16U, inverse_scale));
        }
        const std::size_t tail_values = values_per_block - groups * 16U;
        if (tail_values != 0U) {
            const __m512i quantized = quantize_tail_sixteen<Bits>(block_input + groups * 16U, inverse_scale, tail_values);
            alignas(64) std::array<i32, 16> tail_codes;
            _mm512_store_si512(tail_codes.data(), quantized);
            for (std::size_t index = 0; index < tail_values; ++index) writer.push_scalar(tail_codes[index]);
        }
        writer.finish();
    }
}

template <unsigned Bits, typename FloatT>
void decompress_blocks_for_bits(const u8* input, const FloatT scale, FloatT* output, const u32 block_bytes,
                                const u32 blocks, const bool sign_values) noexcept {
    const std::size_t values_per_block = static_cast<std::size_t>(block_bytes) * 8U / Bits;
    for (u32 block = 0; block < blocks; ++block) {
        const std::size_t byte_offset = static_cast<std::size_t>(block) * block_bytes;
        const std::size_t value_offset = static_cast<std::size_t>(block) * values_per_block;
        const std::span<const u8> block_input(input + byte_offset, block_bytes);
        FloatT* block_output = output + value_offset;
        VbmiUnpacker unpacker(block_input);
        const std::size_t groups = values_per_block / 16U;
        for (std::size_t group = 0; group < groups; ++group) {
            const __m512i codes = signed_or_unsigned_codes<Bits>(unpacker.template read<Bits>(group), sign_values);
            if constexpr (std::is_same_v<FloatT, f32>) {
                if (sign_values) {
                    _mm512_storeu_ps(block_output + group * 16U,
                        avx512f_compose::dequantize_ps_register<detail::SignedQuantizedValue>(codes, scale));
                } else {
                    _mm512_storeu_ps(block_output + group * 16U,
                        avx512f_compose::dequantize_ps_register<detail::RawPackedValue>(codes, scale));
                }
            } else {
                const __m512i high_half = _mm512_permutexvar_epi32(
                    _mm512_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7), codes);
                const __m256i first = _mm512_castsi512_si256(codes);
                const __m256i second = _mm512_castsi512_si256(high_half);
                if (sign_values) {
                    _mm512_storeu_pd(block_output + group * 16U,
                        avx512f_compose::dequantize_pd_register<detail::SignedQuantizedValue>(first, scale));
                    _mm512_storeu_pd(block_output + group * 16U + 8U,
                        avx512f_compose::dequantize_pd_register<detail::SignedQuantizedValue>(second, scale));
                } else {
                    _mm512_storeu_pd(block_output + group * 16U,
                        avx512f_compose::dequantize_pd_register<detail::RawPackedValue>(first, scale));
                    _mm512_storeu_pd(block_output + group * 16U + 8U,
                        avx512f_compose::dequantize_pd_register<detail::RawPackedValue>(second, scale));
                }
            }
        }
        const std::size_t tail_values = values_per_block - groups * 16U;
        if (tail_values != 0U) {
            const std::size_t tail_byte_offset = groups * (2U * Bits);
            for (std::size_t index = 0; index < tail_values; ++index) {
                const detail::RawPackedValue raw = bit_tail::unpack_value<Bits>(block_input, tail_byte_offset, index);
                if (sign_values) {
                    block_output[groups * 16U + index] = detail::dequantize_scalar(detail::sign_extend<Bits>(raw), scale);
                } else {
                    block_output[groups * 16U + index] = detail::dequantize_scalar(raw, scale);
                }
            }
        }
    }
}

template <unsigned Bits, typename FloatT>
pernix_status compress_dispatch(const u32 block_bytes, const FloatT* input, const FloatT inverse_scale,
                                u8* output, const u32 blocks) noexcept {
    if (input == nullptr || output == nullptr || blocks == 0U || !detail::is_valid_block_size(block_bytes))
        return PERNIX_STATUS_INVALID_ARGUMENT;
    compress_blocks_for_bits<Bits>(input, inverse_scale, output, block_bytes, blocks);
    return PERNIX_STATUS_OK;
}

template <unsigned Bits, typename FloatT>
pernix_status decompress_dispatch(const u32 block_bytes, const u8* input, const FloatT scale, FloatT* output,
                                  const u32 blocks, const bool sign_values) noexcept {
    if (input == nullptr || output == nullptr || blocks == 0U || !detail::is_valid_block_size(block_bytes))
        return PERNIX_STATUS_INVALID_ARGUMENT;
    decompress_blocks_for_bits<Bits>(input, scale, output, block_bytes, blocks, sign_values);
    return PERNIX_STATUS_OK;
}

template <typename FloatT>
pernix_status compress_width(const u8 bits, const u32 block_bytes, const FloatT* input, const FloatT inverse_scale,
                             u8* output, const u32 blocks) noexcept {
    switch (bits) {
#define PERNIX_FUSION_COMPRESS_CASE(BITS) case BITS: return compress_dispatch<BITS, FloatT>(block_bytes, input, inverse_scale, output, blocks)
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

template <typename FloatT>
pernix_status decompress_width(const u8 bits, const u32 block_bytes, const u8* input, const FloatT scale,
                               FloatT* output, const u32 blocks, const bool sign_values) noexcept {
    switch (bits) {
#define PERNIX_FUSION_DECOMPRESS_CASE(BITS) case BITS: return decompress_dispatch<BITS, FloatT>(block_bytes, input, scale, output, blocks, sign_values)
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
}  // namespace pernix::internal::x86_fusion::avx512_detail

#endif  // PERNIX_CPU_X86_64_FUSION_AVX512F_VBMI_COMMON_HPP
