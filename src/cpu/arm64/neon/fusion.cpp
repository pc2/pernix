#include "register_primitives.hpp"

#include <pernix/detail/layout.hpp>
#include <pernix/detail/integer_representation.hpp>
#include <pernix/pernix.h>

#include <arm_neon.h>

#include <array>
#include <cstddef>
#include <type_traits>

namespace pernix::internal::arm_fusion {
namespace {

template <unsigned Bits, typename FloatT>
void compress_blocks(const FloatT* input, const FloatT inverse_scale, u8* output,
                     const u32 blocks, const u32 block_bytes) noexcept {
    constexpr unsigned max_term = (32U + Bits - 1U) / Bits;
    constexpr u32 mask = detail::bit_mask<Bits>();
    const std::size_t values_per_block = (static_cast<std::size_t>(block_bytes) * 8U) / Bits;
    const std::size_t words_per_block = block_bytes / sizeof(u32);
    for (u32 block = 0; block < blocks; ++block) {
        const FloatT* block_input = input + static_cast<std::size_t>(block) * values_per_block;
        u8* block_output = output + static_cast<std::size_t>(block) * block_bytes;
        for (std::size_t word_base = 0; word_base < words_per_block; word_base += 4U) {
            uint32x4_t packed = vdupq_n_u32(0U);
            for (unsigned term = 0; term <= max_term; ++term) {
                std::array<FloatT, 4> source{};
                std::array<i32, 4> shifts{};
                for (std::size_t lane = 0; lane < 4U; ++lane) {
                    const std::size_t word_index = word_base + lane;
                    const std::size_t bit_start = word_index * 32U;
                    const std::size_t first_value = bit_start / Bits;
                    const int bit_offset = static_cast<int>(bit_start % Bits);
                    const int shift = static_cast<int>(term * Bits) - bit_offset;
                    shifts[lane] = shift;
                    const std::size_t value_index = first_value + term;
                    if (shift > -32 && shift < 32 && value_index < values_per_block)
                        source[lane] = block_input[value_index];
                }

                uint32x4_t quantized;
                if constexpr (std::is_same_v<FloatT, float>) {
                    const float32x4_t values = vld1q_f32(source.data());
                    quantized = vreinterpretq_u32_s32(
                        neon_register::quantize_f32<Bits>(vmulq_n_f32(values, inverse_scale)));
                } else {
                    const float64x2_t low = vld1q_f64(source.data());
                    const float64x2_t high = vld1q_f64(source.data() + 2U);
                    const int32x2_t qlow = vmovn_s64(
                        neon_register::quantize_f64<Bits>(vmulq_n_f64(low, inverse_scale)));
                    const int32x2_t qhigh = vmovn_s64(
                        neon_register::quantize_f64<Bits>(vmulq_n_f64(high, inverse_scale)));
                    quantized = vreinterpretq_u32_s32(vcombine_s32(qlow, qhigh));
                }
                quantized = vandq_u32(quantized, vdupq_n_u32(mask));
                packed = neon_register::accumulate_packed_fields(packed, quantized, vld1q_s32(shifts.data()));
            }
            std::array<u32, 4> words{};
            vst1q_u32(words.data(), packed);
            for (std::size_t lane = 0; lane < 4U; ++lane) {
                const u32 word = words[lane];
                const std::size_t byte = (word_base + lane) * sizeof(u32);
                block_output[byte] = static_cast<u8>(word);
                block_output[byte + 1U] = static_cast<u8>(word >> 8U);
                block_output[byte + 2U] = static_cast<u8>(word >> 16U);
                block_output[byte + 3U] = static_cast<u8>(word >> 24U);
            }
        }
    }
}

template <unsigned Bits>
int32x4_t interpret_signed(const uint32x4_t raw) noexcept {
    if constexpr (Bits == 1U || Bits == 32U) {
        return vreinterpretq_s32_u32(raw);
    } else {
        constexpr int shift = 32 - static_cast<int>(Bits);
        return vshrq_n_s32(vreinterpretq_s32_u32(vshlq_n_u32(raw, shift)), shift);
    }
}

template <unsigned Bits, typename FloatT>
void decompress_blocks(const u8* input, const FloatT scale, FloatT* output,
                       const u32 blocks, const u32 block_bytes, const bool sign_values) noexcept {
    const std::size_t values_per_block = (static_cast<std::size_t>(block_bytes) * 8U) / Bits;
    for (u32 block = 0; block < blocks; ++block) {
        const u8* block_input = input + static_cast<std::size_t>(block) * block_bytes;
        FloatT* block_output = output + static_cast<std::size_t>(block) * values_per_block;
        std::size_t value = 0;
        const float32x4_t scale_f32 = [&] {
            if constexpr (std::is_same_v<FloatT, float>) return vdupq_n_f32(scale);
            else return vdupq_n_f32(0.0F);
        }();
        const float64x2_t scale_f64 = [&] {
            if constexpr (std::is_same_v<FloatT, double>) return vdupq_n_f64(scale);
            else return vdupq_n_f64(0.0);
        }();
        for (; value + 4U <= values_per_block; value += 4U) {
            const uint32x4_t raw = neon_register::unpack_four<Bits>(block_input, block_bytes, value);
            if constexpr (std::is_same_v<FloatT, float>) {
                const float32x4_t numeric = sign_values ? vcvtq_f32_s32(interpret_signed<Bits>(raw))
                                                        : vcvtq_f32_u32(raw);
                vst1q_f32(block_output + value, vmulq_f32(numeric, scale_f32));
            } else {
                const uint32x2_t low = vget_low_u32(raw);
                const uint32x2_t high = vget_high_u32(raw);
                const float64x2_t numeric_low = sign_values
                    ? neon_register::to_f64<detail::SignedQuantizedValue>(vreinterpret_u32_s32(vget_low_s32(interpret_signed<Bits>(raw))))
                    : neon_register::to_f64<detail::RawPackedValue>(low);
                const float64x2_t numeric_high = sign_values
                    ? neon_register::to_f64<detail::SignedQuantizedValue>(vreinterpret_u32_s32(vget_high_s32(interpret_signed<Bits>(raw))))
                    : neon_register::to_f64<detail::RawPackedValue>(high);
                vst1q_f64(block_output + value, vmulq_f64(numeric_low, scale_f64));
                vst1q_f64(block_output + value + 2U, vmulq_f64(numeric_high, scale_f64));
            }
        }
        for (; value < values_per_block; ++value) {
            const u32 raw = neon_register::unpack_one<Bits>(block_input, block_bytes, value);
            if (sign_values) block_output[value] = detail::dequantize_scalar(detail::sign_extend<Bits>(raw), scale);
            else block_output[value] = detail::dequantize_scalar(raw, scale);
        }
    }
}

template <typename FloatT, unsigned Bits>
pernix_status dispatch_compress_bits(const u32 block_bytes, const FloatT* input,
                                     const FloatT inverse_scale, u8* output, const u32 blocks) noexcept {
    switch (block_bytes) {
        case 64: case 128: case 256: case 512: case 1024:
            compress_blocks<Bits>(input, inverse_scale, output, blocks, block_bytes);
            return PERNIX_STATUS_OK;
        default: return PERNIX_STATUS_INVALID_ARGUMENT;
    }
}

template <typename FloatT>
pernix_status compress_width(const u8 bits, const u32 block_bytes, const FloatT* input,
                             const FloatT inverse_scale, u8* output, const u32 blocks) noexcept {
#define PERNIX_NEON_COMPRESS_CASE(BITS) case BITS: return dispatch_compress_bits<FloatT, BITS>(block_bytes, input, inverse_scale, output, blocks)
    switch (bits) {
        PERNIX_NEON_COMPRESS_CASE(1); PERNIX_NEON_COMPRESS_CASE(2); PERNIX_NEON_COMPRESS_CASE(3); PERNIX_NEON_COMPRESS_CASE(4);
        PERNIX_NEON_COMPRESS_CASE(5); PERNIX_NEON_COMPRESS_CASE(6); PERNIX_NEON_COMPRESS_CASE(7); PERNIX_NEON_COMPRESS_CASE(8);
        PERNIX_NEON_COMPRESS_CASE(9); PERNIX_NEON_COMPRESS_CASE(10); PERNIX_NEON_COMPRESS_CASE(11); PERNIX_NEON_COMPRESS_CASE(12);
        PERNIX_NEON_COMPRESS_CASE(13); PERNIX_NEON_COMPRESS_CASE(14); PERNIX_NEON_COMPRESS_CASE(15); PERNIX_NEON_COMPRESS_CASE(16);
        PERNIX_NEON_COMPRESS_CASE(17); PERNIX_NEON_COMPRESS_CASE(18); PERNIX_NEON_COMPRESS_CASE(19); PERNIX_NEON_COMPRESS_CASE(20);
        PERNIX_NEON_COMPRESS_CASE(21); PERNIX_NEON_COMPRESS_CASE(22); PERNIX_NEON_COMPRESS_CASE(23); PERNIX_NEON_COMPRESS_CASE(24);
        PERNIX_NEON_COMPRESS_CASE(25); PERNIX_NEON_COMPRESS_CASE(26); PERNIX_NEON_COMPRESS_CASE(27); PERNIX_NEON_COMPRESS_CASE(28);
        PERNIX_NEON_COMPRESS_CASE(29); PERNIX_NEON_COMPRESS_CASE(30); PERNIX_NEON_COMPRESS_CASE(31); PERNIX_NEON_COMPRESS_CASE(32);
        default: return PERNIX_STATUS_INVALID_ARGUMENT;
    }
#undef PERNIX_NEON_COMPRESS_CASE
}

template <typename FloatT, unsigned Bits>
pernix_status dispatch_decompress_bits(const u32 block_bytes, const u8* input, const FloatT scale,
                                       FloatT* output, const u32 blocks, const bool sign_values) noexcept {
    switch (block_bytes) {
        case 64: case 128: case 256: case 512: case 1024:
            decompress_blocks<Bits>(input, scale, output, blocks, block_bytes, sign_values);
            return PERNIX_STATUS_OK;
        default: return PERNIX_STATUS_INVALID_ARGUMENT;
    }
}

template <typename FloatT>
pernix_status decompress_width(const u8 bits, const u32 block_bytes, const u8* input, const FloatT scale,
                               FloatT* output, const u32 blocks, const bool sign_values) noexcept {
#define PERNIX_NEON_DECOMPRESS_CASE(BITS) case BITS: return dispatch_decompress_bits<FloatT, BITS>(block_bytes, input, scale, output, blocks, sign_values)
    switch (bits) {
        PERNIX_NEON_DECOMPRESS_CASE(1); PERNIX_NEON_DECOMPRESS_CASE(2); PERNIX_NEON_DECOMPRESS_CASE(3); PERNIX_NEON_DECOMPRESS_CASE(4);
        PERNIX_NEON_DECOMPRESS_CASE(5); PERNIX_NEON_DECOMPRESS_CASE(6); PERNIX_NEON_DECOMPRESS_CASE(7); PERNIX_NEON_DECOMPRESS_CASE(8);
        PERNIX_NEON_DECOMPRESS_CASE(9); PERNIX_NEON_DECOMPRESS_CASE(10); PERNIX_NEON_DECOMPRESS_CASE(11); PERNIX_NEON_DECOMPRESS_CASE(12);
        PERNIX_NEON_DECOMPRESS_CASE(13); PERNIX_NEON_DECOMPRESS_CASE(14); PERNIX_NEON_DECOMPRESS_CASE(15); PERNIX_NEON_DECOMPRESS_CASE(16);
        PERNIX_NEON_DECOMPRESS_CASE(17); PERNIX_NEON_DECOMPRESS_CASE(18); PERNIX_NEON_DECOMPRESS_CASE(19); PERNIX_NEON_DECOMPRESS_CASE(20);
        PERNIX_NEON_DECOMPRESS_CASE(21); PERNIX_NEON_DECOMPRESS_CASE(22); PERNIX_NEON_DECOMPRESS_CASE(23); PERNIX_NEON_DECOMPRESS_CASE(24);
        PERNIX_NEON_DECOMPRESS_CASE(25); PERNIX_NEON_DECOMPRESS_CASE(26); PERNIX_NEON_DECOMPRESS_CASE(27); PERNIX_NEON_DECOMPRESS_CASE(28);
        PERNIX_NEON_DECOMPRESS_CASE(29); PERNIX_NEON_DECOMPRESS_CASE(30); PERNIX_NEON_DECOMPRESS_CASE(31); PERNIX_NEON_DECOMPRESS_CASE(32);
        default: return PERNIX_STATUS_INVALID_ARGUMENT;
    }
#undef PERNIX_NEON_DECOMPRESS_CASE
}

}  // namespace

pernix_status neon_neon_compress_f32(const u8 bits, const u32 block_bytes, const f32* input, const f32 inverse_scale,
                                      u8* output, const u32 blocks) noexcept {
    return compress_width(bits, block_bytes, input, inverse_scale, output, blocks);
}
pernix_status neon_neon_compress_f64(const u8 bits, const u32 block_bytes, const f64* input, const f64 inverse_scale,
                                      u8* output, const u32 blocks) noexcept {
    return compress_width(bits, block_bytes, input, inverse_scale, output, blocks);
}
pernix_status neon_neon_decompress_f32(const u8 bits, const u32 block_bytes, const u8* input, const f32 scale,
                                        f32* output, const u32 blocks, const bool sign_values) noexcept {
    return decompress_width(bits, block_bytes, input, scale, output, blocks, sign_values);
}
pernix_status neon_neon_decompress_f64(const u8 bits, const u32 block_bytes, const u8* input, const f64 scale,
                                        f64* output, const u32 blocks, const bool sign_values) noexcept {
    return decompress_width(bits, block_bytes, input, scale, output, blocks, sign_values);
}

}  // namespace pernix::internal::arm_fusion
