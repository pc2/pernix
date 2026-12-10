#ifndef PERNIX_FALLBACK_SCALAR_DECOMPRESSION_H
#define PERNIX_FALLBACK_SCALAR_DECOMPRESSION_H

#include <pernix/detail/scalar_codec.hpp>
#include <pernix/fallback/common.h>

#include <span>
#include <type_traits>

namespace pernix {
namespace internal {
template <typename T, u8 BIT_WIDTH, bool SIGN_VALUES = true, typename FloatT>
    requires(BIT_WIDTH >= 1 && BIT_WIDTH <= 32 && std::is_integral_v<T> && std::is_unsigned_v<T> && std::is_floating_point_v<FloatT>)
__always_inline void unpack_and_dequantize_fallback_inner(const std::span<const u8> input, const u8 bit_offset, const u32 elements,
                                                          const FloatT scale, const std::span<FloatT> output) {
    if (bit_offset != 0) {
        return;
    }
    detail::scalar::decompress_block_unchecked<BIT_WIDTH, SIGN_VALUES>(input, scale, output.first(elements));
}

template <u8 BIT_WIDTH, bool SIGN_VALUES = true, typename FloatT>
    requires(BIT_WIDTH >= 1 && BIT_WIDTH <= 32 && std::is_floating_point_v<FloatT>)
__always_inline void unpack_and_dequantize_fallback(const std::span<const u8> input, const u32 elements, const FloatT scale,
                                                    const std::span<FloatT> output) {
    if constexpr (BIT_WIDTH <= 8) {
        unpack_and_dequantize_fallback_inner<u8, BIT_WIDTH, SIGN_VALUES>(input, 0, elements, scale, output);
    } else if constexpr (BIT_WIDTH <= 16) {
        unpack_and_dequantize_fallback_inner<u16, BIT_WIDTH, SIGN_VALUES>(input, 0, elements, scale, output);
    } else {
        unpack_and_dequantize_fallback_inner<u32, BIT_WIDTH, SIGN_VALUES>(input, 0, elements, scale, output);
    }
}
}  // namespace internal

template <u8 BIT_WIDTH, bool SIGN_VALUES = true, u32 BLOCK_SIZE, typename FloatT>
    requires(BIT_WIDTH >= 1 && BIT_WIDTH <= 32 && std::is_floating_point_v<FloatT> && detail::is_valid_block_size(BLOCK_SIZE))
int decompress_block_fallback(const std::span<const u8> input, const FloatT scale, const std::span<FloatT> output) {
    using Layout = detail::BlockLayout<BIT_WIDTH, BLOCK_SIZE>;
    const auto status = detail::validate_decompress_spans(BIT_WIDTH, BLOCK_SIZE, input, output, 1);
    if (status != PERNIX_STATUS_OK || !detail::is_valid_scale(scale)) {
        return status != PERNIX_STATUS_OK ? status : PERNIX_STATUS_INVALID_ARGUMENT;
    }
    detail::scalar::decompress_block_unchecked<BIT_WIDTH, SIGN_VALUES>(input.first(Layout::bytes), scale,
                                                                         output.first(Layout::values));
    return PERNIX_STATUS_OK;
}

template <u8 BIT_WIDTH, bool SIGN_VALUES = true, u32 BLOCK_SIZE, typename FloatT>
    requires(BIT_WIDTH >= 1 && BIT_WIDTH <= 32 && std::is_floating_point_v<FloatT> && detail::is_valid_block_size(BLOCK_SIZE))
int decompress_block_fallback(const void* __restrict__ input_ptr, const FloatT scale, void* __restrict__ output_ptr) {
    using Layout = detail::BlockLayout<BIT_WIDTH, BLOCK_SIZE>;
    if (input_ptr == nullptr || output_ptr == nullptr) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }
    const auto input = std::span<const u8, Layout::bytes>(static_cast<const u8*>(input_ptr), Layout::bytes);
    const auto output = std::span<FloatT, Layout::values>(static_cast<FloatT*>(output_ptr), Layout::values);
    return decompress_block_fallback<BIT_WIDTH, SIGN_VALUES, BLOCK_SIZE, FloatT>(input, scale, output);
}

template <u8 BIT_WIDTH, bool SIGN_VALUES = true, u32 BLOCK_SIZE, typename FloatT>
    requires(BIT_WIDTH >= 1 && BIT_WIDTH <= 32 && std::is_floating_point_v<FloatT> && detail::is_valid_block_size(BLOCK_SIZE))
int decompress_blocks_fallback(const std::span<const u8> input, const FloatT scale, const std::span<FloatT> output,
                               const u32 blocks) {
    using Layout = detail::BlockLayout<BIT_WIDTH, BLOCK_SIZE>;
    const auto status = detail::validate_decompress_spans(BIT_WIDTH, BLOCK_SIZE, input, output, blocks);
    if (status != PERNIX_STATUS_OK || !detail::is_valid_scale(scale)) {
        return status != PERNIX_STATUS_OK ? status : PERNIX_STATUS_INVALID_ARGUMENT;
    }
    for (u32 block = 0; block < blocks; ++block) {
        const usize value_offset = static_cast<usize>(block) * Layout::values;
        const usize byte_offset  = static_cast<usize>(block) * Layout::bytes;
        detail::scalar::decompress_block_unchecked<BIT_WIDTH, SIGN_VALUES>(input.subspan(byte_offset, Layout::bytes), scale,
                                                                            output.subspan(value_offset, Layout::values));
    }
    return PERNIX_STATUS_OK;
}

template <u8 BIT_WIDTH, bool SIGN_VALUES = true, u32 BLOCK_SIZE, typename FloatT>
    requires(BIT_WIDTH >= 1 && BIT_WIDTH <= 32 && std::is_floating_point_v<FloatT> && detail::is_valid_block_size(BLOCK_SIZE))
int decompress_blocks_fallback(const void* __restrict__ input_ptr, const FloatT scale, void* __restrict__ output_ptr,
                               const u32 blocks) {
    using Layout = detail::BlockLayout<BIT_WIDTH, BLOCK_SIZE>;
    usize output_values = 0;
    usize input_bytes   = 0;
    if (input_ptr == nullptr || output_ptr == nullptr ||
        !detail::checked_batch_sizes(BLOCK_SIZE, static_cast<u32>(Layout::values), blocks, output_values, input_bytes)) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }
    const auto input = std::span<const u8>(static_cast<const u8*>(input_ptr), input_bytes);
    const auto output = std::span<FloatT>(static_cast<FloatT*>(output_ptr), output_values);
    return decompress_blocks_fallback<BIT_WIDTH, SIGN_VALUES, BLOCK_SIZE, FloatT>(input, scale, output, blocks);
}
}  // namespace pernix

#endif  // PERNIX_FALLBACK_SCALAR_DECOMPRESSION_H
