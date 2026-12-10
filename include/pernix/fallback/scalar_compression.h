#ifndef PERNIX_FALLBACK_SCALAR_COMPRESSION_H
#define PERNIX_FALLBACK_SCALAR_COMPRESSION_H

#include <pernix/detail/scalar_codec.hpp>
#include <pernix/fallback/common.h>

#include <span>
#include <type_traits>

namespace pernix {
namespace internal {
template <typename T, u8 BIT_WIDTH, typename FloatT>
    requires(BIT_WIDTH >= 1 && BIT_WIDTH <= 32 && std::is_integral_v<T> && std::is_unsigned_v<T> && std::is_floating_point_v<FloatT>)
__always_inline void quantize_and_pack_fallback_inner(const std::span<const FloatT> input, const FloatT scale, const u32 elements,
                                                      const u8 bit_offset, const std::span<u8> destination) {
    if (bit_offset != 0) {
        return;
    }
    detail::scalar::BitWriter<BIT_WIDTH> writer(destination);
    for (usize index = 0; index < elements; ++index) {
        const i32 quantized = detail::quantize_scalar<BIT_WIDTH>(input[index], scale);
        if (!writer.push(static_cast<u32>(quantized))) {
            return;
        }
    }
    static_cast<void>(writer.finish());
}

template <u8 BIT_WIDTH, typename FloatT>
    requires(BIT_WIDTH >= 1 && BIT_WIDTH <= 32 && std::is_floating_point_v<FloatT>)
__always_inline void quantize_and_pack_fallback(const std::span<const FloatT> input, const FloatT scale, const u32 elements,
                                                const std::span<u8> destination) {
    if constexpr (BIT_WIDTH <= 8) {
        quantize_and_pack_fallback_inner<u8, BIT_WIDTH>(input, scale, elements, 0, destination);
    } else if constexpr (BIT_WIDTH <= 16) {
        quantize_and_pack_fallback_inner<u16, BIT_WIDTH>(input, scale, elements, 0, destination);
    } else {
        quantize_and_pack_fallback_inner<u32, BIT_WIDTH>(input, scale, elements, 0, destination);
    }
}
}  // namespace internal

template <u8 BIT_WIDTH, u32 BLOCK_SIZE, typename FloatT>
    requires(BIT_WIDTH >= 1 && BIT_WIDTH <= 32 && std::is_floating_point_v<FloatT> && detail::is_valid_block_size(BLOCK_SIZE))
int compress_block_fallback(const std::span<const FloatT> input, const FloatT scale, const std::span<u8> destination) {
    using Layout = detail::BlockLayout<BIT_WIDTH, BLOCK_SIZE>;
    const auto status = detail::validate_compress_spans(BIT_WIDTH, BLOCK_SIZE, input, destination, 1);
    if (status != PERNIX_STATUS_OK || !detail::is_valid_scale(scale)) {
        return status != PERNIX_STATUS_OK ? status : PERNIX_STATUS_INVALID_ARGUMENT;
    }
    detail::scalar::compress_block_unchecked<BIT_WIDTH>(input.first(Layout::values), scale, destination.first(Layout::bytes));
    return PERNIX_STATUS_OK;
}

template <u8 BIT_WIDTH, u32 BLOCK_SIZE, typename FloatT>
    requires(BIT_WIDTH >= 1 && BIT_WIDTH <= 32 && std::is_floating_point_v<FloatT> && detail::is_valid_block_size(BLOCK_SIZE))
int compress_block_fallback(const void* __restrict__ input_ptr, const FloatT scale, void* __restrict__ output_ptr) {
    using Layout = detail::BlockLayout<BIT_WIDTH, BLOCK_SIZE>;
    if (input_ptr == nullptr || output_ptr == nullptr) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }
    const auto input = std::span<const FloatT, Layout::values>(static_cast<const FloatT*>(input_ptr), Layout::values);
    const auto output = std::span<u8, Layout::bytes>(static_cast<u8*>(output_ptr), Layout::bytes);
    return compress_block_fallback<BIT_WIDTH, BLOCK_SIZE, FloatT>(input, scale, output);
}

template <u8 BIT_WIDTH, u32 BLOCK_SIZE, typename FloatT>
    requires(BIT_WIDTH >= 1 && BIT_WIDTH <= 32 && std::is_floating_point_v<FloatT> && detail::is_valid_block_size(BLOCK_SIZE))
int compress_blocks_fallback(const std::span<const FloatT> input, const FloatT scale, const std::span<u8> destination,
                             const u32 blocks) {
    using Layout = detail::BlockLayout<BIT_WIDTH, BLOCK_SIZE>;
    const auto status = detail::validate_compress_spans(BIT_WIDTH, BLOCK_SIZE, input, destination, blocks);
    if (status != PERNIX_STATUS_OK || !detail::is_valid_scale(scale)) {
        return status != PERNIX_STATUS_OK ? status : PERNIX_STATUS_INVALID_ARGUMENT;
    }
    for (u32 block = 0; block < blocks; ++block) {
        const usize value_offset = static_cast<usize>(block) * Layout::values;
        const usize byte_offset  = static_cast<usize>(block) * Layout::bytes;
        detail::scalar::compress_block_unchecked<BIT_WIDTH>(input.subspan(value_offset, Layout::values), scale,
                                                              destination.subspan(byte_offset, Layout::bytes));
    }
    return PERNIX_STATUS_OK;
}

template <u8 BIT_WIDTH, u32 BLOCK_SIZE, typename FloatT>
    requires(BIT_WIDTH >= 1 && BIT_WIDTH <= 32 && std::is_floating_point_v<FloatT> && detail::is_valid_block_size(BLOCK_SIZE))
int compress_blocks_fallback(const void* __restrict__ input_ptr, const FloatT scale, void* __restrict__ output_ptr,
                             const u32 blocks) {
    using Layout = detail::BlockLayout<BIT_WIDTH, BLOCK_SIZE>;
    usize input_values = 0;
    usize output_bytes = 0;
    if (input_ptr == nullptr || output_ptr == nullptr ||
        !detail::checked_batch_sizes(BLOCK_SIZE, static_cast<u32>(Layout::values), blocks, input_values, output_bytes)) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }
    const auto input = std::span<const FloatT>(static_cast<const FloatT*>(input_ptr), input_values);
    const auto output = std::span<u8>(static_cast<u8*>(output_ptr), output_bytes);
    return compress_blocks_fallback<BIT_WIDTH, BLOCK_SIZE, FloatT>(input, scale, output, blocks);
}
}  // namespace pernix

#endif  // PERNIX_FALLBACK_SCALAR_COMPRESSION_H
