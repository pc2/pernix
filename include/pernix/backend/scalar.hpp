#ifndef PERNIX_BACKEND_SCALAR_HPP
#define PERNIX_BACKEND_SCALAR_HPP

#include <pernix/backend.hpp>
#include <pernix/detail/validation.hpp>
#include <pernix/fallback/scalar_compression.h>
#include <pernix/fallback/scalar_decompression.h>

#include <span>
#include <type_traits>

namespace pernix::detail {
template <>
struct backend_implementation<backend::Scalar> {
    template <unsigned Bits, usize BlockBytes, typename FloatT>
    static pernix_status compress_block(const std::span<const FloatT> input, const FloatT inverse_scale, const std::span<u8> output) {
        using Layout      = BlockLayout<Bits, BlockBytes>;
        const auto status = validate_compress_spans(static_cast<u8>(Bits), static_cast<u32>(BlockBytes), input, output, 1);
        if (status != PERNIX_STATUS_OK || !is_valid_scale(inverse_scale)) {
            return status != PERNIX_STATUS_OK ? status : PERNIX_STATUS_INVALID_ARGUMENT;
        }

        const std::span<const FloatT, Layout::values> block_input(input.data(), Layout::values);
        const std::span<u8, Layout::bytes> block_output(output.data(), Layout::bytes);
        return static_cast<pernix_status>(compress_block_fallback<Bits, BlockBytes, FloatT>(block_input, inverse_scale, block_output));
    }

    template <unsigned Bits, usize BlockBytes, typename FloatT>
    static pernix_status compress_blocks(const std::span<const FloatT> input, const FloatT inverse_scale, const std::span<u8> output,
                                         const u32 blocks) {
        const auto status = validate_compress_spans(static_cast<u8>(Bits), static_cast<u32>(BlockBytes), input, output, blocks);
        if (status != PERNIX_STATUS_OK || !is_valid_scale(inverse_scale)) {
            return status != PERNIX_STATUS_OK ? status : PERNIX_STATUS_INVALID_ARGUMENT;
        }
        return static_cast<pernix_status>(compress_blocks_fallback<Bits, BlockBytes, FloatT>(input, inverse_scale, output, blocks));
    }

    template <unsigned Bits, usize BlockBytes, typename FloatT>
    static pernix_status decompress_block(const std::span<const u8> input, const FloatT scale, const std::span<FloatT> output,
                                          const bool sign_values) {
        using Layout      = BlockLayout<Bits, BlockBytes>;
        const auto status = validate_decompress_spans(static_cast<u8>(Bits), static_cast<u32>(BlockBytes), input, output, 1);
        if (status != PERNIX_STATUS_OK || !is_valid_scale(scale)) {
            return status != PERNIX_STATUS_OK ? status : PERNIX_STATUS_INVALID_ARGUMENT;
        }

        const std::span<const u8, Layout::bytes> block_input(input.data(), Layout::bytes);
        const std::span<FloatT, Layout::values> block_output(output.data(), Layout::values);
        const int result = sign_values ? decompress_block_fallback<Bits, true, BlockBytes, FloatT>(block_input, scale, block_output)
                                       : decompress_block_fallback<Bits, false, BlockBytes, FloatT>(block_input, scale, block_output);
        return static_cast<pernix_status>(result);
    }

    template <unsigned Bits, usize BlockBytes, typename FloatT>
    static pernix_status decompress_blocks(const std::span<const u8> input, const FloatT scale, const std::span<FloatT> output,
                                           const u32 blocks, const bool sign_values) {
        const auto status = validate_decompress_spans(static_cast<u8>(Bits), static_cast<u32>(BlockBytes), input, output, blocks);
        if (status != PERNIX_STATUS_OK || !is_valid_scale(scale)) {
            return status != PERNIX_STATUS_OK ? status : PERNIX_STATUS_INVALID_ARGUMENT;
        }
        const int result = sign_values ? decompress_blocks_fallback<Bits, true, BlockBytes, FloatT>(input, scale, output, blocks)
                                       : decompress_blocks_fallback<Bits, false, BlockBytes, FloatT>(input, scale, output, blocks);
        return static_cast<pernix_status>(result);
    }
};
}  // namespace pernix::detail

#endif  // PERNIX_BACKEND_SCALAR_HPP
