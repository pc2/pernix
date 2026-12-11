#ifndef PERNIX_BENCHMARKS_OPERATIONS_PIPELINE_SUPPORT_HPP
#define PERNIX_BENCHMARKS_OPERATIONS_PIPELINE_SUPPORT_HPP

#include <pernix/pernix.hpp>

#include <array>
#include <cstddef>
#include <span>
#include <type_traits>
#include <utility>

namespace pernix::benchmarks::pipeline_support {
template <typename FloatT>
using CompressFunction = pernix_status (*)(std::span<const FloatT>, FloatT, std::span<u8>);

template <typename FloatT>
using CompressBatchFunction = pernix_status (*)(std::span<const FloatT>, FloatT, std::span<u8>, u32);
template <typename FloatT>
using CompressParallelFunction = pernix_status (*)(std::span<const FloatT>, FloatT, std::span<u8>, u32, execution::OpenMP,
                                                    execution::Report*);
template <typename FloatT>
using CompressSequentialFunction = pernix_status (*)(std::span<const FloatT>, FloatT, std::span<u8>, u32, execution::Sequential,
                                                      execution::Report*);

template <typename FloatT>
using DecompressFunction = pernix_status (*)(std::span<const u8>, FloatT, std::span<FloatT>, bool);

template <typename FloatT>
using DecompressBatchFunction = pernix_status (*)(std::span<const u8>, FloatT, std::span<FloatT>, u32, bool);
template <typename FloatT>
using DecompressParallelFunction = pernix_status (*)(std::span<const u8>, FloatT, std::span<FloatT>, u32, bool, execution::OpenMP,
                                                      execution::Report*);
template <typename FloatT>
using DecompressSequentialFunction = pernix_status (*)(std::span<const u8>, FloatT, std::span<FloatT>, u32, bool, execution::Sequential,
                                                        execution::Report*);

template <typename FloatT>
struct StagedPipelineFunctions {
    CompressFunction<FloatT> compress_kernel;
    CompressFunction<FloatT> compress_api;
    CompressBatchFunction<FloatT> compress_batch_kernel;
    CompressBatchFunction<FloatT> compress_batch_api;
    CompressParallelFunction<FloatT> compress_parallel_api;
    CompressSequentialFunction<FloatT> compress_sequential_api;
    DecompressFunction<FloatT> decompress_kernel;
    DecompressFunction<FloatT> decompress_api;
    DecompressBatchFunction<FloatT> decompress_batch_kernel;
    DecompressBatchFunction<FloatT> decompress_batch_api;
    DecompressParallelFunction<FloatT> decompress_parallel_api;
    DecompressSequentialFunction<FloatT> decompress_sequential_api;
};

template <unsigned Bits, std::size_t BlockBytes, typename FloatT>
void compress_unchecked(const std::span<const FloatT> input, const FloatT inverse_scale, const std::span<u8> output) noexcept {
    using Layout = detail::BlockLayout<Bits, BlockBytes>;
    alignas(64) std::array<detail::SignedQuantizedValue, Layout::values> quantized{};
    detail::backend_implementation<backend::Scalar>::template quantize_unchecked<Bits>(
        input.first(Layout::values), inverse_scale, std::span<detail::SignedQuantizedValue>(quantized));
    detail::backend_implementation<backend::Scalar>::template pack_unchecked<Bits, BlockBytes>(
        std::span<const detail::SignedQuantizedValue>(quantized), output.first(Layout::bytes));
}

template <unsigned Bits, std::size_t BlockBytes, typename FloatT>
pernix_status compress_kernel(const std::span<const FloatT> input, const FloatT inverse_scale, const std::span<u8> output) noexcept {
    using Layout = detail::BlockLayout<Bits, BlockBytes>;
    if (input.size() < Layout::values || output.size() < Layout::bytes) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }
    compress_unchecked<Bits, BlockBytes>(input, inverse_scale, output);
    return PERNIX_STATUS_OK;
}

template <unsigned Bits, std::size_t BlockBytes, typename FloatT>
pernix_status compress_api(const std::span<const FloatT> input, const FloatT inverse_scale, const std::span<u8> output) {
    using Pipeline = pernix::Pipeline<backend::Scalar, Bits, BlockBytes, FloatT>;
    using Staged = typename Pipeline::StagedCompressor;
    return Staged::compress(input, inverse_scale, output);
}

template <unsigned Bits, std::size_t BlockBytes, typename FloatT>
pernix_status compress_batch_kernel(const std::span<const FloatT> input, const FloatT inverse_scale, const std::span<u8> output,
                                    const u32 blocks) noexcept {
    using Layout = detail::BlockLayout<Bits, BlockBytes>;
    for (u32 block = 0; block < blocks; ++block) {
        compress_unchecked<Bits, BlockBytes>(input.subspan(static_cast<std::size_t>(block) * Layout::values, Layout::values), inverse_scale,
                                             output.subspan(static_cast<std::size_t>(block) * Layout::bytes, Layout::bytes));
    }
    return PERNIX_STATUS_OK;
}

template <unsigned Bits, std::size_t BlockBytes, typename FloatT>
pernix_status compress_batch_api(const std::span<const FloatT> input, const FloatT inverse_scale, const std::span<u8> output,
                                 const u32 blocks) {
    using Pipeline = pernix::Pipeline<backend::Scalar, Bits, BlockBytes, FloatT>;
    using Staged = typename Pipeline::StagedCompressor;
    return Staged::compress_blocks(input, inverse_scale, output, blocks);
}

template <unsigned Bits, std::size_t BlockBytes, typename FloatT, typename Policy>
pernix_status compress_parallel_api(const std::span<const FloatT> input, const FloatT inverse_scale, const std::span<u8> output,
                                     const u32 blocks, Policy policy, execution::Report* report) {
    using Staged = typename pernix::Pipeline<backend::Scalar, Bits, BlockBytes, FloatT>::StagedCompressor;
    return Staged::compress_blocks(input, inverse_scale, output, blocks, policy, report);
}

template <unsigned Bits, std::size_t BlockBytes, typename FloatT>
void decompress_unchecked(const std::span<const u8> input, const FloatT scale, const std::span<FloatT> output,
                          const bool sign_values) noexcept {
    using Layout = detail::BlockLayout<Bits, BlockBytes>;
    alignas(64) std::array<detail::RawPackedValue, Layout::values> unpacked{};
    detail::backend_implementation<backend::Scalar>::template unpack_unchecked<Bits, BlockBytes>(
        input.first(Layout::bytes), std::span<detail::RawPackedValue>(unpacked));
    if (sign_values) {
        alignas(64) std::array<detail::SignedQuantizedValue, Layout::values> signed_values{};
        for (std::size_t index = 0; index < Layout::values; ++index) {
            signed_values[index] = detail::sign_extend<Bits>(unpacked[index]);
        }
        detail::backend_implementation<backend::Scalar>::template dequantize_unchecked<Bits>(
            std::span<const detail::SignedQuantizedValue>(signed_values), scale, output.first(Layout::values));
    } else {
        detail::backend_implementation<backend::Scalar>::template dequantize_unchecked<Bits>(
            std::span<const detail::RawPackedValue>(unpacked), scale, output.first(Layout::values));
    }
}

template <unsigned Bits, std::size_t BlockBytes, typename FloatT>
pernix_status decompress_kernel(const std::span<const u8> input, const FloatT scale, const std::span<FloatT> output,
                                const bool sign_values) noexcept {
    using Layout = detail::BlockLayout<Bits, BlockBytes>;
    if (input.size() < Layout::bytes || output.size() < Layout::values) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }
    decompress_unchecked<Bits, BlockBytes>(input, scale, output, sign_values);
    return PERNIX_STATUS_OK;
}

template <unsigned Bits, std::size_t BlockBytes, typename FloatT>
pernix_status decompress_api(const std::span<const u8> input, const FloatT scale, const std::span<FloatT> output,
                             const bool sign_values) {
    using Pipeline = pernix::Pipeline<backend::Scalar, Bits, BlockBytes, FloatT>;
    using Staged = typename Pipeline::StagedDecompressor;
    return Staged::decompress(input, scale, output, sign_values);
}

template <unsigned Bits, std::size_t BlockBytes, typename FloatT>
pernix_status decompress_batch_kernel(const std::span<const u8> input, const FloatT scale, const std::span<FloatT> output,
                                      const u32 blocks, const bool sign_values) noexcept {
    using Layout = detail::BlockLayout<Bits, BlockBytes>;
    for (u32 block = 0; block < blocks; ++block) {
        decompress_unchecked<Bits, BlockBytes>(input.subspan(static_cast<std::size_t>(block) * Layout::bytes, Layout::bytes), scale,
                                               output.subspan(static_cast<std::size_t>(block) * Layout::values, Layout::values), sign_values);
    }
    return PERNIX_STATUS_OK;
}

template <unsigned Bits, std::size_t BlockBytes, typename FloatT>
pernix_status decompress_batch_api(const std::span<const u8> input, const FloatT scale, const std::span<FloatT> output,
                                   const u32 blocks, const bool sign_values) {
    using Pipeline = pernix::Pipeline<backend::Scalar, Bits, BlockBytes, FloatT>;
    using Staged = typename Pipeline::StagedDecompressor;
    return Staged::decompress_blocks(input, scale, output, blocks, sign_values);
}

template <unsigned Bits, std::size_t BlockBytes, typename FloatT, typename Policy>
pernix_status decompress_parallel_api(const std::span<const u8> input, const FloatT scale, const std::span<FloatT> output,
                                       const u32 blocks, const bool sign_values, Policy policy, execution::Report* report) {
    using Staged = typename pernix::Pipeline<backend::Scalar, Bits, BlockBytes, FloatT>::StagedDecompressor;
    return Staged::decompress_blocks(input, scale, output, blocks, sign_values, policy, report);
}

template <typename FloatT, std::size_t BlockBytes, std::size_t... Indices>
constexpr auto make_block_pipeline_table(std::index_sequence<Indices...>) {
    return std::array<StagedPipelineFunctions<FloatT>, sizeof...(Indices)>{
        StagedPipelineFunctions<FloatT>{
            &compress_kernel<static_cast<unsigned>(Indices + 1U), BlockBytes, FloatT>,
            &compress_api<static_cast<unsigned>(Indices + 1U), BlockBytes, FloatT>,
            &compress_batch_kernel<static_cast<unsigned>(Indices + 1U), BlockBytes, FloatT>,
            &compress_batch_api<static_cast<unsigned>(Indices + 1U), BlockBytes, FloatT>,
            &compress_parallel_api<static_cast<unsigned>(Indices + 1U), BlockBytes, FloatT, execution::OpenMP>,
            &compress_parallel_api<static_cast<unsigned>(Indices + 1U), BlockBytes, FloatT, execution::Sequential>,
            &decompress_kernel<static_cast<unsigned>(Indices + 1U), BlockBytes, FloatT>,
            &decompress_api<static_cast<unsigned>(Indices + 1U), BlockBytes, FloatT>,
            &decompress_batch_kernel<static_cast<unsigned>(Indices + 1U), BlockBytes, FloatT>,
            &decompress_batch_api<static_cast<unsigned>(Indices + 1U), BlockBytes, FloatT>,
            &decompress_parallel_api<static_cast<unsigned>(Indices + 1U), BlockBytes, FloatT, execution::OpenMP>,
            &decompress_parallel_api<static_cast<unsigned>(Indices + 1U), BlockBytes, FloatT, execution::Sequential>}...};
}

template <typename FloatT, std::size_t BlockBytes>
const StagedPipelineFunctions<FloatT>* select_pipeline_width(const u8 bit_width) noexcept {
    static constexpr auto table = make_block_pipeline_table<FloatT, BlockBytes>(std::make_index_sequence<32>{});
    return bit_width >= 1 && bit_width <= table.size() ? &table[bit_width - 1U] : nullptr;
}

template <typename FloatT>
const StagedPipelineFunctions<FloatT>* select_staged_pipeline(const u8 bit_width, const u32 block_bytes) noexcept {
    switch (block_bytes) {
        case 64:
            return select_pipeline_width<FloatT, 64>(bit_width);
        case 128:
            return select_pipeline_width<FloatT, 128>(bit_width);
        case 256:
            return select_pipeline_width<FloatT, 256>(bit_width);
        case 512:
            return select_pipeline_width<FloatT, 512>(bit_width);
        case 1024:
            return select_pipeline_width<FloatT, 1024>(bit_width);
        default:
            return nullptr;
    }
}
}  // namespace pernix::benchmarks::pipeline_support

#endif  // PERNIX_BENCHMARKS_OPERATIONS_PIPELINE_SUPPORT_HPP
