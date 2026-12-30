#ifndef PERNIX_CUDA_PIPELINE_HPP
#define PERNIX_CUDA_PIPELINE_HPP

#include <pernix/cuda/operations.hpp>

#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace pernix::cuda {
namespace detail {
inline bool valid_rounding(const RoundingMode mode) noexcept {
    return mode == RoundingMode::NearestEven || mode == RoundingMode::Downward ||
           mode == RoundingMode::Upward || mode == RoundingMode::TowardZero;
}

template <typename FloatT>
inline bool valid_scale(const FloatT scale) noexcept {
    return std::isfinite(scale) && scale > FloatT{0};
}

inline bool aligned(const void* pointer, const std::size_t alignment) noexcept {
    return pointer == nullptr || reinterpret_cast<std::uintptr_t>(pointer) % alignment == 0;
}

inline bool checked_count(const std::size_t blocks, const unsigned bits, const unsigned block_bytes,
                          std::size_t& values, std::size_t& bytes) noexcept {
    if (bits == 0 || bits > 32 || !valid_block_bytes(block_bytes)) return false;
    const auto per_block = static_cast<std::size_t>(pernix::detail::elements_per_block(static_cast<u8>(bits), block_bytes));
    if (blocks != 0 && per_block > std::numeric_limits<std::size_t>::max() / blocks) return false;
    if (blocks != 0 && block_bytes > std::numeric_limits<std::size_t>::max() / blocks) return false;
    values = per_block * blocks;
    bytes = static_cast<std::size_t>(block_bytes) * blocks;
    return true;
}
}  // namespace detail

template <typename FloatT>
struct RuntimePipeline {
    static_assert(std::is_same_v<FloatT, float> || std::is_same_v<FloatT, double>);

    [[nodiscard]] static Status workspace_bytes(unsigned bits, unsigned block_bytes, std::size_t blocks,
                                                 std::size_t& bytes) noexcept {
        if (bits == 0 || bits > 32) return {StatusCode::UnsupportedBitWidth, cudaSuccess};
        if (!detail::valid_block_bytes(block_bytes)) return {StatusCode::UnsupportedBlockSize, cudaSuccess};
        std::size_t values = 0;
        std::size_t packed = 0;
        if (!detail::checked_count(blocks, bits, block_bytes, values, packed) ||
            values > std::numeric_limits<std::size_t>::max() / sizeof(std::uint32_t))
            return {StatusCode::InvalidArgument, cudaSuccess};
        bytes = values * sizeof(std::uint32_t);
        return {};
    }

    [[nodiscard]] static Status workspace_bytes(const PipelineStrategy strategy, const unsigned bits,
                                                 const unsigned block_bytes, const std::size_t blocks,
                                                 std::size_t& bytes) noexcept {
        if (strategy == PipelineStrategy::Staged)
            return workspace_bytes(bits, block_bytes, blocks, bytes);
        if (strategy != PipelineStrategy::Fused) return {StatusCode::InvalidArgument, cudaSuccess};
        if (bits == 0 || bits > 32) return {StatusCode::UnsupportedBitWidth, cudaSuccess};
        if (!detail::valid_block_bytes(block_bytes)) return {StatusCode::UnsupportedBlockSize, cudaSuccess};
        std::size_t values = 0;
        std::size_t packed = 0;
        if (!detail::checked_count(blocks, bits, block_bytes, values, packed))
            return {StatusCode::InvalidArgument, cudaSuccess};
        bytes = 0;
        return {};
    }

    [[nodiscard]] static Status compress(DeviceSpan<const FloatT> input, FloatT inverse_scale,
                                         DeviceSpan<std::uint8_t> output, DeviceSpan<std::byte> workspace,
                                         unsigned bits, unsigned block_bytes, std::size_t blocks,
                                         const Execution& execution,
                                         RoundingMode rounding = RoundingMode::NearestEven,
                                         PipelineStrategy strategy = PipelineStrategy::Staged) noexcept {
        std::size_t values = 0;
        std::size_t packed = 0;
        std::size_t scratch = 0;
        if (strategy != PipelineStrategy::Staged && strategy != PipelineStrategy::Fused)
            return {StatusCode::InvalidArgument, cudaSuccess};
        if (bits == 0 || bits > 32) return {StatusCode::UnsupportedBitWidth, cudaSuccess};
        if (!detail::valid_block_bytes(block_bytes)) return {StatusCode::UnsupportedBlockSize, cudaSuccess};
        if (!detail::checked_count(blocks, bits, block_bytes, values, packed) ||
            (strategy == PipelineStrategy::Staged &&
             values > std::numeric_limits<std::size_t>::max() / sizeof(std::int32_t)))
            return {StatusCode::InvalidArgument, cudaSuccess};
        scratch = strategy == PipelineStrategy::Staged ? values * sizeof(std::int32_t) : 0;
        if (!detail::valid_scale(inverse_scale) || !detail::valid_rounding(rounding))
            return {StatusCode::InvalidArgument, cudaSuccess};
        if (input.size() < values || output.size() < packed) return {StatusCode::BufferTooSmall, cudaSuccess};
        if (values != 0 && (input.data() == nullptr || output.data() == nullptr ||
                            !detail::aligned(input.data(), alignof(FloatT))))
            return {StatusCode::InvalidArgument, cudaSuccess};
        if (detail::spans_overlap(input, values, output, packed)) return {StatusCode::InvalidArgument, cudaSuccess};
        if (blocks == 0) return {};
        if (strategy == PipelineStrategy::Fused) {
            if constexpr (std::is_same_v<FloatT, float>)
                return detail::compress_fused_f32(input.data(), values, inverse_scale, output.data(), packed,
                                                  bits, block_bytes, rounding, execution);
            else
                return detail::compress_fused_f64(input.data(), values, inverse_scale, output.data(), packed,
                                                  bits, block_bytes, rounding, execution);
        }
        if (workspace.size() < scratch) return {StatusCode::ScratchTooSmall, cudaSuccess};
        if (workspace.data() == nullptr || !detail::aligned(workspace.data(), alignof(std::int32_t)))
            return {StatusCode::InvalidArgument, cudaSuccess};
        if (detail::spans_overlap(input, values, workspace, scratch) ||
            detail::spans_overlap(output, packed, workspace, scratch)) return {StatusCode::InvalidArgument, cudaSuccess};
        if constexpr (std::is_same_v<FloatT, float>)
            return detail::compress_f32(input.data(), values, inverse_scale, output.data(), workspace.data(), workspace.size(),
                                        bits, block_bytes, rounding, execution);
        else
            return detail::compress_f64(input.data(), values, inverse_scale, output.data(), workspace.data(), workspace.size(),
                                        bits, block_bytes, rounding, execution);
    }

    [[nodiscard]] static Status decompress(DeviceSpan<const std::uint8_t> input, FloatT scale,
                                            DeviceSpan<FloatT> output, DeviceSpan<std::byte> workspace,
                                            unsigned bits, unsigned block_bytes, std::size_t blocks,
                                            bool signed_values, const Execution& execution,
                                            RoundingMode rounding = RoundingMode::NearestEven,
                                            PipelineStrategy strategy = PipelineStrategy::Staged) noexcept {
        std::size_t values = 0;
        std::size_t packed = 0;
        std::size_t scratch = 0;
        if (strategy != PipelineStrategy::Staged && strategy != PipelineStrategy::Fused)
            return {StatusCode::InvalidArgument, cudaSuccess};
        if (bits == 0 || bits > 32) return {StatusCode::UnsupportedBitWidth, cudaSuccess};
        if (!detail::valid_block_bytes(block_bytes)) return {StatusCode::UnsupportedBlockSize, cudaSuccess};
        if (!detail::checked_count(blocks, bits, block_bytes, values, packed) ||
            (strategy == PipelineStrategy::Staged &&
             values > std::numeric_limits<std::size_t>::max() / sizeof(std::uint32_t)))
            return {StatusCode::InvalidArgument, cudaSuccess};
        scratch = strategy == PipelineStrategy::Staged ? values * sizeof(std::uint32_t) : 0;
        if (!detail::valid_scale(scale) || !detail::valid_rounding(rounding))
            return {StatusCode::InvalidArgument, cudaSuccess};
        if (input.size() < packed || output.size() < values) return {StatusCode::BufferTooSmall, cudaSuccess};
        if (values != 0 && (input.data() == nullptr || output.data() == nullptr ||
                            !detail::aligned(output.data(), alignof(FloatT))))
            return {StatusCode::InvalidArgument, cudaSuccess};
        if (detail::spans_overlap(input, packed, output, values)) return {StatusCode::InvalidArgument, cudaSuccess};
        if (blocks == 0) return {};
        if (strategy == PipelineStrategy::Fused) {
            if constexpr (std::is_same_v<FloatT, float>)
                return detail::decompress_fused_f32(input.data(), packed, scale, output.data(), bits,
                                                    block_bytes, signed_values, rounding, execution);
            else
                return detail::decompress_fused_f64(input.data(), packed, scale, output.data(), bits,
                                                    block_bytes, signed_values, rounding, execution);
        }
        if (workspace.size() < scratch) return {StatusCode::ScratchTooSmall, cudaSuccess};
        if (workspace.data() == nullptr || !detail::aligned(workspace.data(), alignof(std::uint32_t)))
            return {StatusCode::InvalidArgument, cudaSuccess};
        if (detail::spans_overlap(input, packed, workspace, scratch) ||
            detail::spans_overlap(output, values, workspace, scratch)) return {StatusCode::InvalidArgument, cudaSuccess};
        auto* raw = reinterpret_cast<std::uint32_t*>(workspace.data());
        if constexpr (std::is_same_v<FloatT, float>)
            return detail::decompress_f32(input.data(), packed, scale, output.data(), raw, workspace.size(),
                                          bits, block_bytes, signed_values, rounding, execution);
        else
            return detail::decompress_f64(input.data(), packed, scale, output.data(), raw, workspace.size(),
                                          bits, block_bytes, signed_values, rounding, execution);
    }

    [[nodiscard]] static Status compress_fused(DeviceSpan<const FloatT> input, FloatT inverse_scale,
                                               DeviceSpan<std::uint8_t> output, unsigned bits,
                                               unsigned block_bytes, std::size_t blocks,
                                               const Execution& execution,
                                               RoundingMode rounding = RoundingMode::NearestEven) noexcept {
        return compress(input, inverse_scale, output, DeviceSpan<std::byte>{}, bits, block_bytes, blocks,
                        execution, rounding, PipelineStrategy::Fused);
    }

    [[nodiscard]] static Status decompress_fused(DeviceSpan<const std::uint8_t> input, FloatT scale,
                                                 DeviceSpan<FloatT> output, unsigned bits,
                                                 unsigned block_bytes, std::size_t blocks, bool signed_values,
                                                 const Execution& execution,
                                                 RoundingMode rounding = RoundingMode::NearestEven) noexcept {
        return decompress(input, scale, output, DeviceSpan<std::byte>{}, bits, block_bytes, blocks,
                          signed_values, execution, rounding, PipelineStrategy::Fused);
    }
};

template <unsigned Bits, unsigned BlockBytes, typename FloatT>
struct StagedPipeline {
    static_assert(Bits >= pernix::detail::min_bit_width && Bits <= pernix::detail::max_bit_width);
    static_assert(detail::valid_block_bytes(BlockBytes));
    static_assert(std::is_same_v<FloatT, float> || std::is_same_v<FloatT, double>);

    [[nodiscard]] static Status compression_workspace_bytes(std::size_t blocks, std::size_t& bytes) noexcept {
        std::size_t values = 0;
        std::size_t packed = 0;
        if (!detail::checked_count(blocks, Bits, BlockBytes, values, packed) ||
            values > std::numeric_limits<std::size_t>::max() / sizeof(std::int32_t))
            return {StatusCode::InvalidArgument, cudaSuccess};
        bytes = values * sizeof(std::int32_t);
        return {};
    }

    [[nodiscard]] static Status decompression_workspace_bytes(std::size_t blocks, std::size_t& bytes) noexcept {
        std::size_t values = 0;
        std::size_t packed = 0;
        if (!detail::checked_count(blocks, Bits, BlockBytes, values, packed) ||
            values > std::numeric_limits<std::size_t>::max() / sizeof(std::uint32_t))
            return {StatusCode::InvalidArgument, cudaSuccess};
        bytes = values * sizeof(std::uint32_t);
        return {};
    }

    [[nodiscard]] static Status compress(DeviceSpan<const FloatT> input, FloatT inverse_scale,
                                         DeviceSpan<std::uint8_t> output, DeviceSpan<std::byte> workspace,
                                         std::size_t blocks, const Execution& execution,
                                         RoundingMode rounding = RoundingMode::NearestEven) noexcept {
        std::size_t needed_workspace = 0;
        const auto size_status = compression_workspace_bytes(blocks, needed_workspace);
        if (!size_status) return size_status;
        std::size_t values = 0;
        std::size_t packed = 0;
        if (!detail::checked_count(blocks, Bits, BlockBytes, values, packed)) return {StatusCode::InvalidArgument, cudaSuccess};
        if (!detail::valid_scale(inverse_scale) || !detail::valid_rounding(rounding))
            return {StatusCode::InvalidArgument, cudaSuccess};
        if (input.size() < values || output.size() < packed) return {StatusCode::BufferTooSmall, cudaSuccess};
        if (workspace.size() < needed_workspace) return {StatusCode::ScratchTooSmall, cudaSuccess};
        if (values != 0 && (input.data() == nullptr || output.data() == nullptr || workspace.data() == nullptr ||
                            !detail::aligned(input.data(), alignof(FloatT)) ||
                            !detail::aligned(workspace.data(), alignof(std::int32_t))))
            return {StatusCode::InvalidArgument, cudaSuccess};
        if (detail::spans_overlap(input, values, output, packed) || detail::spans_overlap(input, values, workspace, needed_workspace) ||
            detail::spans_overlap(output, packed, workspace, needed_workspace)) return {StatusCode::InvalidArgument, cudaSuccess};
        if (blocks == 0) return {};
        if constexpr (std::is_same_v<FloatT, float>)
            return detail::compress_f32(input.data(), values, inverse_scale, output.data(), workspace.data(), workspace.size(),
                                        Bits, BlockBytes, rounding, execution);
        else
            return detail::compress_f64(input.data(), values, inverse_scale, output.data(), workspace.data(), workspace.size(),
                                        Bits, BlockBytes, rounding, execution);
    }

    [[nodiscard]] static Status decompress(DeviceSpan<const std::uint8_t> input, FloatT scale,
                                            DeviceSpan<FloatT> output, DeviceSpan<std::byte> workspace,
                                            std::size_t blocks, bool sign_values, const Execution& execution,
                                            RoundingMode rounding = RoundingMode::NearestEven) noexcept {
        std::size_t needed_workspace = 0;
        const auto size_status = decompression_workspace_bytes(blocks, needed_workspace);
        if (!size_status) return size_status;
        std::size_t values = 0;
        std::size_t packed = 0;
        if (!detail::checked_count(blocks, Bits, BlockBytes, values, packed)) return {StatusCode::InvalidArgument, cudaSuccess};
        if (!detail::valid_scale(scale) || !detail::valid_rounding(rounding))
            return {StatusCode::InvalidArgument, cudaSuccess};
        if (input.size() < packed || output.size() < values) return {StatusCode::BufferTooSmall, cudaSuccess};
        if (workspace.size() < needed_workspace) return {StatusCode::ScratchTooSmall, cudaSuccess};
        if (values != 0 && (input.data() == nullptr || output.data() == nullptr || workspace.data() == nullptr ||
                            !detail::aligned(output.data(), alignof(FloatT)) ||
                            !detail::aligned(workspace.data(), alignof(std::uint32_t))))
            return {StatusCode::InvalidArgument, cudaSuccess};
        if (detail::spans_overlap(input, packed, output, values) || detail::spans_overlap(input, packed, workspace, needed_workspace) ||
            detail::spans_overlap(output, values, workspace, needed_workspace)) return {StatusCode::InvalidArgument, cudaSuccess};
        if (blocks == 0) return {};
        auto* raw = reinterpret_cast<std::uint32_t*>(workspace.data());
        if constexpr (std::is_same_v<FloatT, float>)
            return detail::decompress_f32(input.data(), packed, scale, output.data(), raw, workspace.size(), Bits,
                                          BlockBytes, sign_values, rounding, execution);
        else
            return detail::decompress_f64(input.data(), packed, scale, output.data(), raw, workspace.size(), Bits,
                                          BlockBytes, sign_values, rounding, execution);
    }
};

template <unsigned Bits, unsigned BlockBytes, typename FloatT>
struct FusedPipeline {
    static_assert(Bits >= pernix::detail::min_bit_width && Bits <= pernix::detail::max_bit_width);
    static_assert(detail::valid_block_bytes(BlockBytes));
    static_assert(std::is_same_v<FloatT, float> || std::is_same_v<FloatT, double>);

    [[nodiscard]] static Status workspace_bytes(const std::size_t blocks, std::size_t& bytes) noexcept {
        std::size_t values = 0;
        std::size_t packed = 0;
        if (!detail::checked_count(blocks, Bits, BlockBytes, values, packed))
            return {StatusCode::InvalidArgument, cudaSuccess};
        bytes = 0;
        return {};
    }

    [[nodiscard]] static Status compress(DeviceSpan<const FloatT> input, const FloatT inverse_scale,
                                         DeviceSpan<std::uint8_t> output, const std::size_t blocks,
                                         const Execution& execution,
                                         const RoundingMode rounding = RoundingMode::NearestEven) noexcept {
        return RuntimePipeline<FloatT>::compress_fused(input, inverse_scale, output, Bits, BlockBytes,
                                                       blocks, execution, rounding);
    }

    [[nodiscard]] static Status decompress(DeviceSpan<const std::uint8_t> input, const FloatT scale,
                                           DeviceSpan<FloatT> output, const std::size_t blocks,
                                           const bool signed_values, const Execution& execution,
                                           const RoundingMode rounding = RoundingMode::NearestEven) noexcept {
        return RuntimePipeline<FloatT>::decompress_fused(input, scale, output, Bits, BlockBytes,
                                                        blocks, signed_values, execution, rounding);
    }
};
}  // namespace pernix::cuda

#endif  // PERNIX_CUDA_PIPELINE_HPP
