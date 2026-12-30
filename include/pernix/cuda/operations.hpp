#ifndef PERNIX_CUDA_OPERATIONS_HPP
#define PERNIX_CUDA_OPERATIONS_HPP

#include <pernix/cuda/device.hpp>
#include <pernix/detail/layout.hpp>

#include <cstdint>
#include <limits>
#include <type_traits>

namespace pernix::cuda {
namespace detail {
constexpr bool valid_block_bytes(const unsigned bytes) noexcept {
    return pernix::detail::is_valid_block_size(bytes);
}

template <typename A, typename B>
bool spans_overlap(const DeviceSpan<A> first, const std::size_t first_count,
                   const DeviceSpan<B> second, const std::size_t second_count) noexcept {
    if (first_count == 0 || second_count == 0 || first.data() == nullptr || second.data() == nullptr) return false;
    if (first_count > std::numeric_limits<std::size_t>::max() / sizeof(A) ||
        second_count > std::numeric_limits<std::size_t>::max() / sizeof(B)) return true;
    const auto first_begin = reinterpret_cast<std::uintptr_t>(first.data());
    const auto second_begin = reinterpret_cast<std::uintptr_t>(second.data());
    const auto first_bytes = first_count * sizeof(A);
    const auto second_bytes = second_count * sizeof(B);
    return first_begin <= second_begin ? second_begin - first_begin < first_bytes
                                       : first_begin - second_begin < second_bytes;
}
}  // namespace detail

template <typename FloatT>
struct RuntimeQuantizer {
    static_assert(std::is_same_v<FloatT, float> || std::is_same_v<FloatT, double>);
    [[nodiscard]] static Status enqueue(DeviceSpan<const FloatT> input, FloatT inverse_scale, unsigned bits,
                                        DeviceSpan<std::int32_t> output, const Execution& execution,
                                        RoundingMode rounding = RoundingMode::NearestEven) noexcept {
        if (output.size() < input.size()) return {StatusCode::BufferTooSmall, cudaSuccess};
        if (detail::spans_overlap(input, input.size(), output, input.size())) return {StatusCode::InvalidArgument, cudaSuccess};
        if constexpr (std::is_same_v<FloatT, float>)
            return detail::quantize_f32(input.data(), input.size(), inverse_scale, output.data(), bits, rounding, execution);
        else
            return detail::quantize_f64(input.data(), input.size(), inverse_scale, output.data(), bits, rounding, execution);
    }
};

template <unsigned Bits, typename FloatT>
struct Quantizer {
    static_assert(Bits >= pernix::detail::min_bit_width && Bits <= pernix::detail::max_bit_width);
    static_assert(std::is_same_v<FloatT, float> || std::is_same_v<FloatT, double>);

    [[nodiscard]] static Status enqueue(DeviceSpan<const FloatT> input, FloatT inverse_scale,
                                        DeviceSpan<std::int32_t> output, const Execution& execution,
                                        RoundingMode rounding = RoundingMode::NearestEven) noexcept {
        if (output.size() < input.size()) return {StatusCode::BufferTooSmall, cudaSuccess};
        if (detail::spans_overlap(input, input.size(), output, input.size())) return {StatusCode::InvalidArgument, cudaSuccess};
        if constexpr (std::is_same_v<FloatT, float>)
            return detail::quantize_f32(input.data(), input.size(), inverse_scale, output.data(), Bits, rounding, execution);
        else
            return detail::quantize_f64(input.data(), input.size(), inverse_scale, output.data(), Bits, rounding, execution);
    }
};

template <typename FloatT>
struct Dequantizer {
    static_assert(std::is_same_v<FloatT, float> || std::is_same_v<FloatT, double>);

    [[nodiscard]] static Status signed_values(DeviceSpan<const std::int32_t> input, FloatT scale,
                                               DeviceSpan<FloatT> output, const Execution& execution,
                                               RoundingMode rounding = RoundingMode::NearestEven) noexcept {
        if (output.size() < input.size()) return {StatusCode::BufferTooSmall, cudaSuccess};
        if (detail::spans_overlap(input, input.size(), output, input.size())) return {StatusCode::InvalidArgument, cudaSuccess};
        if constexpr (std::is_same_v<FloatT, float>)
            return detail::dequantize_i32_f32(input.data(), input.size(), scale, output.data(), rounding, execution);
        else
            return detail::dequantize_i32_f64(input.data(), input.size(), scale, output.data(), rounding, execution);
    }

    [[nodiscard]] static Status unsigned_values(DeviceSpan<const std::uint32_t> input, FloatT scale,
                                                 DeviceSpan<FloatT> output, const Execution& execution,
                                                 RoundingMode rounding = RoundingMode::NearestEven) noexcept {
        if (output.size() < input.size()) return {StatusCode::BufferTooSmall, cudaSuccess};
        if (detail::spans_overlap(input, input.size(), output, input.size())) return {StatusCode::InvalidArgument, cudaSuccess};
        if constexpr (std::is_same_v<FloatT, float>)
            return detail::dequantize_u32_f32(input.data(), input.size(), scale, output.data(), rounding, execution);
        else
            return detail::dequantize_u32_f64(input.data(), input.size(), scale, output.data(), rounding, execution);
    }
};

template <unsigned Bits, unsigned BlockBytes, typename IntegerT>
struct Packer {
    static_assert(Bits >= pernix::detail::min_bit_width && Bits <= pernix::detail::max_bit_width);
    static_assert(detail::valid_block_bytes(BlockBytes));
    static_assert(std::is_same_v<IntegerT, std::int32_t> || std::is_same_v<IntegerT, std::uint32_t>);

    [[nodiscard]] static Status enqueue(DeviceSpan<const IntegerT> input, DeviceSpan<std::uint8_t> output,
                                        const Execution& execution) noexcept {
        const auto values_per_block = (static_cast<std::size_t>(BlockBytes) * 8U) / Bits;
        if (input.size() % values_per_block != 0) return {StatusCode::InvalidArgument, cudaSuccess};
        const auto blocks = input.size() / values_per_block;
        if (blocks > static_cast<std::size_t>(-1) / BlockBytes) return {StatusCode::InvalidArgument, cudaSuccess};
        if (output.size() < blocks * BlockBytes) return {StatusCode::BufferTooSmall, cudaSuccess};
        if (detail::spans_overlap(input, input.size(), output, blocks * BlockBytes)) return {StatusCode::InvalidArgument, cudaSuccess};
        if constexpr (std::is_same_v<IntegerT, std::int32_t>)
            return detail::pack_i32(input.data(), input.size(), output.data(), output.size(), Bits, BlockBytes, execution);
        else
            return detail::pack_u32(input.data(), input.size(), output.data(), output.size(), Bits, BlockBytes, execution);
    }
};

template <typename IntegerT>
struct RuntimePacker {
    static_assert(std::is_same_v<IntegerT, std::int32_t> || std::is_same_v<IntegerT, std::uint32_t>);
    [[nodiscard]] static Status enqueue(DeviceSpan<const IntegerT> input, DeviceSpan<std::uint8_t> output,
                                        unsigned bits, unsigned block_bytes, const Execution& execution) noexcept {
        if (bits == 0 || bits > 32) return {StatusCode::UnsupportedBitWidth, cudaSuccess};
        if (!detail::valid_block_bytes(block_bytes)) return {StatusCode::UnsupportedBlockSize, cudaSuccess};
        const auto values_per_block = static_cast<std::size_t>(pernix::detail::elements_per_block(static_cast<u8>(bits), block_bytes));
        if (input.size() % values_per_block != 0) return {StatusCode::InvalidArgument, cudaSuccess};
        const auto blocks = input.size() / values_per_block;
        if (blocks > static_cast<std::size_t>(-1) / block_bytes) return {StatusCode::InvalidArgument, cudaSuccess};
        if (output.size() < blocks * block_bytes) return {StatusCode::BufferTooSmall, cudaSuccess};
        if (detail::spans_overlap(input, input.size(), output, blocks * block_bytes)) return {StatusCode::InvalidArgument, cudaSuccess};
        if constexpr (std::is_same_v<IntegerT, std::int32_t>)
            return detail::pack_i32(input.data(), input.size(), output.data(), output.size(), bits, block_bytes, execution);
        else
            return detail::pack_u32(input.data(), input.size(), output.data(), output.size(), bits, block_bytes, execution);
    }
};

template <unsigned Bits, unsigned BlockBytes>
struct Unpacker {
    static_assert(Bits >= pernix::detail::min_bit_width && Bits <= pernix::detail::max_bit_width);
    static_assert(detail::valid_block_bytes(BlockBytes));

    [[nodiscard]] static Status enqueue(DeviceSpan<const std::uint8_t> input, DeviceSpan<std::uint32_t> output,
                                        const Execution& execution) noexcept {
        if (input.size() % BlockBytes != 0) return {StatusCode::InvalidArgument, cudaSuccess};
        const auto blocks = input.size() / BlockBytes;
        const auto values_per_block = (static_cast<std::size_t>(BlockBytes) * 8U) / Bits;
        if (blocks > static_cast<std::size_t>(-1) / values_per_block) return {StatusCode::InvalidArgument, cudaSuccess};
        if (output.size() < blocks * values_per_block) return {StatusCode::BufferTooSmall, cudaSuccess};
        if (detail::spans_overlap(input, input.size(), output, blocks * values_per_block)) return {StatusCode::InvalidArgument, cudaSuccess};
        return detail::unpack_u32(input.data(), input.size(), output.data(), output.size(), Bits, BlockBytes, execution);
    }
};

struct RuntimeUnpacker {
    [[nodiscard]] static Status enqueue(DeviceSpan<const std::uint8_t> input, DeviceSpan<std::uint32_t> output,
                                        unsigned bits, unsigned block_bytes, const Execution& execution) noexcept {
        if (bits == 0 || bits > 32) return {StatusCode::UnsupportedBitWidth, cudaSuccess};
        if (!detail::valid_block_bytes(block_bytes)) return {StatusCode::UnsupportedBlockSize, cudaSuccess};
        if (input.size() % block_bytes != 0) return {StatusCode::InvalidArgument, cudaSuccess};
        const auto blocks = input.size() / block_bytes;
        const auto values_per_block = static_cast<std::size_t>(pernix::detail::elements_per_block(static_cast<u8>(bits), block_bytes));
        if (blocks > static_cast<std::size_t>(-1) / values_per_block) return {StatusCode::InvalidArgument, cudaSuccess};
        if (output.size() < blocks * values_per_block) return {StatusCode::BufferTooSmall, cudaSuccess};
        if (detail::spans_overlap(input, input.size(), output, blocks * values_per_block)) return {StatusCode::InvalidArgument, cudaSuccess};
        return detail::unpack_u32(input.data(), input.size(), output.data(), output.size(), bits, block_bytes, execution);
    }
};
}  // namespace pernix::cuda

#endif  // PERNIX_CUDA_OPERATIONS_HPP
