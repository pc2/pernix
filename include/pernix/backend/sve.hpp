#ifndef PERNIX_BACKEND_SVE_HPP
#define PERNIX_BACKEND_SVE_HPP

#include <pernix/backend/scalar.hpp>
#include <pernix/detail/implementation_registry.hpp>

#include <span>
#include <type_traits>

#if defined(_WIN32) && defined(PERNIX_SHARED)
#if defined(PERNIX_BUILD_ARM64_SVE_STAGE_OBJECT)
#define PERNIX_SVE_STAGE_API __declspec(dllexport)
#else
#define PERNIX_SVE_STAGE_API __declspec(dllimport)
#endif
#else
#define PERNIX_SVE_STAGE_API
#endif

namespace pernix::internal::sve_stage {
#if defined(PERNIX_BUILD_ARM64_SVE_STAGES)
template <unsigned Bits, typename FloatT>
PERNIX_SVE_STAGE_API void quantize_unchecked(std::span<const FloatT> input, FloatT inverse_scale,
                                              std::span<detail::SignedQuantizedValue> output) noexcept;
template <typename IntegerT, typename FloatT>
PERNIX_SVE_STAGE_API void dequantize_unchecked(std::span<const IntegerT> input, FloatT scale, std::span<FloatT> output) noexcept;
template <unsigned Bits, typename IntegerT>
PERNIX_SVE_STAGE_API void pack_unchecked(std::span<const IntegerT> input, std::span<u8> output) noexcept;
template <unsigned Bits>
PERNIX_SVE_STAGE_API void unpack_unchecked(std::span<const u8> input, std::span<detail::RawPackedValue> output) noexcept;
PERNIX_SVE_STAGE_API usize current_vector_bytes() noexcept;
#endif
}  // namespace pernix::internal::sve_stage

#undef PERNIX_SVE_STAGE_API

namespace pernix::detail {
template <>
struct backend_implementation<backend::SVE> {
    static constexpr bool thread_safe = true;

    static bool available() noexcept {
        return internal::dispatch_registry::stage_backend_available(internal::dispatch_registry::StageBackend::Arm64Sve);
    }

    template <unsigned Bits, typename FloatT>
    static pernix_status quantize(const std::span<const FloatT> input, const FloatT inverse_scale,
                                  const std::span<SignedQuantizedValue> output) {
        if (!is_valid_scale(inverse_scale) || output.size() < input.size() ||
            spans_overlap(input, output.first(input.size()))) return PERNIX_STATUS_INVALID_ARGUMENT;
        if (!available()) return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
        quantize_unchecked<Bits>(input, inverse_scale, output);
        return PERNIX_STATUS_OK;
    }

    template <unsigned Bits, typename FloatT>
    static void quantize_unchecked(const std::span<const FloatT> input, const FloatT inverse_scale,
                                   const std::span<SignedQuantizedValue> output) noexcept {
#if defined(PERNIX_BUILD_ARM64_SVE_STAGES)
        internal::sve_stage::quantize_unchecked<Bits>(input, inverse_scale, output);
#else
        static_cast<void>(input);
        static_cast<void>(inverse_scale);
        static_cast<void>(output);
#endif
    }

    template <unsigned Bits, typename IntegerT, typename FloatT>
        requires(std::is_same_v<IntegerT, SignedQuantizedValue> || std::is_same_v<IntegerT, RawPackedValue>)
    static pernix_status dequantize(const std::span<const IntegerT> input, const FloatT scale, const std::span<FloatT> output) {
        if (!is_valid_scale(scale) || output.size() < input.size() ||
            spans_overlap(input, output.first(input.size()))) return PERNIX_STATUS_INVALID_ARGUMENT;
        if (!available()) return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
        dequantize_unchecked<Bits>(input, scale, output);
        return PERNIX_STATUS_OK;
    }

    template <unsigned Bits, typename IntegerT, typename FloatT>
        requires(std::is_same_v<IntegerT, SignedQuantizedValue> || std::is_same_v<IntegerT, RawPackedValue>)
    static void dequantize_unchecked(const std::span<const IntegerT> input, const FloatT scale,
                                     const std::span<FloatT> output) noexcept {
#if defined(PERNIX_BUILD_ARM64_SVE_STAGES)
        internal::sve_stage::dequantize_unchecked(input, scale, output);
#else
        static_cast<void>(input);
        static_cast<void>(scale);
        static_cast<void>(output);
#endif
    }

    template <unsigned Bits, usize BlockBytes, typename IntegerT>
        requires(std::is_same_v<IntegerT, SignedQuantizedValue> || std::is_same_v<IntegerT, RawPackedValue>)
    static pernix_status pack(const std::span<const IntegerT> input, const std::span<u8> output) {
        using Layout = BlockLayout<Bits, BlockBytes>;
        if (input.size() < Layout::values || output.size() < Layout::bytes ||
            spans_overlap(input.first(Layout::values), output.first(Layout::bytes)))
            return PERNIX_STATUS_INVALID_ARGUMENT;
        if (!available())
            return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
        pack_unchecked<Bits, BlockBytes>(input, output);
        return PERNIX_STATUS_OK;
    }

    template <unsigned Bits, usize BlockBytes, typename IntegerT>
        requires(std::is_same_v<IntegerT, SignedQuantizedValue> || std::is_same_v<IntegerT, RawPackedValue>)
    static void pack_unchecked(const std::span<const IntegerT> input, const std::span<u8> output) noexcept {
#if defined(PERNIX_BUILD_ARM64_SVE_STAGES)
        using Layout = BlockLayout<Bits, BlockBytes>;
        internal::sve_stage::pack_unchecked<Bits>(input.first(Layout::values), output.first(Layout::bytes));
#else
        static_cast<void>(input);
        static_cast<void>(output);
#endif
    }

    template <unsigned Bits, usize BlockBytes, typename IntegerT>
        requires(std::is_same_v<IntegerT, SignedQuantizedValue> || std::is_same_v<IntegerT, RawPackedValue>)
    static pernix_status pack_blocks(const std::span<const IntegerT> input, const std::span<u8> output, const u32 blocks) {
        using Layout = BlockLayout<Bits, BlockBytes>;
        usize values = 0;
        usize bytes  = 0;
        if (blocks == 0 || !checked_batch_sizes(static_cast<u32>(BlockBytes), static_cast<u32>(Layout::values), blocks, values, bytes) ||
            input.size() < values || output.size() < bytes || spans_overlap(input.first(values), output.first(bytes)))
            return PERNIX_STATUS_INVALID_ARGUMENT;
        if (!available())
            return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
        pack_blocks_unchecked<Bits, BlockBytes>(input, output, blocks);
        return PERNIX_STATUS_OK;
    }

    template <unsigned Bits, usize BlockBytes, typename IntegerT>
        requires(std::is_same_v<IntegerT, SignedQuantizedValue> || std::is_same_v<IntegerT, RawPackedValue>)
    static void pack_blocks_unchecked(const std::span<const IntegerT> input, const std::span<u8> output, const u32 blocks) noexcept {
        using Layout = BlockLayout<Bits, BlockBytes>;
        for (u32 block = 0; block < blocks; ++block) {
            const usize value_offset = static_cast<usize>(block) * Layout::values;
            const usize byte_offset  = static_cast<usize>(block) * Layout::bytes;
            pack_unchecked<Bits, BlockBytes>(input.subspan(value_offset, Layout::values), output.subspan(byte_offset, Layout::bytes));
        }
    }

    template <unsigned Bits, usize BlockBytes>
    static pernix_status unpack(const std::span<const u8> input, const std::span<RawPackedValue> output) {
        using Layout = BlockLayout<Bits, BlockBytes>;
        if (input.size() < Layout::bytes || output.size() < Layout::values ||
            spans_overlap(input.first(Layout::bytes), output.first(Layout::values)))
            return PERNIX_STATUS_INVALID_ARGUMENT;
        if (!available())
            return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
        unpack_unchecked<Bits, BlockBytes>(input, output);
        return PERNIX_STATUS_OK;
    }

    template <unsigned Bits, usize BlockBytes>
    static void unpack_unchecked(const std::span<const u8> input, const std::span<RawPackedValue> output) noexcept {
#if defined(PERNIX_BUILD_ARM64_SVE_STAGES)
        using Layout = BlockLayout<Bits, BlockBytes>;
        internal::sve_stage::unpack_unchecked<Bits>(input.first(Layout::bytes), output.first(Layout::values));
#else
        static_cast<void>(input);
        static_cast<void>(output);
#endif
    }

    template <unsigned Bits, usize BlockBytes>
    static pernix_status unpack_blocks(const std::span<const u8> input, const std::span<RawPackedValue> output, const u32 blocks) {
        using Layout = BlockLayout<Bits, BlockBytes>;
        usize values = 0;
        usize bytes  = 0;
        if (blocks == 0 || !checked_batch_sizes(static_cast<u32>(BlockBytes), static_cast<u32>(Layout::values), blocks, values, bytes) ||
            input.size() < bytes || output.size() < values || spans_overlap(input.first(bytes), output.first(values)))
            return PERNIX_STATUS_INVALID_ARGUMENT;
        if (!available())
            return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
        unpack_blocks_unchecked<Bits, BlockBytes>(input, output, blocks);
        return PERNIX_STATUS_OK;
    }

    template <unsigned Bits, usize BlockBytes>
    static void unpack_blocks_unchecked(const std::span<const u8> input, const std::span<RawPackedValue> output,
                                        const u32 blocks) noexcept {
        using Layout = BlockLayout<Bits, BlockBytes>;
        for (u32 block = 0; block < blocks; ++block) {
            const usize value_offset = static_cast<usize>(block) * Layout::values;
            const usize byte_offset  = static_cast<usize>(block) * Layout::bytes;
            unpack_unchecked<Bits, BlockBytes>(input.subspan(byte_offset, Layout::bytes), output.subspan(value_offset, Layout::values));
        }
    }
};
}  // namespace pernix::detail

#endif  // PERNIX_BACKEND_SVE_HPP
