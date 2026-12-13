#ifndef PERNIX_BACKEND_AVX512VBMI_HPP
#define PERNIX_BACKEND_AVX512VBMI_HPP

#include <pernix/backend/scalar.hpp>
#include <pernix/detail/implementation_registry.hpp>

#include <span>
#include <type_traits>

#if defined(_WIN32) && defined(PERNIX_SHARED)
#if defined(PERNIX_BUILD_X86_AVX512VBMI_STAGE_OBJECT)
#define PERNIX_AVX512VBMI_STAGE_API __declspec(dllexport)
#else
#define PERNIX_AVX512VBMI_STAGE_API __declspec(dllimport)
#endif
#else
#define PERNIX_AVX512VBMI_STAGE_API
#endif

namespace pernix::internal::avx512vbmi_stage {
#if defined(PERNIX_BUILD_X86_AVX512VBMI_STAGES)
template <unsigned Bits, typename IntegerT>
PERNIX_AVX512VBMI_STAGE_API void pack_unchecked(std::span<const IntegerT> input, std::span<u8> output) noexcept;
template <unsigned Bits>
PERNIX_AVX512VBMI_STAGE_API void unpack_unchecked(std::span<const u8> input,
                                                 std::span<detail::RawPackedValue> output) noexcept;
#endif
}  // namespace pernix::internal::avx512vbmi_stage

#undef PERNIX_AVX512VBMI_STAGE_API

namespace pernix::detail {
template <>
struct backend_implementation<backend::AVX512VBMI> {
    static constexpr bool thread_safe = true;

    static bool available() noexcept {
        return internal::dispatch_registry::stage_backend_available(internal::dispatch_registry::StageBackend::X86Avx512VBMI);
    }

    template <unsigned Bits, usize BlockBytes, typename IntegerT>
        requires(std::is_same_v<IntegerT, SignedQuantizedValue> || std::is_same_v<IntegerT, RawPackedValue>)
    static pernix_status pack(const std::span<const IntegerT> input, const std::span<u8> output) {
        using Layout = BlockLayout<Bits, BlockBytes>;
        if (input.size() < Layout::values || output.size() < Layout::bytes ||
            spans_overlap(input.first(Layout::values), output.first(Layout::bytes)))
            return PERNIX_STATUS_INVALID_ARGUMENT;
        if (!available()) return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
        pack_unchecked<Bits, BlockBytes>(input, output);
        return PERNIX_STATUS_OK;
    }

    template <unsigned Bits, usize BlockBytes, typename IntegerT>
        requires(std::is_same_v<IntegerT, SignedQuantizedValue> || std::is_same_v<IntegerT, RawPackedValue>)
    static void pack_unchecked(const std::span<const IntegerT> input, const std::span<u8> output) noexcept {
#if defined(PERNIX_BUILD_X86_AVX512VBMI_STAGES)
        using Layout = BlockLayout<Bits, BlockBytes>;
        internal::avx512vbmi_stage::pack_unchecked<Bits>(input.first(Layout::values), output.first(Layout::bytes));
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
        usize bytes = 0;
        if (blocks == 0 || !checked_batch_sizes(static_cast<u32>(BlockBytes), static_cast<u32>(Layout::values),
                                                blocks, values, bytes) ||
            input.size() < values || output.size() < bytes || spans_overlap(input.first(values), output.first(bytes)))
            return PERNIX_STATUS_INVALID_ARGUMENT;
        if (!available()) return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
        pack_blocks_unchecked<Bits, BlockBytes>(input, output, blocks);
        return PERNIX_STATUS_OK;
    }

    template <unsigned Bits, usize BlockBytes, typename IntegerT>
        requires(std::is_same_v<IntegerT, SignedQuantizedValue> || std::is_same_v<IntegerT, RawPackedValue>)
    static void pack_blocks_unchecked(const std::span<const IntegerT> input, const std::span<u8> output,
                                      const u32 blocks) noexcept {
        using Layout = BlockLayout<Bits, BlockBytes>;
        for (u32 block = 0; block < blocks; ++block) {
            const usize value_offset = static_cast<usize>(block) * Layout::values;
            const usize byte_offset = static_cast<usize>(block) * Layout::bytes;
            pack_unchecked<Bits, BlockBytes>(input.subspan(value_offset, Layout::values),
                                             output.subspan(byte_offset, Layout::bytes));
        }
    }

    template <unsigned Bits, usize BlockBytes>
    static pernix_status unpack(const std::span<const u8> input, const std::span<RawPackedValue> output) {
        using Layout = BlockLayout<Bits, BlockBytes>;
        if (input.size() < Layout::bytes || output.size() < Layout::values ||
            spans_overlap(input.first(Layout::bytes), output.first(Layout::values)))
            return PERNIX_STATUS_INVALID_ARGUMENT;
        if (!available()) return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
        unpack_unchecked<Bits, BlockBytes>(input, output);
        return PERNIX_STATUS_OK;
    }

    template <unsigned Bits, usize BlockBytes>
    static void unpack_unchecked(const std::span<const u8> input, const std::span<RawPackedValue> output) noexcept {
#if defined(PERNIX_BUILD_X86_AVX512VBMI_STAGES)
        using Layout = BlockLayout<Bits, BlockBytes>;
        internal::avx512vbmi_stage::unpack_unchecked<Bits>(input.first(Layout::bytes), output.first(Layout::values));
#else
        static_cast<void>(input);
        static_cast<void>(output);
#endif
    }

    template <unsigned Bits, usize BlockBytes>
    static pernix_status unpack_blocks(const std::span<const u8> input, const std::span<RawPackedValue> output,
                                       const u32 blocks) {
        using Layout = BlockLayout<Bits, BlockBytes>;
        usize values = 0;
        usize bytes = 0;
        if (blocks == 0 || !checked_batch_sizes(static_cast<u32>(BlockBytes), static_cast<u32>(Layout::values),
                                                blocks, values, bytes) ||
            input.size() < bytes || output.size() < values || spans_overlap(input.first(bytes), output.first(values)))
            return PERNIX_STATUS_INVALID_ARGUMENT;
        if (!available()) return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
        unpack_blocks_unchecked<Bits, BlockBytes>(input, output, blocks);
        return PERNIX_STATUS_OK;
    }

    template <unsigned Bits, usize BlockBytes>
    static void unpack_blocks_unchecked(const std::span<const u8> input, const std::span<RawPackedValue> output,
                                        const u32 blocks) noexcept {
        using Layout = BlockLayout<Bits, BlockBytes>;
        for (u32 block = 0; block < blocks; ++block) {
            const usize value_offset = static_cast<usize>(block) * Layout::values;
            const usize byte_offset = static_cast<usize>(block) * Layout::bytes;
            unpack_unchecked<Bits, BlockBytes>(input.subspan(byte_offset, Layout::bytes),
                                               output.subspan(value_offset, Layout::values));
        }
    }
};
}  // namespace pernix::detail

#endif  // PERNIX_BACKEND_AVX512VBMI_HPP
