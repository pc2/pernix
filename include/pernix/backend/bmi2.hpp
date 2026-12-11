#ifndef PERNIX_BACKEND_BMI2_HPP
#define PERNIX_BACKEND_BMI2_HPP

#include <pernix/backend/scalar.hpp>
#include <pernix/detail/implementation_registry.hpp>

#include <span>
#include <type_traits>

namespace pernix::internal::bmi2_stage {
#if defined(PERNIX_BUILD_X86_BMI2_STAGES)
template <unsigned Bits, typename IntegerT>
void pack_block_unchecked(u32 block_bytes, std::span<const IntegerT> input, std::span<u8> output) noexcept;
template <unsigned Bits>
void unpack_block_unchecked(u32 block_bytes, std::span<const u8> input,
                            std::span<detail::RawPackedValue> output) noexcept;
#endif
}  // namespace pernix::internal::bmi2_stage

namespace pernix::detail {
template <>
struct backend_implementation<backend::BMI2> {
    static constexpr bool thread_safe = true;

    static bool available() noexcept {
        return internal::dispatch_registry::stage_backend_available(internal::dispatch_registry::StageBackend::X86Bmi2);
    }

    template <unsigned Bits, usize BlockBytes, typename IntegerT>
        requires(std::is_same_v<IntegerT, SignedQuantizedValue> || std::is_same_v<IntegerT, RawPackedValue>)
    static pernix_status pack(const std::span<const IntegerT> input, const std::span<u8> output) {
        using Layout = BlockLayout<Bits, BlockBytes>;
        if (input.size() < Layout::values || output.size() < Layout::bytes) return PERNIX_STATUS_INVALID_ARGUMENT;
        if (!available()) return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
        pack_unchecked<Bits, BlockBytes>(input, output);
        return PERNIX_STATUS_OK;
    }

    template <unsigned Bits, usize BlockBytes, typename IntegerT>
        requires(std::is_same_v<IntegerT, SignedQuantizedValue> || std::is_same_v<IntegerT, RawPackedValue>)
    static void pack_unchecked(const std::span<const IntegerT> input, const std::span<u8> output) noexcept {
#if defined(PERNIX_BUILD_X86_BMI2_STAGES)
        pernix::internal::bmi2_stage::pack_block_unchecked<Bits>(static_cast<u32>(BlockBytes), input, output);
#else
        static_cast<void>(input);
        static_cast<void>(output);
#endif
    }

    template <unsigned Bits, usize BlockBytes>
    static pernix_status unpack(const std::span<const u8> input, const std::span<RawPackedValue> output) {
        using Layout = BlockLayout<Bits, BlockBytes>;
        if (input.size() < Layout::bytes || output.size() < Layout::values) return PERNIX_STATUS_INVALID_ARGUMENT;
        if (!available()) return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
        unpack_unchecked<Bits, BlockBytes>(input, output);
        return PERNIX_STATUS_OK;
    }

    template <unsigned Bits, usize BlockBytes>
    static void unpack_unchecked(const std::span<const u8> input, const std::span<RawPackedValue> output) noexcept {
#if defined(PERNIX_BUILD_X86_BMI2_STAGES)
        pernix::internal::bmi2_stage::unpack_block_unchecked<Bits>(static_cast<u32>(BlockBytes), input, output);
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
        if (blocks == 0 || !checked_batch_sizes(static_cast<u32>(BlockBytes), static_cast<u32>(Layout::values), blocks, values, bytes) ||
            input.size() < values || output.size() < bytes) return PERNIX_STATUS_INVALID_ARGUMENT;
        if (!available()) return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
        pack_blocks_unchecked<Bits, BlockBytes>(input, output, blocks);
        return PERNIX_STATUS_OK;
    }

    template <unsigned Bits, usize BlockBytes, typename IntegerT>
        requires(std::is_same_v<IntegerT, SignedQuantizedValue> || std::is_same_v<IntegerT, RawPackedValue>)
    static void pack_blocks_unchecked(const std::span<const IntegerT> input, const std::span<u8> output, const u32 blocks) noexcept {
        using Layout = BlockLayout<Bits, BlockBytes>;
        for (u32 block = 0; block < blocks; ++block) {
            const usize value_offset = static_cast<usize>(block) * Layout::values;
            const usize byte_offset = static_cast<usize>(block) * Layout::bytes;
            pack_unchecked<Bits, BlockBytes>(input.subspan(value_offset, Layout::values), output.subspan(byte_offset, Layout::bytes));
        }
    }

    template <unsigned Bits, usize BlockBytes>
    static pernix_status unpack_blocks(const std::span<const u8> input, const std::span<RawPackedValue> output, const u32 blocks) {
        using Layout = BlockLayout<Bits, BlockBytes>;
        usize values = 0;
        usize bytes = 0;
        if (blocks == 0 || !checked_batch_sizes(static_cast<u32>(BlockBytes), static_cast<u32>(Layout::values), blocks, values, bytes) ||
            input.size() < bytes || output.size() < values) return PERNIX_STATUS_INVALID_ARGUMENT;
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
            unpack_unchecked<Bits, BlockBytes>(input.subspan(byte_offset, Layout::bytes), output.subspan(value_offset, Layout::values));
        }
    }
};
}  // namespace pernix::detail

#endif  // PERNIX_BACKEND_BMI2_HPP
