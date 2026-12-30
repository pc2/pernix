#ifndef PERNIX_OPERATIONS_HPP
#define PERNIX_OPERATIONS_HPP

#include <pernix/backend/scalar.hpp>
#include <pernix/backend/bmi2.hpp>
#include <pernix/backend/avx2.hpp>
#include <pernix/backend/avx512f.hpp>
#include <pernix/backend/avx512vbmi.hpp>
#include <pernix/backend/neon.hpp>
#include <pernix/backend/sve.hpp>
#include <pernix/backend/sve2.hpp>
#include <pernix/execution.hpp>

#include <span>
#include <type_traits>

namespace pernix {
template <typename BackendTag, unsigned Bits, typename FloatT = f32>
class Quantizer {
    static_assert(Bits >= detail::min_bit_width && Bits <= detail::max_bit_width, "PERNIX supports bit widths 1 through 32");
    static_assert(std::is_same_v<FloatT, f32> || std::is_same_v<FloatT, f64>, "PERNIX supports f32 and f64 values");

public:
    using value_type = FloatT;

    static pernix_status quantize(const std::span<const FloatT> input, const FloatT inverse_scale,
                                 const std::span<detail::SignedQuantizedValue> output) {
        return detail::backend_implementation<BackendTag>::template quantize<Bits>(input, inverse_scale, output);
    }

    template <execution::PolicyType Policy>
    static pernix_status quantize(const std::span<const FloatT> input, const FloatT inverse_scale,
                                  const std::span<detail::SignedQuantizedValue> output, const Policy policy,
                                  execution::Report* report = nullptr) {
        if (!detail::is_valid_scale(inverse_scale) || output.size() < input.size() ||
            detail::spans_overlap(input, output.first(input.size()))) return PERNIX_STATUS_INVALID_ARGUMENT;
        if (!detail::backend_available<BackendTag>()) return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
        if constexpr (execution::is_openmp_policy_v<Policy>)
            if (!detail::backend_parallel_safe<BackendTag>()) return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
        return execution::execute_ranges(policy, input.size(), sizeof(FloatT), [&](const execution::Range range) {
            detail::backend_implementation<BackendTag>::template quantize_unchecked<Bits>(
                input.subspan(range.first, range.count), inverse_scale, output.subspan(range.first, range.count));
            return PERNIX_STATUS_OK;
        }, report);
    }
};

template <typename BackendTag, unsigned Bits, typename FloatT = f32>
class Dequantizer {
    static_assert(Bits >= detail::min_bit_width && Bits <= detail::max_bit_width, "PERNIX supports bit widths 1 through 32");
    static_assert(std::is_same_v<FloatT, f32> || std::is_same_v<FloatT, f64>, "PERNIX supports f32 and f64 values");

public:
    using value_type = FloatT;

    template <typename IntegerT>
        requires(std::is_same_v<IntegerT, detail::SignedQuantizedValue> || std::is_same_v<IntegerT, detail::UnsignedQuantizedValue>)
    static pernix_status dequantize(const std::span<const IntegerT> input, const FloatT scale, const std::span<FloatT> output) {
        return detail::backend_implementation<BackendTag>::template dequantize<Bits>(input, scale, output);
    }

    template <typename IntegerT, execution::PolicyType Policy>
        requires(std::is_same_v<IntegerT, detail::SignedQuantizedValue> || std::is_same_v<IntegerT, detail::UnsignedQuantizedValue>)
    static pernix_status dequantize(const std::span<const IntegerT> input, const FloatT scale, const std::span<FloatT> output,
                                    const Policy policy, execution::Report* report = nullptr) {
        if (!detail::is_valid_scale(scale) || output.size() < input.size() ||
            detail::spans_overlap(input, output.first(input.size()))) return PERNIX_STATUS_INVALID_ARGUMENT;
        if (!detail::backend_available<BackendTag>()) return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
        if constexpr (execution::is_openmp_policy_v<Policy>)
            if (!detail::backend_parallel_safe<BackendTag>()) return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
        return execution::execute_ranges(policy, input.size(), sizeof(IntegerT), [&](const execution::Range range) {
            detail::backend_implementation<BackendTag>::template dequantize_unchecked<Bits>(
                input.subspan(range.first, range.count), scale, output.subspan(range.first, range.count));
            return PERNIX_STATUS_OK;
        }, report);
    }
};

template <typename BackendTag, unsigned Bits, usize BlockBytes = detail::fixed_block_size,
          typename IntegerT = detail::RawPackedValue>
class Packer {
    static_assert(Bits >= detail::min_bit_width && Bits <= detail::max_bit_width, "PERNIX supports bit widths 1 through 32");
    static_assert(detail::is_valid_block_size(BlockBytes), "unsupported PERNIX block size");
    static_assert(std::is_same_v<IntegerT, detail::SignedQuantizedValue> || std::is_same_v<IntegerT, detail::RawPackedValue>,
                  "PERNIX packing accepts signed quantized values or raw uint32 values");

public:
    using value_type  = IntegerT;
    using layout_type = detail::BlockLayout<Bits, BlockBytes>;

    static pernix_status pack(const std::span<const IntegerT> input, const std::span<u8> output) {
        return detail::backend_implementation<BackendTag>::template pack<Bits, BlockBytes>(input, output);
    }

    template <execution::PolicyType Policy>
    static pernix_status pack(const std::span<const IntegerT> input, const std::span<u8> output, const Policy policy,
                              execution::Report* report = nullptr) {
        return pack_blocks(input, output, 1, policy, report);
    }

    static pernix_status pack_blocks(const std::span<const IntegerT> input, const std::span<u8> output, const u32 blocks) {
        return detail::backend_implementation<BackendTag>::template pack_blocks<Bits, BlockBytes>(input, output, blocks);
    }

    template <execution::PolicyType Policy>
    static pernix_status pack_blocks(const std::span<const IntegerT> input, const std::span<u8> output, const u32 blocks,
                                     const Policy policy, execution::Report* report = nullptr) {
        usize values = 0, bytes = 0;
        if (blocks == 0 || !detail::checked_batch_sizes(static_cast<u32>(BlockBytes), static_cast<u32>(layout_type::values),
                                                        blocks, values, bytes) ||
            input.size() < values || output.size() < bytes || detail::spans_overlap(input.first(values), output.first(bytes)))
            return PERNIX_STATUS_INVALID_ARGUMENT;
        if (!detail::backend_available<BackendTag>()) return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
        if constexpr (execution::is_openmp_policy_v<Policy>)
            if (!detail::backend_parallel_safe<BackendTag>()) return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
        return execution::execute_ranges(policy, blocks, layout_type::values * sizeof(IntegerT), [&](const execution::Range range) {
            detail::backend_implementation<BackendTag>::template pack_blocks_unchecked<Bits, BlockBytes>(
                input.subspan(range.first * layout_type::values, range.count * layout_type::values),
                output.subspan(range.first * layout_type::bytes, range.count * layout_type::bytes), static_cast<u32>(range.count));
            return PERNIX_STATUS_OK;
        }, report);
    }
};

template <typename BackendTag, unsigned Bits, usize BlockBytes = detail::fixed_block_size>
class Unpacker {
    static_assert(Bits >= detail::min_bit_width && Bits <= detail::max_bit_width, "PERNIX supports bit widths 1 through 32");
    static_assert(detail::is_valid_block_size(BlockBytes), "unsupported PERNIX block size");

public:
    using value_type  = detail::RawPackedValue;
    using layout_type = detail::BlockLayout<Bits, BlockBytes>;

    static pernix_status unpack(const std::span<const u8> input, const std::span<detail::RawPackedValue> output) {
        return detail::backend_implementation<BackendTag>::template unpack<Bits, BlockBytes>(input, output);
    }

    template <execution::PolicyType Policy>
    static pernix_status unpack(const std::span<const u8> input, const std::span<detail::RawPackedValue> output,
                                const Policy policy, execution::Report* report = nullptr) {
        return unpack_blocks(input, output, 1, policy, report);
    }

    static pernix_status unpack_blocks(const std::span<const u8> input, const std::span<detail::RawPackedValue> output, const u32 blocks) {
        return detail::backend_implementation<BackendTag>::template unpack_blocks<Bits, BlockBytes>(input, output, blocks);
    }

    template <execution::PolicyType Policy>
    static pernix_status unpack_blocks(const std::span<const u8> input, const std::span<detail::RawPackedValue> output,
                                       const u32 blocks, const Policy policy, execution::Report* report = nullptr) {
        usize values = 0, bytes = 0;
        if (blocks == 0 || !detail::checked_batch_sizes(static_cast<u32>(BlockBytes), static_cast<u32>(layout_type::values),
                                                        blocks, values, bytes) ||
            input.size() < bytes || output.size() < values || detail::spans_overlap(input.first(bytes), output.first(values)))
            return PERNIX_STATUS_INVALID_ARGUMENT;
        if (!detail::backend_available<BackendTag>()) return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
        if constexpr (execution::is_openmp_policy_v<Policy>)
            if (!detail::backend_parallel_safe<BackendTag>()) return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
        return execution::execute_ranges(policy, blocks, layout_type::values * sizeof(detail::RawPackedValue), [&](const execution::Range range) {
            detail::backend_implementation<BackendTag>::template unpack_blocks_unchecked<Bits, BlockBytes>(
                input.subspan(range.first * layout_type::bytes, range.count * layout_type::bytes),
                output.subspan(range.first * layout_type::values, range.count * layout_type::values), static_cast<u32>(range.count));
            return PERNIX_STATUS_OK;
        }, report);
    }
};
}  // namespace pernix

#endif  // PERNIX_OPERATIONS_HPP
