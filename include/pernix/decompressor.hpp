#ifndef PERNIX_DECOMPRESSOR_HPP
#define PERNIX_DECOMPRESSOR_HPP

#include <pernix/backend/scalar.hpp>
#include <pernix/execution.hpp>

#include <span>
#include <type_traits>

namespace pernix {
template <typename BackendTag, unsigned Bits, usize BlockBytes = detail::fixed_block_size, typename FloatT = f32>
class Decompressor {
    static_assert(std::is_same_v<FloatT, f32> || std::is_same_v<FloatT, f64>, "PERNIX supports f32 and f64 values");
    using Layout = detail::BlockLayout<Bits, BlockBytes>;

public:
    using backend_type = BackendTag;
    using value_type   = FloatT;
    using layout_type  = Layout;

    static pernix_status decompress(const std::span<const u8> input, const FloatT scale, const std::span<FloatT> output,
                                    const bool sign_values = true) {
        return detail::backend_implementation<BackendTag>::template decompress_block<Bits, BlockBytes>(input, scale, output, sign_values);
    }

    template <execution::PolicyType Policy>
    static pernix_status decompress(const std::span<const u8> input, const FloatT scale, const std::span<FloatT> output,
                                    const bool sign_values, const Policy policy, execution::Report* report = nullptr) {
        return decompress_blocks(input, scale, output, 1, sign_values, policy, report);
    }

    static pernix_status decompress_blocks(const std::span<const u8> input, const FloatT scale, const std::span<FloatT> output,
                                           const u32 blocks, const bool sign_values = true) {
        return detail::backend_implementation<BackendTag>::template decompress_blocks<Bits, BlockBytes>(input, scale, output, blocks,
                                                                                                        sign_values);
    }

    template <execution::PolicyType Policy>
    static pernix_status decompress_blocks(const std::span<const u8> input, const FloatT scale, const std::span<FloatT> output,
                                           const u32 blocks, const bool sign_values, const Policy policy,
                                           execution::Report* report = nullptr) {
        const auto status = detail::validate_decompress_spans(static_cast<u8>(Bits), static_cast<u32>(BlockBytes), input, output, blocks);
        if (status != PERNIX_STATUS_OK) return status;
        const usize values = static_cast<usize>(blocks) * Layout::values;
        const usize bytes = static_cast<usize>(blocks) * Layout::bytes;
        if (!detail::is_valid_scale(scale) || detail::spans_overlap(input.first(bytes), output.first(values)))
            return PERNIX_STATUS_INVALID_ARGUMENT;
        if constexpr (execution::is_openmp_policy_v<Policy>)
            if (!detail::backend_parallel_safe<BackendTag>()) return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
        return execution::execute_ranges(policy, blocks, Layout::values * sizeof(FloatT), [&](const execution::Range range) {
            return detail::backend_implementation<BackendTag>::template decompress_blocks<Bits, BlockBytes>(
                input.subspan(range.first * Layout::bytes, range.count * Layout::bytes), scale,
                output.subspan(range.first * Layout::values, range.count * Layout::values), static_cast<u32>(range.count), sign_values);
        }, report);
    }
};
}  // namespace pernix

#endif  // PERNIX_DECOMPRESSOR_HPP
