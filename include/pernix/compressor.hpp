#ifndef PERNIX_COMPRESSOR_HPP
#define PERNIX_COMPRESSOR_HPP

#include <pernix/backend/scalar.hpp>
#include <pernix/execution.hpp>

#include <span>
#include <type_traits>

namespace pernix {
template <typename BackendTag, unsigned Bits, usize BlockBytes = detail::fixed_block_size, typename FloatT = f32>
class Compressor {
    static_assert(std::is_same_v<FloatT, f32> || std::is_same_v<FloatT, f64>, "PERNIX supports f32 and f64 values");
    using Layout = detail::BlockLayout<Bits, BlockBytes>;

public:
    using backend_type = BackendTag;
    using value_type   = FloatT;
    using layout_type  = Layout;

    static pernix_status compress(const std::span<const FloatT> input, const FloatT inverse_scale, const std::span<u8> output) {
        return detail::backend_implementation<BackendTag>::template compress_block<Bits, BlockBytes>(input, inverse_scale, output);
    }

    template <execution::PolicyType Policy>
    static pernix_status compress(const std::span<const FloatT> input, const FloatT inverse_scale, const std::span<u8> output,
                                  const Policy policy, execution::Report* report = nullptr) {
        return compress_blocks(input, inverse_scale, output, 1, policy, report);
    }

    static pernix_status compress_blocks(const std::span<const FloatT> input, const FloatT inverse_scale, const std::span<u8> output,
                                         const u32 blocks) {
        return detail::backend_implementation<BackendTag>::template compress_blocks<Bits, BlockBytes>(input, inverse_scale, output, blocks);
    }

    template <execution::PolicyType Policy>
    static pernix_status compress_blocks(const std::span<const FloatT> input, const FloatT inverse_scale, const std::span<u8> output,
                                         const u32 blocks, const Policy policy, execution::Report* report = nullptr) {
        const auto status = detail::validate_compress_spans(static_cast<u8>(Bits), static_cast<u32>(BlockBytes), input, output, blocks);
        if (status != PERNIX_STATUS_OK) return status;
        const usize values = static_cast<usize>(blocks) * Layout::values;
        const usize bytes = static_cast<usize>(blocks) * Layout::bytes;
        if (!detail::is_valid_scale(inverse_scale) || detail::spans_overlap(input.first(values), output.first(bytes)))
            return PERNIX_STATUS_INVALID_ARGUMENT;
        if constexpr (execution::is_openmp_policy_v<Policy>)
            if (!detail::backend_parallel_safe<BackendTag>()) return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
        return execution::execute_ranges(policy, blocks, Layout::values * sizeof(FloatT), [&](const execution::Range range) {
            return detail::backend_implementation<BackendTag>::template compress_blocks<Bits, BlockBytes>(
                input.subspan(range.first * Layout::values, range.count * Layout::values), inverse_scale,
                output.subspan(range.first * Layout::bytes, range.count * Layout::bytes), static_cast<u32>(range.count));
        }, report);
    }
};
}  // namespace pernix

#endif  // PERNIX_COMPRESSOR_HPP
