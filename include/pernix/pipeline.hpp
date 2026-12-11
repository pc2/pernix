#ifndef PERNIX_PIPELINE_HPP
#define PERNIX_PIPELINE_HPP

#include <pernix/compressor.hpp>
#include <pernix/decompressor.hpp>
#include <pernix/operations.hpp>

#include <array>
#include <span>
#include <type_traits>
#include <utility>

namespace pernix {
struct ScalarQuantizationPolicy {
    static constexpr bool thread_safe = true;
    template <unsigned Bits, usize BlockBytes, typename BackendTag, typename FloatT>
    static pernix_status run(const std::span<const FloatT> input, const FloatT inverse_scale,
                             const std::span<detail::SignedQuantizedValue> output) {
        return Quantizer<BackendTag, Bits, FloatT>::quantize(input, inverse_scale, output);
    }

};

struct ScalarPackingPolicy {
    static constexpr bool thread_safe = true;
    template <unsigned Bits, usize BlockBytes, typename BackendTag>
    static pernix_status run(const std::span<const detail::SignedQuantizedValue> input, const std::span<u8> output) {
        return Packer<BackendTag, Bits, BlockBytes, detail::SignedQuantizedValue>::pack(input, output);
    }

};

struct ScalarUnpackingPolicy {
    static constexpr bool thread_safe = true;
    template <unsigned Bits, usize BlockBytes, typename BackendTag>
    static pernix_status run(const std::span<const u8> input, const std::span<detail::RawPackedValue> output) {
        return Unpacker<BackendTag, Bits, BlockBytes>::unpack(input, output);
    }

};

struct ScalarDequantizationPolicy {
    static constexpr bool thread_safe = true;
    template <unsigned Bits, usize BlockBytes, typename BackendTag, typename FloatT>
    static pernix_status run(const std::span<const detail::RawPackedValue> input, const FloatT scale,
                             const std::span<FloatT> output, const bool sign_values) {
        using Layout = detail::BlockLayout<Bits, BlockBytes>;
        if (input.size() < Layout::values || output.size() < Layout::values) {
            return PERNIX_STATUS_INVALID_ARGUMENT;
        }
        if (!sign_values) {
            return Dequantizer<BackendTag, Bits, FloatT>::template dequantize<detail::RawPackedValue>(input.first(Layout::values), scale,
                                                                                                     output.first(Layout::values));
        }

        alignas(64) std::array<detail::SignedQuantizedValue, Layout::values> signed_values{};
        for (usize index = 0; index < Layout::values; ++index) {
            signed_values[index] = detail::sign_extend<Bits>(input[index]);
        }
        return Dequantizer<BackendTag, Bits, FloatT>::template dequantize<detail::SignedQuantizedValue>(signed_values, scale,
                                                                                                        output.first(Layout::values));
    }

};

namespace detail {
template <typename Stage>
consteval bool stage_parallel_safe() {
    if constexpr (requires { Stage::thread_safe; }) return Stage::thread_safe;
    return false;
}

template <typename Policy>
struct unchecked_policy_runner {
    static constexpr bool available = false;
};

template <>
struct unchecked_policy_runner<ScalarQuantizationPolicy> {
    static constexpr bool available = true;

    template <unsigned Bits, usize BlockBytes, typename BackendTag, typename FloatT>
    static pernix_status run(const std::span<const FloatT> input, const FloatT inverse_scale,
                             const std::span<SignedQuantizedValue> output) noexcept {
        backend_implementation<BackendTag>::template quantize_unchecked<Bits>(input, inverse_scale, output);
        return PERNIX_STATUS_OK;
    }
};

template <>
struct unchecked_policy_runner<ScalarPackingPolicy> {
    static constexpr bool available = true;

    template <unsigned Bits, usize BlockBytes, typename BackendTag>
    static pernix_status run(const std::span<const SignedQuantizedValue> input, const std::span<u8> output) noexcept {
        backend_implementation<BackendTag>::template pack_unchecked<Bits, BlockBytes>(input, output);
        return PERNIX_STATUS_OK;
    }
};

template <>
struct unchecked_policy_runner<ScalarUnpackingPolicy> {
    static constexpr bool available = true;

    template <unsigned Bits, usize BlockBytes, typename BackendTag>
    static pernix_status run(const std::span<const u8> input, const std::span<RawPackedValue> output) noexcept {
        backend_implementation<BackendTag>::template unpack_unchecked<Bits, BlockBytes>(input, output);
        return PERNIX_STATUS_OK;
    }
};

template <>
struct unchecked_policy_runner<ScalarDequantizationPolicy> {
    static constexpr bool available = true;

    template <unsigned Bits, usize BlockBytes, typename BackendTag, typename FloatT>
    static pernix_status run(const std::span<const RawPackedValue> input, const FloatT scale, const std::span<FloatT> output,
                             const bool sign_values) {
        using Layout = BlockLayout<Bits, BlockBytes>;
        if (!sign_values) {
            backend_implementation<BackendTag>::template dequantize_unchecked<Bits>(input.first(Layout::values), scale,
                                                                                     output.first(Layout::values));
            return PERNIX_STATUS_OK;
        }

        alignas(64) std::array<SignedQuantizedValue, Layout::values> signed_values{};
        for (usize index = 0; index < Layout::values; ++index) {
            signed_values[index] = sign_extend<Bits>(input[index]);
        }
        backend_implementation<BackendTag>::template dequantize_unchecked<Bits>(
            std::span<const SignedQuantizedValue>(signed_values), scale, output.first(Layout::values));
        return PERNIX_STATUS_OK;
    }
};

template <typename Policy, unsigned Bits, usize BlockBytes, typename BackendTag, typename... Args>
pernix_status run_policy_stage(Args&&... args) {
    if constexpr (unchecked_policy_runner<Policy>::available) {
        return unchecked_policy_runner<Policy>::template run<Bits, BlockBytes, BackendTag>(std::forward<Args>(args)...);
    } else {
        return Policy::template run<Bits, BlockBytes, BackendTag>(std::forward<Args>(args)...);
    }
}
}  // namespace detail

template <typename QuantBackendTag, typename PackBackendTag, typename QuantizePolicy, typename PackPolicy, unsigned Bits,
          usize BlockBytes = detail::fixed_block_size, typename FloatT = f32>
class StagedCompressor {
    static_assert(Bits >= 1 && Bits <= detail::max_bit_width, "PERNIX supports bit widths 1 through 32");
    static_assert(detail::is_valid_block_size(static_cast<u32>(BlockBytes)), "unsupported PERNIX block size");
    static_assert(std::is_same_v<FloatT, f32> || std::is_same_v<FloatT, f64>, "PERNIX supports f32 and f64 values");
    using Layout = detail::BlockLayout<Bits, BlockBytes>;

public:
    using quantization_backend_type = QuantBackendTag;
    using packing_backend_type      = PackBackendTag;
    using quantization_policy_type  = QuantizePolicy;
    using packing_policy_type       = PackPolicy;
    using value_type                = FloatT;
    using layout_type               = Layout;

    static pernix_status compress(const std::span<const FloatT> input, const FloatT inverse_scale, const std::span<u8> output) {
        return compress_blocks(input, inverse_scale, output, 1);
    }

    template <execution::PolicyType Policy>
    static pernix_status compress(const std::span<const FloatT> input, const FloatT inverse_scale, const std::span<u8> output,
                                  const Policy policy, execution::Report* report = nullptr) {
        return compress_blocks(input, inverse_scale, output, 1, policy, report);
    }

    static pernix_status compress_blocks(const std::span<const FloatT> input, const FloatT inverse_scale,
                                         const std::span<u8> output, const u32 blocks) {
        const auto status = detail::validate_compress_spans(static_cast<u8>(Bits), static_cast<u32>(BlockBytes), input, output, blocks);
        if (status != PERNIX_STATUS_OK || !detail::is_valid_scale(inverse_scale)) {
            return status != PERNIX_STATUS_OK ? status : PERNIX_STATUS_INVALID_ARGUMENT;
        }
        if (!detail::backend_available<QuantBackendTag>() || !detail::backend_available<PackBackendTag>())
            return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;

        alignas(64) std::array<detail::SignedQuantizedValue, Layout::values> quantized{};
        for (u32 block = 0; block < blocks; ++block) {
            const usize value_offset = static_cast<usize>(block) * Layout::values;
            const usize byte_offset  = static_cast<usize>(block) * Layout::bytes;
            const auto quantize_status = detail::run_policy_stage<QuantizePolicy, Bits, BlockBytes, QuantBackendTag>(
                input.subspan(value_offset, Layout::values), inverse_scale, std::span<detail::SignedQuantizedValue>(quantized));
            if (quantize_status != PERNIX_STATUS_OK) {
                return quantize_status;
            }
            const auto pack_status = detail::run_policy_stage<PackPolicy, Bits, BlockBytes, PackBackendTag>(
                std::span<const detail::SignedQuantizedValue>(quantized), output.subspan(byte_offset, Layout::bytes));
            if (pack_status != PERNIX_STATUS_OK) {
                return pack_status;
            }
        }
        return PERNIX_STATUS_OK;
    }

    template <execution::PolicyType Policy>
    static pernix_status compress_blocks(const std::span<const FloatT> input, const FloatT inverse_scale,
                                         const std::span<u8> output, const u32 blocks, const Policy policy,
                                         execution::Report* report = nullptr) {
        const auto status = detail::validate_compress_spans(static_cast<u8>(Bits), static_cast<u32>(BlockBytes), input, output, blocks);
        if (status != PERNIX_STATUS_OK) return status;
        const usize values = static_cast<usize>(blocks) * Layout::values;
        const usize bytes = static_cast<usize>(blocks) * Layout::bytes;
        if (!detail::is_valid_scale(inverse_scale) || detail::spans_overlap(input.first(values), output.first(bytes)))
            return PERNIX_STATUS_INVALID_ARGUMENT;
        if (!detail::backend_available<QuantBackendTag>() || !detail::backend_available<PackBackendTag>())
            return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
        if constexpr (execution::is_openmp_policy_v<Policy>) {
            if constexpr (!detail::stage_parallel_safe<QuantizePolicy>() || !detail::stage_parallel_safe<PackPolicy>())
                return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
            if (!detail::backend_parallel_safe<QuantBackendTag>() || !detail::backend_parallel_safe<PackBackendTag>())
                return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
        }
        return execution::execute_ranges(policy, blocks, Layout::values * sizeof(FloatT), [&](const execution::Range range) {
            return compress_blocks(input.subspan(range.first * Layout::values, range.count * Layout::values), inverse_scale,
                                   output.subspan(range.first * Layout::bytes, range.count * Layout::bytes), static_cast<u32>(range.count));
        }, report);
    }
};

template <typename UnpackBackendTag, typename DequantBackendTag, typename UnpackPolicy, typename DequantizePolicy, unsigned Bits,
          usize BlockBytes = detail::fixed_block_size, typename FloatT = f32>
class StagedDecompressor {
    static_assert(Bits >= 1 && Bits <= detail::max_bit_width, "PERNIX supports bit widths 1 through 32");
    static_assert(detail::is_valid_block_size(static_cast<u32>(BlockBytes)), "unsupported PERNIX block size");
    static_assert(std::is_same_v<FloatT, f32> || std::is_same_v<FloatT, f64>, "PERNIX supports f32 and f64 values");
    using Layout = detail::BlockLayout<Bits, BlockBytes>;

public:
    using unpacking_backend_type     = UnpackBackendTag;
    using dequantization_backend_type = DequantBackendTag;
    using unpacking_policy_type      = UnpackPolicy;
    using dequantization_policy_type = DequantizePolicy;
    using value_type                 = FloatT;
    using layout_type                = Layout;

    static pernix_status decompress(const std::span<const u8> input, const FloatT scale, const std::span<FloatT> output,
                                    const bool sign_values = true) {
        return decompress_blocks(input, scale, output, 1, sign_values);
    }

    template <execution::PolicyType Policy>
    static pernix_status decompress(const std::span<const u8> input, const FloatT scale, const std::span<FloatT> output,
                                    const bool sign_values, const Policy policy, execution::Report* report = nullptr) {
        return decompress_blocks(input, scale, output, 1, sign_values, policy, report);
    }

    static pernix_status decompress_blocks(const std::span<const u8> input, const FloatT scale, const std::span<FloatT> output,
                                            const u32 blocks, const bool sign_values = true) {
        const auto status = detail::validate_decompress_spans(static_cast<u8>(Bits), static_cast<u32>(BlockBytes), input, output, blocks);
        if (status != PERNIX_STATUS_OK || !detail::is_valid_scale(scale)) {
            return status != PERNIX_STATUS_OK ? status : PERNIX_STATUS_INVALID_ARGUMENT;
        }
        if (!detail::backend_available<UnpackBackendTag>() || !detail::backend_available<DequantBackendTag>())
            return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;

        alignas(64) std::array<detail::RawPackedValue, Layout::values> unpacked{};
        for (u32 block = 0; block < blocks; ++block) {
            const usize value_offset = static_cast<usize>(block) * Layout::values;
            const usize byte_offset  = static_cast<usize>(block) * Layout::bytes;
            const auto unpack_status = detail::run_policy_stage<UnpackPolicy, Bits, BlockBytes, UnpackBackendTag>(
                input.subspan(byte_offset, Layout::bytes), std::span<detail::RawPackedValue>(unpacked));
            if (unpack_status != PERNIX_STATUS_OK) {
                return unpack_status;
            }
            const auto dequantize_status = detail::run_policy_stage<DequantizePolicy, Bits, BlockBytes, DequantBackendTag>(
                std::span<const detail::RawPackedValue>(unpacked), scale, output.subspan(value_offset, Layout::values), sign_values);
            if (dequantize_status != PERNIX_STATUS_OK) {
                return dequantize_status;
            }
        }
        return PERNIX_STATUS_OK;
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
        if (!detail::backend_available<UnpackBackendTag>() || !detail::backend_available<DequantBackendTag>())
            return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
        if constexpr (execution::is_openmp_policy_v<Policy>) {
            if constexpr (!detail::stage_parallel_safe<UnpackPolicy>() || !detail::stage_parallel_safe<DequantizePolicy>())
                return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
            if (!detail::backend_parallel_safe<UnpackBackendTag>() || !detail::backend_parallel_safe<DequantBackendTag>())
                return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
        }
        return execution::execute_ranges(policy, blocks, Layout::values * sizeof(FloatT), [&](const execution::Range range) {
            return decompress_blocks(input.subspan(range.first * Layout::bytes, range.count * Layout::bytes), scale,
                                     output.subspan(range.first * Layout::values, range.count * Layout::values),
                                     static_cast<u32>(range.count), sign_values);
        }, report);
    }
};

template <typename BackendTag, unsigned Bits, usize BlockBytes = detail::fixed_block_size, typename FloatT = f32,
          typename QuantBackendTag = BackendTag, typename PackBackendTag = BackendTag,
          typename QuantizePolicy = ScalarQuantizationPolicy, typename PackPolicy = ScalarPackingPolicy,
          typename UnpackBackendTag = BackendTag, typename DequantBackendTag = BackendTag,
          typename UnpackPolicy = ScalarUnpackingPolicy, typename DequantizePolicy = ScalarDequantizationPolicy>
struct Pipeline {
    using Compressor   = pernix::Compressor<BackendTag, Bits, BlockBytes, FloatT>;
    using Decompressor = pernix::Decompressor<BackendTag, Bits, BlockBytes, FloatT>;
    using FusedCompressor   = Compressor;
    using FusedDecompressor = Decompressor;
    using StagedCompressor = pernix::StagedCompressor<QuantBackendTag, PackBackendTag, QuantizePolicy, PackPolicy, Bits, BlockBytes,
                                                      FloatT>;
    using StagedDecompressor = pernix::StagedDecompressor<UnpackBackendTag, DequantBackendTag, UnpackPolicy, DequantizePolicy, Bits,
                                                          BlockBytes, FloatT>;
};
}  // namespace pernix

#endif  // PERNIX_PIPELINE_HPP
