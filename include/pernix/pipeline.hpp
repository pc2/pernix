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
enum class PipelineStrategy : u8 { Staged, Fused };

enum class PipelineFallbackReason : u8 {
    None,
    CustomPolicy,
    UnsupportedBackendCombination,
    FusionNotCompiled,
    CpuFeaturesUnavailable,
};

struct PipelineReport {
    PipelineStrategy requested = PipelineStrategy::Fused;
    PipelineStrategy actual = PipelineStrategy::Staged;
    PipelineFallbackReason fallback = PipelineFallbackReason::None;
    execution::Report execution{};
};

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

template <typename QuantBackendTag, typename PackBackendTag>
consteval internal::dispatch_registry::FusionBackend compression_fusion_backend() {
    using namespace internal::dispatch_registry;
    if constexpr (std::is_same_v<QuantBackendTag, backend::AVX2> && std::is_same_v<PackBackendTag, backend::AVX2>) {
        return FusionBackend::X86Avx2Avx2;
    } else if constexpr (std::is_same_v<QuantBackendTag, backend::AVX2> && std::is_same_v<PackBackendTag, backend::BMI2>) {
        return FusionBackend::X86Avx2Bmi2;
    } else if constexpr (std::is_same_v<QuantBackendTag, backend::AVX512F> &&
                         std::is_same_v<PackBackendTag, backend::AVX512VBMI>) {
        return FusionBackend::X86Avx512FVbmi;
    } else if constexpr (std::is_same_v<QuantBackendTag, backend::NEON> &&
                         std::is_same_v<PackBackendTag, backend::NEON>) {
        return FusionBackend::Arm64NeonNeon;
    } else if constexpr (std::is_same_v<QuantBackendTag, backend::SVE> &&
                         std::is_same_v<PackBackendTag, backend::SVE>) {
        return FusionBackend::Arm64SveSve;
    } else if constexpr (std::is_same_v<QuantBackendTag, backend::SVE> &&
                         std::is_same_v<PackBackendTag, backend::SVE2>) {
        return FusionBackend::Arm64SveSve2;
    } else {
        return FusionBackend::None;
    }
}

template <typename UnpackBackendTag, typename DequantBackendTag>
consteval internal::dispatch_registry::FusionBackend decompression_fusion_backend() {
    using namespace internal::dispatch_registry;
    if constexpr (std::is_same_v<UnpackBackendTag, backend::AVX2> && std::is_same_v<DequantBackendTag, backend::AVX2>) {
        return FusionBackend::X86Avx2Avx2;
    } else if constexpr (std::is_same_v<UnpackBackendTag, backend::BMI2> && std::is_same_v<DequantBackendTag, backend::AVX2>) {
        return FusionBackend::X86Avx2Bmi2;
    } else if constexpr (std::is_same_v<UnpackBackendTag, backend::AVX512VBMI> &&
                         std::is_same_v<DequantBackendTag, backend::AVX512F>) {
        return FusionBackend::X86Avx512FVbmi;
    } else if constexpr (std::is_same_v<UnpackBackendTag, backend::NEON> &&
                         std::is_same_v<DequantBackendTag, backend::NEON>) {
        return FusionBackend::Arm64NeonNeon;
    } else if constexpr (std::is_same_v<UnpackBackendTag, backend::SVE> &&
                         std::is_same_v<DequantBackendTag, backend::SVE>) {
        return FusionBackend::Arm64SveSve;
    } else if constexpr (std::is_same_v<UnpackBackendTag, backend::SVE2> &&
                         std::is_same_v<DequantBackendTag, backend::SVE>) {
        return FusionBackend::Arm64SveSve2;
    } else {
        return FusionBackend::None;
    }
}

template <typename Policy>
inline constexpr bool is_builtin_fusion_policy_v = std::is_same_v<Policy, ScalarQuantizationPolicy> ||
                                                   std::is_same_v<Policy, ScalarPackingPolicy> ||
                                                   std::is_same_v<Policy, ScalarUnpackingPolicy> ||
                                                   std::is_same_v<Policy, ScalarDequantizationPolicy>;

template <typename BackendTag, typename OtherBackendTag>
bool stage_pair_available() noexcept {
    return backend_available<BackendTag>() && backend_available<OtherBackendTag>();
}

template <typename FloatT, ::pernix::execution::PolicyType Policy>
pernix_status execute_fusion_compress_ranges(const internal::dispatch_registry::FusionBackendDescriptor& descriptor,
                                              const u8 bit_width, const u32 block_bytes,
                                              const std::span<const FloatT> input, const FloatT inverse_scale,
                                              const std::span<u8> output, const u32 blocks, const Policy policy,
                                              ::pernix::execution::Report* report) {
    const usize values_per_block = elements_per_block(bit_width, block_bytes);
    return ::pernix::execution::execute_ranges(policy, blocks, values_per_block * sizeof(FloatT),
        [&](const execution::Range range) {
            const usize value_offset = static_cast<usize>(range.first) * values_per_block;
            const usize byte_offset = static_cast<usize>(range.first) * block_bytes;
            if constexpr (std::is_same_v<FloatT, f32>) {
                return descriptor.compress_f32(bit_width, block_bytes, input.data() + value_offset, inverse_scale,
                                               output.data() + byte_offset, static_cast<u32>(range.count));
            } else {
                return descriptor.compress_f64(bit_width, block_bytes, input.data() + value_offset, inverse_scale,
                                               output.data() + byte_offset, static_cast<u32>(range.count));
            }
        }, report);
}

template <typename FloatT, ::pernix::execution::PolicyType Policy>
pernix_status execute_fusion_decompress_ranges(const internal::dispatch_registry::FusionBackendDescriptor& descriptor,
                                                const u8 bit_width, const u32 block_bytes,
                                                const std::span<const u8> input, const FloatT scale,
                                                const std::span<FloatT> output, const u32 blocks,
                                                const bool sign_values, const Policy policy,
                                                ::pernix::execution::Report* report) {
    const usize values_per_block = elements_per_block(bit_width, block_bytes);
    return ::pernix::execution::execute_ranges(policy, blocks, values_per_block * sizeof(FloatT),
        [&](const execution::Range range) {
            const usize value_offset = static_cast<usize>(range.first) * values_per_block;
            const usize byte_offset = static_cast<usize>(range.first) * block_bytes;
            if constexpr (std::is_same_v<FloatT, f32>) {
                return descriptor.decompress_f32(bit_width, block_bytes, input.data() + byte_offset, scale,
                                                 output.data() + value_offset, static_cast<u32>(range.count), sign_values);
            } else {
                return descriptor.decompress_f64(bit_width, block_bytes, input.data() + byte_offset, scale,
                                                 output.data() + value_offset, static_cast<u32>(range.count), sign_values);
            }
        }, report);
}

// Checked runtime-width entry points share the production fused dispatch path with
// Pipeline<> and support the benchmark registry without instantiating every width.
template <typename FloatT, ::pernix::execution::PolicyType Policy>
pernix_status run_fused_compress(const internal::dispatch_registry::FusionBackend backend, const u8 bit_width,
                                 const u32 block_bytes, const std::span<const FloatT> input,
                                 const FloatT inverse_scale, const std::span<u8> output, const u32 blocks,
                                 const Policy policy, PipelineReport* report = nullptr) {
    using namespace internal::dispatch_registry;
    PipelineReport current{};
    current.requested = PipelineStrategy::Fused;
    const auto validation = validate_compress_spans(bit_width, block_bytes, input, output, blocks);
    if (validation != PERNIX_STATUS_OK) {
        if (report) *report = current;
        return validation;
    }
    const usize values = elements_per_block(bit_width, block_bytes) * blocks;
    const usize bytes = static_cast<usize>(block_bytes) * blocks;
    if (!is_valid_scale(inverse_scale) || spans_overlap(input.first(values), output.first(bytes))) {
        if (report) *report = current;
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }
    const auto* descriptor = find_fusion_backend(backend);
    if (descriptor == nullptr || !descriptor->compiled || !descriptor->batch || descriptor->compress_f32 == nullptr ||
        descriptor->compress_f64 == nullptr || (descriptor->operations_and_types & CapabilityCompression) == 0 ||
        (descriptor->block_size_mask & block_size_bit(block_bytes)) == 0 || bit_width < descriptor->min_bit_width ||
        bit_width > descriptor->max_bit_width ||
        (std::is_same_v<FloatT, f32> && (descriptor->operations_and_types & CapabilityF32) == 0) ||
        (std::is_same_v<FloatT, f64> && (descriptor->operations_and_types & CapabilityF64) == 0)) {
        current.fallback = PipelineFallbackReason::FusionNotCompiled;
        if (report) *report = current;
        return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
    }
    if (!fusion_backend_available(backend)) {
        current.fallback = PipelineFallbackReason::CpuFeaturesUnavailable;
        if (report) *report = current;
        return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
    }
    if constexpr (::pernix::execution::is_openmp_policy_v<Policy>) {
        if (!descriptor->thread_safe) {
            current.fallback = PipelineFallbackReason::UnsupportedBackendCombination;
            if (report) *report = current;
            return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
        }
    }
    current.actual = PipelineStrategy::Fused;
    const auto status = execute_fusion_compress_ranges(*descriptor, bit_width, block_bytes, input, inverse_scale,
                                                        output, blocks, policy, &current.execution);
    if (report) *report = current;
    return status;
}

template <typename FloatT, ::pernix::execution::PolicyType Policy>
pernix_status run_fused_decompress(const internal::dispatch_registry::FusionBackend backend, const u8 bit_width,
                                   const u32 block_bytes, const std::span<const u8> input, const FloatT scale,
                                   const std::span<FloatT> output, const u32 blocks, const bool sign_values,
                                   const Policy policy, PipelineReport* report = nullptr) {
    using namespace internal::dispatch_registry;
    PipelineReport current{};
    current.requested = PipelineStrategy::Fused;
    const auto validation = validate_decompress_spans(bit_width, block_bytes, input, output, blocks);
    if (validation != PERNIX_STATUS_OK) {
        if (report) *report = current;
        return validation;
    }
    const usize values = elements_per_block(bit_width, block_bytes) * blocks;
    const usize bytes = static_cast<usize>(block_bytes) * blocks;
    if (!is_valid_scale(scale) || spans_overlap(input.first(bytes), output.first(values))) {
        if (report) *report = current;
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }
    const auto* descriptor = find_fusion_backend(backend);
    if (descriptor == nullptr || !descriptor->compiled || !descriptor->batch || descriptor->decompress_f32 == nullptr ||
        descriptor->decompress_f64 == nullptr || (descriptor->operations_and_types & CapabilityDecompression) == 0 ||
        (descriptor->block_size_mask & block_size_bit(block_bytes)) == 0 || bit_width < descriptor->min_bit_width ||
        bit_width > descriptor->max_bit_width ||
        (std::is_same_v<FloatT, f32> && (descriptor->operations_and_types & CapabilityF32) == 0) ||
        (std::is_same_v<FloatT, f64> && (descriptor->operations_and_types & CapabilityF64) == 0) ||
        (sign_values && (descriptor->operations_and_types & CapabilitySignedValues) == 0) ||
        (!sign_values && (descriptor->operations_and_types & CapabilityUnsignedValues) == 0)) {
        current.fallback = PipelineFallbackReason::FusionNotCompiled;
        if (report) *report = current;
        return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
    }
    if (!fusion_backend_available(backend)) {
        current.fallback = PipelineFallbackReason::CpuFeaturesUnavailable;
        if (report) *report = current;
        return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
    }
    if constexpr (::pernix::execution::is_openmp_policy_v<Policy>) {
        if (!descriptor->thread_safe) {
            current.fallback = PipelineFallbackReason::UnsupportedBackendCombination;
            if (report) *report = current;
            return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
        }
    }
    current.actual = PipelineStrategy::Fused;
    const auto status = execute_fusion_decompress_ranges(*descriptor, bit_width, block_bytes, input, scale,
                                                          output, blocks, sign_values, policy, &current.execution);
    if (report) *report = current;
    return status;
}
}  // namespace detail

template <typename QuantBackendTag, typename PackBackendTag, typename QuantizePolicy, typename PackPolicy, unsigned Bits,
          usize BlockBytes = detail::fixed_block_size, typename FloatT = f32>
class StagedCompressor {
    static_assert(Bits >= 1 && Bits <= detail::max_bit_width, "PERNIX supports bit widths 1 through 32");
    static_assert(detail::is_valid_block_size(static_cast<u32>(BlockBytes)), "unsupported PERNIX block size");
    static_assert(std::is_same_v<FloatT, f32> || std::is_same_v<FloatT, f64>, "PERNIX supports f32 and f64 values");
    using Layout = detail::BlockLayout<Bits, BlockBytes>;

    static pernix_status compress_range(const std::span<const FloatT> input, const FloatT inverse_scale,
                                        const std::span<u8> output, const u32 blocks) {
        alignas(64) std::array<detail::SignedQuantizedValue, Layout::values> quantized{};
        for (u32 block = 0; block < blocks; ++block) {
            const usize value_offset = static_cast<usize>(block) * Layout::values;
            const usize byte_offset = static_cast<usize>(block) * Layout::bytes;
            const auto source = input.subspan(value_offset, Layout::values);
            const auto destination = output.subspan(byte_offset, Layout::bytes);

            if constexpr (std::is_same_v<QuantizePolicy, ScalarQuantizationPolicy>) {
                detail::backend_implementation<QuantBackendTag>::template quantize_unchecked<Bits>(
                    source, inverse_scale, std::span<detail::SignedQuantizedValue>(quantized));
            } else {
                const auto status = detail::run_policy_stage<QuantizePolicy, Bits, BlockBytes, QuantBackendTag>(
                    source, inverse_scale, std::span<detail::SignedQuantizedValue>(quantized));
                if (status != PERNIX_STATUS_OK) return status;
            }

            if constexpr (std::is_same_v<PackPolicy, ScalarPackingPolicy>) {
                detail::backend_implementation<PackBackendTag>::template pack_unchecked<Bits, BlockBytes>(
                    std::span<const detail::SignedQuantizedValue>(quantized), destination);
            } else {
                const auto status = detail::run_policy_stage<PackPolicy, Bits, BlockBytes, PackBackendTag>(
                    std::span<const detail::SignedQuantizedValue>(quantized), destination);
                if (status != PERNIX_STATUS_OK) return status;
            }
        }
        return PERNIX_STATUS_OK;
    }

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

        return compress_range(input, inverse_scale, output, blocks);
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
            return compress_range(input.subspan(range.first * Layout::values, range.count * Layout::values), inverse_scale,
                                  output.subspan(range.first * Layout::bytes, range.count * Layout::bytes),
                                  static_cast<u32>(range.count));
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

    static pernix_status decompress_range(const std::span<const u8> input, const FloatT scale,
                                           const std::span<FloatT> output, const u32 blocks,
                                           const bool sign_values) {
        alignas(64) std::array<detail::RawPackedValue, Layout::values> unpacked{};
        alignas(64) std::array<detail::SignedQuantizedValue, Layout::values> signed_values;

        for (u32 block = 0; block < blocks; ++block) {
            const usize value_offset = static_cast<usize>(block) * Layout::values;
            const usize byte_offset = static_cast<usize>(block) * Layout::bytes;
            const auto source = input.subspan(byte_offset, Layout::bytes);
            const auto destination = output.subspan(value_offset, Layout::values);

            if constexpr (std::is_same_v<UnpackPolicy, ScalarUnpackingPolicy>) {
                detail::backend_implementation<UnpackBackendTag>::template unpack_unchecked<Bits, BlockBytes>(
                    source, std::span<detail::RawPackedValue>(unpacked));
            } else {
                const auto status = detail::run_policy_stage<UnpackPolicy, Bits, BlockBytes, UnpackBackendTag>(
                    source, std::span<detail::RawPackedValue>(unpacked));
                if (status != PERNIX_STATUS_OK) return status;
            }

            if constexpr (std::is_same_v<DequantizePolicy, ScalarDequantizationPolicy>) {
                if (sign_values) {
                    for (usize index = 0; index < Layout::values; ++index)
                        signed_values[index] = detail::sign_extend<Bits>(unpacked[index]);
                    detail::backend_implementation<DequantBackendTag>::template dequantize_unchecked<Bits>(
                        std::span<const detail::SignedQuantizedValue>(signed_values), scale, destination);
                } else {
                    detail::backend_implementation<DequantBackendTag>::template dequantize_unchecked<Bits>(
                        std::span<const detail::RawPackedValue>(unpacked), scale, destination);
                }
            } else {
                const auto status = detail::run_policy_stage<DequantizePolicy, Bits, BlockBytes, DequantBackendTag>(
                    std::span<const detail::RawPackedValue>(unpacked), scale, destination, sign_values);
                if (status != PERNIX_STATUS_OK) return status;
            }
        }
        return PERNIX_STATUS_OK;
    }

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

        return decompress_range(input, scale, output, blocks, sign_values);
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
            return decompress_range(input.subspan(range.first * Layout::bytes, range.count * Layout::bytes), scale,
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

private:
    using Layout = detail::BlockLayout<Bits, BlockBytes>;
    static constexpr internal::dispatch_registry::FusionBackend compress_fusion_backend =
        detail::compression_fusion_backend<QuantBackendTag, PackBackendTag>();
    static constexpr internal::dispatch_registry::FusionBackend decompress_fusion_backend =
        detail::decompression_fusion_backend<UnpackBackendTag, DequantBackendTag>();
    static constexpr bool builtin_compression_policies = std::is_same_v<QuantizePolicy, ScalarQuantizationPolicy> &&
                                                        std::is_same_v<PackPolicy, ScalarPackingPolicy>;
    static constexpr bool builtin_decompression_policies = std::is_same_v<UnpackPolicy, ScalarUnpackingPolicy> &&
                                                          std::is_same_v<DequantizePolicy, ScalarDequantizationPolicy>;

    static PipelineFallbackReason fusion_fallback_reason(
        const internal::dispatch_registry::FusionBackend backend, const bool builtin_policies) noexcept {
        using internal::dispatch_registry::FusionBackend;
        if (!builtin_policies) return PipelineFallbackReason::CustomPolicy;
        if (backend == FusionBackend::None) return PipelineFallbackReason::UnsupportedBackendCombination;
        const auto* descriptor = internal::dispatch_registry::find_fusion_backend(backend);
        if (descriptor == nullptr || !descriptor->compiled) return PipelineFallbackReason::FusionNotCompiled;
        if (!internal::dispatch_registry::fusion_backend_available(backend))
            return PipelineFallbackReason::CpuFeaturesUnavailable;
        return PipelineFallbackReason::None;
    }

public:
    static pernix_status compress(const std::span<const FloatT> input, const FloatT inverse_scale,
                                  const std::span<u8> output, const PipelineStrategy strategy,
                                  PipelineReport* report = nullptr) {
        return compress_blocks(input, inverse_scale, output, 1, strategy, execution::Sequential{}, report);
    }

    template <execution::PolicyType Policy>
    static pernix_status compress(const std::span<const FloatT> input, const FloatT inverse_scale,
                                  const std::span<u8> output, const PipelineStrategy strategy, const Policy policy,
                                  PipelineReport* report = nullptr) {
        return compress_blocks(input, inverse_scale, output, 1, strategy, policy, report);
    }

    static pernix_status compress_blocks(const std::span<const FloatT> input, const FloatT inverse_scale,
                                         const std::span<u8> output, const u32 blocks, const PipelineStrategy strategy,
                                         PipelineReport* report = nullptr) {
        return compress_blocks(input, inverse_scale, output, blocks, strategy, execution::Sequential{}, report);
    }

    template <execution::PolicyType Policy>
    static pernix_status compress_blocks(const std::span<const FloatT> input, const FloatT inverse_scale,
                                         const std::span<u8> output, const u32 blocks, const PipelineStrategy strategy,
                                         const Policy policy, PipelineReport* report = nullptr) {
        PipelineReport current{};
        current.requested = strategy;
        if (strategy != PipelineStrategy::Staged && strategy != PipelineStrategy::Fused) {
            if (report) *report = current;
            return PERNIX_STATUS_INVALID_ARGUMENT;
        }

        const auto validation_status = detail::validate_compress_spans(static_cast<u8>(Bits), static_cast<u32>(BlockBytes),
                                                                         input, output, blocks);
        if (validation_status != PERNIX_STATUS_OK) {
            if (report) *report = current;
            return validation_status;
        }
        const usize values = static_cast<usize>(blocks) * Layout::values;
        const usize bytes = static_cast<usize>(blocks) * Layout::bytes;
        if (!detail::is_valid_scale(inverse_scale) || detail::spans_overlap(input.first(values), output.first(bytes))) {
            if (report) *report = current;
            return PERNIX_STATUS_INVALID_ARGUMENT;
        }

        const auto fallback = strategy == PipelineStrategy::Fused
                                  ? fusion_fallback_reason(compress_fusion_backend, builtin_compression_policies)
                                  : PipelineFallbackReason::None;
        if (strategy == PipelineStrategy::Staged || fallback != PipelineFallbackReason::None) {
            current.actual = PipelineStrategy::Staged;
            current.fallback = fallback;
            const auto status = StagedCompressor::compress_blocks(input, inverse_scale, output, blocks, policy,
                                                                    &current.execution);
            if (report) *report = current;
            return status;
        }

        using internal::dispatch_registry::FusionBackend;
        const auto* descriptor = internal::dispatch_registry::find_fusion_backend(compress_fusion_backend);
        if (descriptor == nullptr || (descriptor->operations_and_types & internal::dispatch_registry::CapabilityCompression) == 0 ||
            (descriptor->block_size_mask & internal::dispatch_registry::block_size_bit(static_cast<u32>(BlockBytes))) == 0 ||
            Bits < descriptor->min_bit_width || Bits > descriptor->max_bit_width || !descriptor->batch) {
            current.actual = PipelineStrategy::Staged;
            current.fallback = PipelineFallbackReason::FusionNotCompiled;
            const auto status = StagedCompressor::compress_blocks(input, inverse_scale, output, blocks, policy,
                                                                    &current.execution);
            if (report) *report = current;
            return status;
        }
        if constexpr (execution::is_openmp_policy_v<Policy>) {
            if (!descriptor->thread_safe) {
                current.actual = PipelineStrategy::Staged;
                current.fallback = PipelineFallbackReason::UnsupportedBackendCombination;
                const auto status = StagedCompressor::compress_blocks(input, inverse_scale, output, blocks, policy,
                                                                        &current.execution);
                if (report) *report = current;
                return status;
            }
        }
        current.actual = PipelineStrategy::Fused;
        const auto status = detail::execute_fusion_compress_ranges(*descriptor, static_cast<u8>(Bits),
            static_cast<u32>(BlockBytes), input, inverse_scale, output, blocks, policy, &current.execution);
        if (report) *report = current;
        return status;
    }

    static pernix_status decompress(const std::span<const u8> input, const FloatT scale, const std::span<FloatT> output,
                                    const bool sign_values, const PipelineStrategy strategy,
                                    PipelineReport* report = nullptr) {
        return decompress_blocks(input, scale, output, 1, sign_values, strategy, execution::Sequential{}, report);
    }

    template <execution::PolicyType Policy>
    static pernix_status decompress(const std::span<const u8> input, const FloatT scale, const std::span<FloatT> output,
                                    const bool sign_values, const PipelineStrategy strategy, const Policy policy,
                                    PipelineReport* report = nullptr) {
        return decompress_blocks(input, scale, output, 1, sign_values, strategy, policy, report);
    }

    static pernix_status decompress_blocks(const std::span<const u8> input, const FloatT scale,
                                           const std::span<FloatT> output, const u32 blocks, const bool sign_values,
                                           const PipelineStrategy strategy, PipelineReport* report = nullptr) {
        return decompress_blocks(input, scale, output, blocks, sign_values, strategy, execution::Sequential{}, report);
    }

    template <execution::PolicyType Policy>
    static pernix_status decompress_blocks(const std::span<const u8> input, const FloatT scale,
                                           const std::span<FloatT> output, const u32 blocks, const bool sign_values,
                                           const PipelineStrategy strategy, const Policy policy,
                                           PipelineReport* report = nullptr) {
        PipelineReport current{};
        current.requested = strategy;
        if (strategy != PipelineStrategy::Staged && strategy != PipelineStrategy::Fused) {
            if (report) *report = current;
            return PERNIX_STATUS_INVALID_ARGUMENT;
        }

        const auto validation_status = detail::validate_decompress_spans(static_cast<u8>(Bits), static_cast<u32>(BlockBytes),
                                                                           input, output, blocks);
        if (validation_status != PERNIX_STATUS_OK) {
            if (report) *report = current;
            return validation_status;
        }
        const usize values = static_cast<usize>(blocks) * Layout::values;
        const usize bytes = static_cast<usize>(blocks) * Layout::bytes;
        if (!detail::is_valid_scale(scale) || detail::spans_overlap(input.first(bytes), output.first(values))) {
            if (report) *report = current;
            return PERNIX_STATUS_INVALID_ARGUMENT;
        }

        const auto fallback = strategy == PipelineStrategy::Fused
                                  ? fusion_fallback_reason(decompress_fusion_backend, builtin_decompression_policies)
                                  : PipelineFallbackReason::None;
        if (strategy == PipelineStrategy::Staged || fallback != PipelineFallbackReason::None) {
            current.actual = PipelineStrategy::Staged;
            current.fallback = fallback;
            const auto status = StagedDecompressor::decompress_blocks(input, scale, output, blocks, sign_values, policy,
                                                                        &current.execution);
            if (report) *report = current;
            return status;
        }

        const auto* descriptor = internal::dispatch_registry::find_fusion_backend(decompress_fusion_backend);
        if (descriptor == nullptr || (descriptor->operations_and_types & internal::dispatch_registry::CapabilityDecompression) == 0 ||
            (descriptor->block_size_mask & internal::dispatch_registry::block_size_bit(static_cast<u32>(BlockBytes))) == 0 ||
            Bits < descriptor->min_bit_width || Bits > descriptor->max_bit_width || !descriptor->batch ||
            (sign_values && (descriptor->operations_and_types & internal::dispatch_registry::CapabilitySignedValues) == 0) ||
            (!sign_values && (descriptor->operations_and_types & internal::dispatch_registry::CapabilityUnsignedValues) == 0)) {
            current.actual = PipelineStrategy::Staged;
            current.fallback = PipelineFallbackReason::FusionNotCompiled;
            const auto status = StagedDecompressor::decompress_blocks(input, scale, output, blocks, sign_values, policy,
                                                                        &current.execution);
            if (report) *report = current;
            return status;
        }
        if constexpr (execution::is_openmp_policy_v<Policy>) {
            if (!descriptor->thread_safe) {
                current.actual = PipelineStrategy::Staged;
                current.fallback = PipelineFallbackReason::UnsupportedBackendCombination;
                const auto status = StagedDecompressor::decompress_blocks(input, scale, output, blocks, sign_values,
                                                                            policy, &current.execution);
                if (report) *report = current;
                return status;
            }
        }
        current.actual = PipelineStrategy::Fused;
        const auto status = detail::execute_fusion_decompress_ranges(*descriptor, static_cast<u8>(Bits),
            static_cast<u32>(BlockBytes), input, scale, output, blocks, sign_values, policy, &current.execution);
        if (report) *report = current;
        return status;
    }
};
}  // namespace pernix

#endif  // PERNIX_PIPELINE_HPP
