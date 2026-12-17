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
enum class PipelineStrategy : u8 { Staged, Fused, Automatic };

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

namespace detail {
using RuntimeQuantizeF32 = void (*)(std::span<const f32>, f32, std::span<SignedQuantizedValue>) noexcept;
using RuntimeQuantizeF64 = void (*)(std::span<const f64>, f64, std::span<SignedQuantizedValue>) noexcept;
using RuntimePack = void (*)(std::span<const SignedQuantizedValue>, std::span<u8>, u32, u32) noexcept;
using RuntimeUnpack = void (*)(std::span<const u8>, std::span<RawPackedValue>, u32, u32) noexcept;
using RuntimeDequantizeSignedF32 = void (*)(std::span<const SignedQuantizedValue>, f32, std::span<f32>) noexcept;
using RuntimeDequantizeSignedF64 = void (*)(std::span<const SignedQuantizedValue>, f64, std::span<f64>) noexcept;
using RuntimeDequantizeRawF32 = void (*)(std::span<const RawPackedValue>, f32, std::span<f32>) noexcept;
using RuntimeDequantizeRawF64 = void (*)(std::span<const RawPackedValue>, f64, std::span<f64>) noexcept;

struct RuntimeStageFunctions {
    StageBackend numerical_backend = StageBackend::Automatic;
    StageBackend integer_backend = StageBackend::Automatic;
    bool thread_safe = false;
    RuntimeQuantizeF32 quantize_f32 = nullptr;
    RuntimeQuantizeF64 quantize_f64 = nullptr;
    RuntimePack pack = nullptr;
    RuntimeUnpack unpack = nullptr;
    RuntimeDequantizeSignedF32 dequantize_signed_f32 = nullptr;
    RuntimeDequantizeSignedF64 dequantize_signed_f64 = nullptr;
    RuntimeDequantizeRawF32 dequantize_raw_f32 = nullptr;
    RuntimeDequantizeRawF64 dequantize_raw_f64 = nullptr;
};

// Resolves compiled, runtime-available independent stages into immutable
// width/layout-specialized callbacks. The callback set is valid for both
// compression and decompression and performs no further registry lookup.
#if defined(PERNIX_USE_COMPILED_LIB) || defined(PERNIX_BUILD_LIB)
PERNIX_API pernix_status resolve_runtime_stage_functions(StageBackend numerical_backend, StageBackend integer_backend,
                                                          u8 bit_width, u32 block_bytes,
                                                          RuntimeStageFunctions* output) noexcept;
#else
template <unsigned Bits, typename FloatT>
void header_scalar_quantize(std::span<const FloatT> input, const FloatT inverse_scale,
                            std::span<SignedQuantizedValue> output) noexcept {
    backend_implementation<backend::Scalar>::template quantize_unchecked<Bits>(input, inverse_scale, output);
}
template <unsigned Bits, usize BlockBytes>
void header_scalar_pack(std::span<const SignedQuantizedValue> input, std::span<u8> output, const u32 blocks,
                        const u32 block_bytes) noexcept {
    static_cast<void>(block_bytes);
    backend_implementation<backend::Scalar>::template pack_blocks_unchecked<Bits, BlockBytes>(input, output, blocks);
}
template <unsigned Bits, usize BlockBytes>
void header_scalar_unpack(std::span<const u8> input, std::span<RawPackedValue> output, const u32 blocks,
                          const u32 block_bytes) noexcept {
    static_cast<void>(block_bytes);
    backend_implementation<backend::Scalar>::template unpack_blocks_unchecked<Bits, BlockBytes>(input, output, blocks);
}
template <unsigned Bits, typename IntegerT, typename FloatT>
void header_scalar_dequantize(std::span<const IntegerT> input, const FloatT scale, std::span<FloatT> output) noexcept {
    backend_implementation<backend::Scalar>::template dequantize_unchecked<Bits>(input, scale, output);
}
template <typename FloatT, std::size_t... Index>
constexpr auto make_header_quantize_table(std::index_sequence<Index...>) {
    return std::array{&header_scalar_quantize<static_cast<unsigned>(Index + 1U), FloatT>...};
}
template <unsigned Bits, std::size_t... Index>
constexpr auto make_header_pack_layout_table(std::index_sequence<Index...>) {
    return std::array{&header_scalar_pack<Bits, static_cast<usize>(64U << Index)>...};
}
template <unsigned Bits, std::size_t... Index>
constexpr auto make_header_unpack_layout_table(std::index_sequence<Index...>) {
    return std::array{&header_scalar_unpack<Bits, static_cast<usize>(64U << Index)>...};
}
template <std::size_t... Index>
constexpr auto make_header_pack_table(std::index_sequence<Index...>) {
    return std::array{make_header_pack_layout_table<static_cast<unsigned>(Index + 1U)>(std::make_index_sequence<5>{})...};
}
template <std::size_t... Index>
constexpr auto make_header_unpack_table(std::index_sequence<Index...>) {
    return std::array{make_header_unpack_layout_table<static_cast<unsigned>(Index + 1U)>(std::make_index_sequence<5>{})...};
}
template <typename FloatT, typename IntegerT, std::size_t... Index>
constexpr auto make_header_dequantize_table(std::index_sequence<Index...>) {
    return std::array{&header_scalar_dequantize<static_cast<unsigned>(Index + 1U), IntegerT, FloatT>...};
}
inline pernix_status resolve_runtime_stage_functions(const StageBackend numerical_backend, const StageBackend integer_backend,
                                                      const u8 bit_width, const u32 block_bytes,
                                                      RuntimeStageFunctions* output) noexcept {
    if (output == nullptr) return PERNIX_STATUS_INVALID_ARGUMENT;
    if (!is_valid_bit_width(bit_width)) return PERNIX_STATUS_UNSUPPORTED_BIT_WIDTH;
    if (!is_valid_block_size(block_bytes)) return PERNIX_STATUS_UNSUPPORTED_BLOCK_SIZE;
    const auto valid_id = [](const StageBackend backend) {
        switch (backend) {
            case StageBackend::Automatic: case StageBackend::Scalar: case StageBackend::X86Bmi2:
            case StageBackend::X86Avx2: case StageBackend::X86Avx512F: case StageBackend::X86Avx512VBMI:
            case StageBackend::Arm64Neon: case StageBackend::Arm64Sve: case StageBackend::Arm64Sve2: return true;
        }
        return false;
    };
    if (!valid_id(numerical_backend) || !valid_id(integer_backend)) return PERNIX_STATUS_UNSUPPORTED_BACKEND;
    if ((numerical_backend != StageBackend::Automatic && numerical_backend != StageBackend::Scalar) ||
        (integer_backend != StageBackend::Automatic && integer_backend != StageBackend::Scalar)) {
        return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
    }
    usize block_index = 0;
    switch (block_bytes) {
        case 64: block_index = 0; break;
        case 128: block_index = 1; break;
        case 256: block_index = 2; break;
        case 512: block_index = 3; break;
        case 1024: block_index = 4; break;
        default: return PERNIX_STATUS_UNSUPPORTED_BLOCK_SIZE;
    }
    const usize width_index = static_cast<usize>(bit_width - 1U);
    static constexpr auto q32 = make_header_quantize_table<f32>(std::make_index_sequence<32>{});
    static constexpr auto q64 = make_header_quantize_table<f64>(std::make_index_sequence<32>{});
    static constexpr auto ds32 = make_header_dequantize_table<f32, SignedQuantizedValue>(std::make_index_sequence<32>{});
    static constexpr auto ds64 = make_header_dequantize_table<f64, SignedQuantizedValue>(std::make_index_sequence<32>{});
    static constexpr auto du32 = make_header_dequantize_table<f32, RawPackedValue>(std::make_index_sequence<32>{});
    static constexpr auto du64 = make_header_dequantize_table<f64, RawPackedValue>(std::make_index_sequence<32>{});
    static constexpr auto packers = make_header_pack_table(std::make_index_sequence<32>{});
    static constexpr auto unpackers = make_header_unpack_table(std::make_index_sequence<32>{});
    RuntimeStageFunctions candidate;
    candidate.numerical_backend = StageBackend::Scalar;
    candidate.integer_backend = StageBackend::Scalar;
    candidate.thread_safe = true;
    candidate.quantize_f32 = q32[width_index];
    candidate.quantize_f64 = q64[width_index];
    candidate.dequantize_signed_f32 = ds32[width_index];
    candidate.dequantize_signed_f64 = ds64[width_index];
    candidate.dequantize_raw_f32 = du32[width_index];
    candidate.dequantize_raw_f64 = du64[width_index];
    candidate.pack = packers[width_index][block_index];
    candidate.unpack = unpackers[width_index][block_index];
    *output = candidate;
    return PERNIX_STATUS_OK;
}
#endif
}  // namespace detail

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
pernix_status run_fused_compress(const internal::dispatch_registry::FusionBackendDescriptor* descriptor,
                                 const u8 bit_width, const u32 block_bytes, const std::span<const FloatT> input,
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
    if (descriptor == nullptr || !descriptor->capabilities.compiled || !descriptor->capabilities.batch ||
        descriptor->compress_f32 == nullptr || descriptor->compress_f64 == nullptr ||
        (descriptor->operations_and_types & CapabilityCompression) == 0 ||
        (descriptor->capabilities.block_size_mask & block_size_bit(block_bytes)) == 0 ||
        bit_width < descriptor->capabilities.min_bit_width || bit_width > descriptor->capabilities.max_bit_width ||
        (std::is_same_v<FloatT, f32> && (descriptor->operations_and_types & CapabilityF32) == 0) ||
        (std::is_same_v<FloatT, f64> && (descriptor->operations_and_types & CapabilityF64) == 0)) {
        current.fallback = PipelineFallbackReason::FusionNotCompiled;
        if (report) *report = current;
        return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
    }
    if (!fusion_runtime_supported(*descriptor, internal::get_cached_cpu_features())) {
        current.fallback = PipelineFallbackReason::CpuFeaturesUnavailable;
        if (report) *report = current;
        return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
    }
    if constexpr (::pernix::execution::is_openmp_policy_v<Policy>) {
        if (!descriptor->capabilities.thread_safe) {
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
pernix_status run_fused_compress(const internal::dispatch_registry::FusionBackend backend, const u8 bit_width,
                                 const u32 block_bytes, const std::span<const FloatT> input,
                                 const FloatT inverse_scale, const std::span<u8> output, const u32 blocks,
                                 const Policy policy, PipelineReport* report = nullptr) {
    const auto* descriptor = internal::dispatch_registry::find_fusion_backend(backend);
    return run_fused_compress(descriptor, bit_width, block_bytes, input, inverse_scale, output, blocks,
                              policy, report);
}

template <typename FloatT, ::pernix::execution::PolicyType Policy>
pernix_status run_fused_decompress(const internal::dispatch_registry::FusionBackendDescriptor* descriptor,
                                   const u8 bit_width, const u32 block_bytes, const std::span<const u8> input,
                                   const FloatT scale, const std::span<FloatT> output, const u32 blocks,
                                   const bool sign_values, const Policy policy, PipelineReport* report = nullptr) {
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
    if (descriptor == nullptr || !descriptor->capabilities.compiled || !descriptor->capabilities.batch ||
        descriptor->decompress_f32 == nullptr || descriptor->decompress_f64 == nullptr ||
        (descriptor->operations_and_types & CapabilityDecompression) == 0 ||
        (descriptor->capabilities.block_size_mask & block_size_bit(block_bytes)) == 0 ||
        bit_width < descriptor->capabilities.min_bit_width || bit_width > descriptor->capabilities.max_bit_width ||
        (std::is_same_v<FloatT, f32> && (descriptor->operations_and_types & CapabilityF32) == 0) ||
        (std::is_same_v<FloatT, f64> && (descriptor->operations_and_types & CapabilityF64) == 0) ||
        (sign_values && (descriptor->operations_and_types & CapabilitySignedValues) == 0) ||
        (!sign_values && (descriptor->operations_and_types & CapabilityUnsignedValues) == 0)) {
        current.fallback = PipelineFallbackReason::FusionNotCompiled;
        if (report) *report = current;
        return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
    }
    if (!fusion_runtime_supported(*descriptor, internal::get_cached_cpu_features())) {
        current.fallback = PipelineFallbackReason::CpuFeaturesUnavailable;
        if (report) *report = current;
        return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
    }
    if constexpr (::pernix::execution::is_openmp_policy_v<Policy>) {
        if (!descriptor->capabilities.thread_safe) {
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

template <typename FloatT, ::pernix::execution::PolicyType Policy>
pernix_status run_fused_decompress(const internal::dispatch_registry::FusionBackend backend, const u8 bit_width,
                                   const u32 block_bytes, const std::span<const u8> input, const FloatT scale,
                                   const std::span<FloatT> output, const u32 blocks, const bool sign_values,
                                   const Policy policy, PipelineReport* report = nullptr) {
    const auto* descriptor = internal::dispatch_registry::find_fusion_backend(backend);
    return run_fused_decompress(descriptor, bit_width, block_bytes, input, scale, output, blocks,
                                sign_values, policy, report);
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
        if (descriptor == nullptr || !descriptor->capabilities.compiled) return PipelineFallbackReason::FusionNotCompiled;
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
        if (strategy != PipelineStrategy::Staged && strategy != PipelineStrategy::Fused &&
            strategy != PipelineStrategy::Automatic) {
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
        if (strategy == PipelineStrategy::Staged || strategy == PipelineStrategy::Automatic ||
            fallback != PipelineFallbackReason::None) {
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
            (descriptor->capabilities.block_size_mask & internal::dispatch_registry::block_size_bit(static_cast<u32>(BlockBytes))) == 0 ||
            Bits < descriptor->capabilities.min_bit_width || Bits > descriptor->capabilities.max_bit_width ||
            !descriptor->capabilities.batch) {
            current.actual = PipelineStrategy::Staged;
            current.fallback = PipelineFallbackReason::FusionNotCompiled;
            const auto status = StagedCompressor::compress_blocks(input, inverse_scale, output, blocks, policy,
                                                                    &current.execution);
            if (report) *report = current;
            return status;
        }
        if constexpr (execution::is_openmp_policy_v<Policy>) {
            if (!descriptor->capabilities.thread_safe) {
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
        if (strategy != PipelineStrategy::Staged && strategy != PipelineStrategy::Fused &&
            strategy != PipelineStrategy::Automatic) {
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
        if (strategy == PipelineStrategy::Staged || strategy == PipelineStrategy::Automatic ||
            fallback != PipelineFallbackReason::None) {
            current.actual = PipelineStrategy::Staged;
            current.fallback = fallback;
            const auto status = StagedDecompressor::decompress_blocks(input, scale, output, blocks, sign_values, policy,
                                                                        &current.execution);
            if (report) *report = current;
            return status;
        }

        const auto* descriptor = internal::dispatch_registry::find_fusion_backend(decompress_fusion_backend);
        if (descriptor == nullptr || (descriptor->operations_and_types & internal::dispatch_registry::CapabilityDecompression) == 0 ||
            (descriptor->capabilities.block_size_mask & internal::dispatch_registry::block_size_bit(static_cast<u32>(BlockBytes))) == 0 ||
            Bits < descriptor->capabilities.min_bit_width || Bits > descriptor->capabilities.max_bit_width ||
            !descriptor->capabilities.batch ||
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
            if (!descriptor->capabilities.thread_safe) {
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

// Runtime selection for complete modern fused pipelines. Generic staged
// composition remains available through Pipeline<stage tags...>; legacy
// complete codecs remain available through Dispatcher.
enum class FusedPipelineBackend : u8 {
    Automatic,
    AVX2,
    AVX2_BMI2,
    AVX512F_VBMI,
    NEON,
    SVE,
    SVE2,
};

struct FusedPipelineReport {
    FusedPipelineBackend requested_backend = FusedPipelineBackend::Automatic;
    FusedPipelineBackend actual_backend = FusedPipelineBackend::Automatic;
    PipelineStrategy requested_strategy = PipelineStrategy::Fused;
    PipelineStrategy actual_strategy = PipelineStrategy::Fused;
    PipelineFallbackReason fallback = PipelineFallbackReason::None;
    execution::Report execution{};
};

class FusedPipelineDispatcher {
public:
    FusedPipelineDispatcher() = default;

    static pernix_status create(const FusedPipelineBackend requested, FusedPipelineDispatcher& output) noexcept {
        using namespace internal::dispatch_registry;
        FusedPipelineDispatcher candidate;
        candidate.requested_ = requested;
        const FusionBackend requested_backend = to_internal_backend(requested);
        if (requested == FusedPipelineBackend::Automatic) {
            // Registry order is a stable deterministic tie-break. It does not
            // claim that the first eligible implementation is fastest.
            for (const auto& descriptor : registered_fusion_backends()) {
                if (!descriptor.capabilities.compiled || !fusion_backend_available(descriptor.backend) ||
                    !descriptor.capabilities.batch || !descriptor.capabilities.thread_safe ||
                    !has_complete_runtime_contract(descriptor)) {
                    continue;
                }
                candidate.descriptor_ = &descriptor;
                candidate.backend_ = from_internal_backend(descriptor.backend);
                candidate.configured_ = true;
                output = candidate;
                return PERNIX_STATUS_OK;
            }
            return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
        }

        if (requested_backend == FusionBackend::None) return PERNIX_STATUS_UNSUPPORTED_BACKEND;
        const auto* descriptor = find_fusion_backend(requested_backend);
        if (descriptor == nullptr || !descriptor->capabilities.compiled || !fusion_backend_available(requested_backend) ||
            !descriptor->capabilities.batch || !descriptor->capabilities.thread_safe || !has_complete_runtime_contract(*descriptor)) {
            return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
        }
        candidate.descriptor_ = descriptor;
        candidate.backend_ = requested;
        candidate.configured_ = true;
        output = candidate;
        return PERNIX_STATUS_OK;
    }

    bool configured() const noexcept { return configured_; }
    FusedPipelineBackend backend() const noexcept { return configured_ ? backend_ : FusedPipelineBackend::Automatic; }
    std::string_view implementation_name() const noexcept {
        return descriptor_ == nullptr ? std::string_view{} : descriptor_->name;
    }
    PipelineStrategy strategy() const noexcept { return PipelineStrategy::Fused; }

    template <typename FloatT, execution::PolicyType Policy>
        requires(std::is_same_v<FloatT, f32> || std::is_same_v<FloatT, f64>)
    pernix_status compress_blocks(const u8 bit_width, const u32 block_bytes, const std::span<const FloatT> input,
                                  const FloatT inverse_scale, const std::span<u8> output, const u32 blocks,
                                  const Policy policy, FusedPipelineReport* report = nullptr) const {
        FusedPipelineReport current{requested_, backend_, PipelineStrategy::Fused, PipelineStrategy::Fused,
                                   PipelineFallbackReason::None, {}};
        if (!configured_ || descriptor_ == nullptr) {
            if (report) *report = current;
            return PERNIX_STATUS_INVALID_ARGUMENT;
        }
        PipelineReport pipeline_report{};
        const auto status = detail::run_fused_compress(descriptor_, bit_width, block_bytes, input, inverse_scale,
                                                        output, blocks, policy, &pipeline_report);
        current.fallback = pipeline_report.fallback;
        current.execution = pipeline_report.execution;
        if (report) *report = current;
        return status;
    }

    template <typename FloatT>
        requires(std::is_same_v<FloatT, f32> || std::is_same_v<FloatT, f64>)
    pernix_status compress_blocks(const u8 bit_width, const u32 block_bytes, const std::span<const FloatT> input,
                                  const FloatT inverse_scale, const std::span<u8> output, const u32 blocks,
                                  FusedPipelineReport* report = nullptr) const {
        return compress_blocks(bit_width, block_bytes, input, inverse_scale, output, blocks, execution::Sequential{}, report);
    }

    template <typename FloatT, execution::PolicyType Policy>
        requires(std::is_same_v<FloatT, f32> || std::is_same_v<FloatT, f64>)
    pernix_status decompress_blocks(const u8 bit_width, const u32 block_bytes, const std::span<const u8> input,
                                    const FloatT scale, const std::span<FloatT> output, const u32 blocks,
                                    const bool sign_values, const Policy policy, FusedPipelineReport* report = nullptr) const {
        FusedPipelineReport current{requested_, backend_, PipelineStrategy::Fused, PipelineStrategy::Fused,
                                   PipelineFallbackReason::None, {}};
        if (!configured_ || descriptor_ == nullptr) {
            if (report) *report = current;
            return PERNIX_STATUS_INVALID_ARGUMENT;
        }
        PipelineReport pipeline_report{};
        const auto status = detail::run_fused_decompress(descriptor_, bit_width, block_bytes, input, scale,
                                                          output, blocks, sign_values, policy, &pipeline_report);
        current.fallback = pipeline_report.fallback;
        current.execution = pipeline_report.execution;
        if (report) *report = current;
        return status;
    }

    template <typename FloatT>
        requires(std::is_same_v<FloatT, f32> || std::is_same_v<FloatT, f64>)
    pernix_status decompress_blocks(const u8 bit_width, const u32 block_bytes, const std::span<const u8> input,
                                    const FloatT scale, const std::span<FloatT> output, const u32 blocks,
                                    const bool sign_values, FusedPipelineReport* report = nullptr) const {
        return decompress_blocks(bit_width, block_bytes, input, scale, output, blocks, sign_values,
                                  execution::Sequential{}, report);
    }

private:
    static constexpr internal::dispatch_registry::FusionBackend to_internal_backend(const FusedPipelineBackend backend) noexcept {
        using internal::dispatch_registry::FusionBackend;
        switch (backend) {
            case FusedPipelineBackend::Automatic: return FusionBackend::None;
            case FusedPipelineBackend::AVX2: return FusionBackend::X86Avx2Avx2;
            case FusedPipelineBackend::AVX2_BMI2: return FusionBackend::X86Avx2Bmi2;
            case FusedPipelineBackend::AVX512F_VBMI: return FusionBackend::X86Avx512FVbmi;
            case FusedPipelineBackend::NEON: return FusionBackend::Arm64NeonNeon;
            case FusedPipelineBackend::SVE: return FusionBackend::Arm64SveSve;
            case FusedPipelineBackend::SVE2: return FusionBackend::Arm64SveSve2;
        }
        return FusionBackend::None;
    }

    static constexpr FusedPipelineBackend from_internal_backend(
        const internal::dispatch_registry::FusionBackend backend) noexcept {
        using internal::dispatch_registry::FusionBackend;
        switch (backend) {
            case FusionBackend::X86Avx2Avx2: return FusedPipelineBackend::AVX2;
            case FusionBackend::X86Avx2Bmi2: return FusedPipelineBackend::AVX2_BMI2;
            case FusionBackend::X86Avx512FVbmi: return FusedPipelineBackend::AVX512F_VBMI;
            case FusionBackend::Arm64NeonNeon: return FusedPipelineBackend::NEON;
            case FusionBackend::Arm64SveSve: return FusedPipelineBackend::SVE;
            case FusionBackend::Arm64SveSve2: return FusedPipelineBackend::SVE2;
            case FusionBackend::None: return FusedPipelineBackend::Automatic;
        }
        return FusedPipelineBackend::Automatic;
    }

    static constexpr bool has_complete_runtime_contract(const internal::dispatch_registry::FusionBackendDescriptor& descriptor) noexcept {
        using namespace internal::dispatch_registry;
        constexpr u16 expected = CapabilityF32 | CapabilityF64 | CapabilityCompression | CapabilityDecompression | CapabilityBatch |
                                 CapabilitySignedValues | CapabilityUnsignedValues | CapabilityThreadSafe;
        return (descriptor.operations_and_types & expected) == expected && descriptor.compress_f32 != nullptr &&
               descriptor.compress_f64 != nullptr && descriptor.decompress_f32 != nullptr && descriptor.decompress_f64 != nullptr &&
               descriptor.capabilities.min_bit_width == 1 && descriptor.capabilities.max_bit_width == 32 &&
               descriptor.capabilities.block_size_mask == kSupportedBlockSizeMask &&
               descriptor.capabilities.numerical_contract == NumericalContract::CanonicalModern;
    }

    FusedPipelineBackend requested_ = FusedPipelineBackend::Automatic;
    FusedPipelineBackend backend_ = FusedPipelineBackend::Automatic;
    const internal::dispatch_registry::FusionBackendDescriptor* descriptor_ = nullptr;
    bool configured_ = false;
};

struct RuntimePipelineRequest {
    u8 bit_width = 0;
    u32 block_bytes = 0;
    StageBackend numerical_backend = StageBackend::Automatic;
    StageBackend integer_backend = StageBackend::Automatic;
    PipelineStrategy strategy = PipelineStrategy::Automatic;
};

struct RuntimePipelineReport {
    StageBackend requested_numerical_backend = StageBackend::Automatic;
    StageBackend requested_integer_backend = StageBackend::Automatic;
    StageBackend numerical_backend = StageBackend::Automatic;
    StageBackend integer_backend = StageBackend::Automatic;
    PipelineStrategy requested_strategy = PipelineStrategy::Automatic;
    PipelineStrategy actual_strategy = PipelineStrategy::Staged;
    PipelineFallbackReason fallback = PipelineFallbackReason::None;
    execution::Report execution{};
};

// Resolves a runtime-selected pair of independent numerical and integer
// stages. Automatic backend and strategy choices are deliberately
// deterministic and conservative: unspecified stages resolve to Scalar and
// Automatic strategy resolves to Staged. Explicit Fused requires a registered
// compatible modern fused implementation. Legacy complete codecs remain
// available through Dispatcher, whose historical numerical contract is kept
// separate from this canonical modern pipeline interface.
class RuntimePipelineDispatcher {
public:
    RuntimePipelineDispatcher() = default;

    static pernix_status create(const RuntimePipelineRequest& request, RuntimePipelineDispatcher& output) noexcept {
        RuntimePipelineDispatcher candidate;
        candidate.requested_ = request;
        if (request.strategy != PipelineStrategy::Staged && request.strategy != PipelineStrategy::Fused &&
            request.strategy != PipelineStrategy::Automatic) {
            return PERNIX_STATUS_INVALID_ARGUMENT;
        }

        candidate.actual_strategy_ = request.strategy == PipelineStrategy::Fused ? PipelineStrategy::Fused
                                                                                    : PipelineStrategy::Staged;
        if (candidate.actual_strategy_ == PipelineStrategy::Staged) {
            const auto status = detail::resolve_runtime_stage_functions(request.numerical_backend, request.integer_backend,
                                                                          request.bit_width, request.block_bytes,
                                                                          &candidate.stages_);
            if (status != PERNIX_STATUS_OK) return status;
        } else {
            if (!detail::is_valid_bit_width(request.bit_width)) return PERNIX_STATUS_UNSUPPORTED_BIT_WIDTH;
            if (!detail::is_valid_block_size(request.block_bytes)) return PERNIX_STATUS_UNSUPPORTED_BLOCK_SIZE;
            if (!normalize_fusion_stage_backend(request.numerical_backend, candidate.stages_.numerical_backend) ||
                !normalize_fusion_stage_backend(request.integer_backend, candidate.stages_.integer_backend)) {
                return PERNIX_STATUS_UNSUPPORTED_BACKEND;
            }
            const auto fusion_backend = to_fusion_backend(candidate.stages_.numerical_backend,
                                                           candidate.stages_.integer_backend);
            if (fusion_backend == internal::dispatch_registry::FusionBackend::None) {
                return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
            }
            candidate.fusion_ = internal::dispatch_registry::find_fusion_backend(fusion_backend);
            constexpr u16 required_fusion_capabilities = internal::dispatch_registry::CapabilityF32 |
                internal::dispatch_registry::CapabilityF64 | internal::dispatch_registry::CapabilityCompression |
                internal::dispatch_registry::CapabilityDecompression | internal::dispatch_registry::CapabilityBatch |
                internal::dispatch_registry::CapabilitySignedValues | internal::dispatch_registry::CapabilityUnsignedValues;
            if (candidate.fusion_ == nullptr || !candidate.fusion_->capabilities.compiled ||
                !internal::dispatch_registry::fusion_backend_available(fusion_backend) ||
                !candidate.fusion_->capabilities.thread_safe || !candidate.fusion_->capabilities.batch ||
                (candidate.fusion_->operations_and_types & required_fusion_capabilities) != required_fusion_capabilities ||
                candidate.fusion_->compress_f32 == nullptr || candidate.fusion_->compress_f64 == nullptr ||
                candidate.fusion_->decompress_f32 == nullptr || candidate.fusion_->decompress_f64 == nullptr ||
                candidate.fusion_->capabilities.numerical_contract != internal::dispatch_registry::NumericalContract::CanonicalModern ||
                candidate.requested_.bit_width < candidate.fusion_->capabilities.min_bit_width ||
                candidate.requested_.bit_width > candidate.fusion_->capabilities.max_bit_width ||
                (candidate.fusion_->capabilities.block_size_mask &
                 internal::dispatch_registry::block_size_bit(candidate.requested_.block_bytes)) == 0) {
                return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
            }
            candidate.stages_.thread_safe = candidate.fusion_->capabilities.thread_safe;
        }
        candidate.configured_ = true;
        output = candidate;
        return PERNIX_STATUS_OK;
    }

    bool configured() const noexcept { return configured_; }
    StageBackend numerical_backend() const noexcept { return configured_ ? stages_.numerical_backend : StageBackend::Automatic; }
    StageBackend integer_backend() const noexcept { return configured_ ? stages_.integer_backend : StageBackend::Automatic; }
    PipelineStrategy strategy() const noexcept { return configured_ ? actual_strategy_ : PipelineStrategy::Automatic; }
    std::string_view implementation_name() const noexcept {
        if (!configured_) return {};
        if (actual_strategy_ == PipelineStrategy::Fused) return fusion_ == nullptr ? std::string_view{} : fusion_->name;
        return "generic-staged";
    }

    template <typename FloatT, execution::PolicyType Policy>
        requires(std::is_same_v<FloatT, f32> || std::is_same_v<FloatT, f64>)
    pernix_status compress_blocks(const std::span<const FloatT> input, const FloatT inverse_scale,
                                  const std::span<u8> output, const u32 blocks, const Policy policy,
                                  RuntimePipelineReport* report = nullptr) const {
        RuntimePipelineReport current = make_report();
        if (!configured_) {
            if (report) *report = current;
            return PERNIX_STATUS_INVALID_ARGUMENT;
        }
        const auto validation = detail::validate_compress_spans(requested_.bit_width, requested_.block_bytes,
                                                                 input, output, blocks);
        if (validation != PERNIX_STATUS_OK) {
            if (report) *report = current;
            return validation;
        }
        const usize values_per_block = detail::elements_per_block(requested_.bit_width, requested_.block_bytes);
        const usize input_values = values_per_block * blocks;
        const usize output_bytes = static_cast<usize>(requested_.block_bytes) * blocks;
        if (!detail::is_valid_scale(inverse_scale) || detail::spans_overlap(input.first(input_values), output.first(output_bytes))) {
            if (report) *report = current;
            return PERNIX_STATUS_INVALID_ARGUMENT;
        }
        if (actual_strategy_ == PipelineStrategy::Fused) {
            PipelineReport fused_report{};
            const auto status = detail::run_fused_compress(fusion_, requested_.bit_width, requested_.block_bytes,
                                                            input, inverse_scale, output, blocks, policy, &fused_report);
            current.fallback = fused_report.fallback;
            current.execution = fused_report.execution;
            if (report) *report = current;
            return status;
        }
        if constexpr (execution::is_openmp_policy_v<Policy>) {
            if (!stages_.thread_safe) {
                if (report) *report = current;
                return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
            }
        }

        const auto status = execution::execute_ranges(policy, blocks, values_per_block * sizeof(FloatT),
            [&](const execution::Range range) {
                alignas(64) std::array<detail::SignedQuantizedValue, 2U * 1024U * 8U> quantized{};
                const u64 range_end = range.first + range.count;
                for (u64 first_block = range.first; first_block < range_end;) {
                    const u32 tile_blocks = static_cast<u32>(range_end - first_block >= 2U ? 2U : 1U);
                    const usize tile_values = values_per_block * tile_blocks;
                    const usize value_offset = static_cast<usize>(first_block) * values_per_block;
                    const usize byte_offset = static_cast<usize>(first_block) * requested_.block_bytes;
                    const auto source = input.subspan(value_offset, tile_values);
                    const auto destination = output.subspan(byte_offset, static_cast<usize>(tile_blocks) * requested_.block_bytes);
                    const std::span<detail::SignedQuantizedValue> quantized_tile(quantized.data(), tile_values);
                    if constexpr (std::is_same_v<FloatT, f32>) stages_.quantize_f32(source, inverse_scale, quantized_tile);
                    else stages_.quantize_f64(source, inverse_scale, quantized_tile);
                    stages_.pack(quantized_tile, destination, tile_blocks, requested_.block_bytes);
                    first_block += tile_blocks;
                }
                return PERNIX_STATUS_OK;
            }, &current.execution);
        if (report) *report = current;
        return status;
    }

    template <typename FloatT>
        requires(std::is_same_v<FloatT, f32> || std::is_same_v<FloatT, f64>)
    pernix_status compress_blocks(const std::span<const FloatT> input, const FloatT inverse_scale,
                                  const std::span<u8> output, const u32 blocks,
                                  RuntimePipelineReport* report = nullptr) const {
        return compress_blocks(input, inverse_scale, output, blocks, execution::Sequential{}, report);
    }

    template <typename FloatT, execution::PolicyType Policy>
        requires(std::is_same_v<FloatT, f32> || std::is_same_v<FloatT, f64>)
    pernix_status decompress_blocks(const std::span<const u8> input, const FloatT scale,
                                    const std::span<FloatT> output, const u32 blocks, const bool sign_values,
                                    const Policy policy, RuntimePipelineReport* report = nullptr) const {
        RuntimePipelineReport current = make_report();
        if (!configured_) {
            if (report) *report = current;
            return PERNIX_STATUS_INVALID_ARGUMENT;
        }
        const auto validation = detail::validate_decompress_spans(requested_.bit_width, requested_.block_bytes,
                                                                   input, output, blocks);
        if (validation != PERNIX_STATUS_OK) {
            if (report) *report = current;
            return validation;
        }
        const usize values_per_block = detail::elements_per_block(requested_.bit_width, requested_.block_bytes);
        const usize input_bytes = static_cast<usize>(requested_.block_bytes) * blocks;
        const usize output_values = values_per_block * blocks;
        if (!detail::is_valid_scale(scale) || detail::spans_overlap(input.first(input_bytes), output.first(output_values))) {
            if (report) *report = current;
            return PERNIX_STATUS_INVALID_ARGUMENT;
        }
        if (actual_strategy_ == PipelineStrategy::Fused) {
            PipelineReport fused_report{};
            const auto status = detail::run_fused_decompress(fusion_, requested_.bit_width, requested_.block_bytes,
                                                               input, scale, output, blocks, sign_values, policy, &fused_report);
            current.fallback = fused_report.fallback;
            current.execution = fused_report.execution;
            if (report) *report = current;
            return status;
        }
        if constexpr (execution::is_openmp_policy_v<Policy>) {
            if (!stages_.thread_safe) {
                if (report) *report = current;
                return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
            }
        }

        const auto status = execution::execute_ranges(policy, blocks, values_per_block * sizeof(FloatT),
            [&](const execution::Range range) {
                alignas(64) std::array<detail::RawPackedValue, 2U * 1024U * 8U> raw{};
                alignas(64) std::array<detail::SignedQuantizedValue, 2U * 1024U * 8U> signed_values{};
                const u64 range_end = range.first + range.count;
                for (u64 first_block = range.first; first_block < range_end;) {
                    const u32 tile_blocks = static_cast<u32>(range_end - first_block >= 2U ? 2U : 1U);
                    const usize tile_values = values_per_block * tile_blocks;
                    const usize value_offset = static_cast<usize>(first_block) * values_per_block;
                    const usize byte_offset = static_cast<usize>(first_block) * requested_.block_bytes;
                    const auto source = input.subspan(byte_offset, static_cast<usize>(tile_blocks) * requested_.block_bytes);
                    const auto destination = output.subspan(value_offset, tile_values);
                    const std::span<detail::RawPackedValue> raw_tile(raw.data(), tile_values);
                    stages_.unpack(source, raw_tile, tile_blocks, requested_.block_bytes);
                    if (sign_values) {
                        for (usize index = 0; index < tile_values; ++index) {
                            signed_values[index] = sign_extend_runtime(raw_tile[index], requested_.bit_width);
                        }
                        const std::span<const detail::SignedQuantizedValue> signed_tile(signed_values.data(), tile_values);
                        if constexpr (std::is_same_v<FloatT, f32>) stages_.dequantize_signed_f32(signed_tile, scale, destination);
                        else stages_.dequantize_signed_f64(signed_tile, scale, destination);
                    } else if constexpr (std::is_same_v<FloatT, f32>) {
                        stages_.dequantize_raw_f32(raw_tile, scale, destination);
                    } else {
                        stages_.dequantize_raw_f64(raw_tile, scale, destination);
                    }
                    first_block += tile_blocks;
                }
                return PERNIX_STATUS_OK;
            }, &current.execution);
        if (report) *report = current;
        return status;
    }

    template <typename FloatT>
        requires(std::is_same_v<FloatT, f32> || std::is_same_v<FloatT, f64>)
    pernix_status decompress_blocks(const std::span<const u8> input, const FloatT scale,
                                    const std::span<FloatT> output, const u32 blocks, const bool sign_values,
                                    RuntimePipelineReport* report = nullptr) const {
        return decompress_blocks(input, scale, output, blocks, sign_values, execution::Sequential{}, report);
    }

private:
    static constexpr bool normalize_fusion_stage_backend(const StageBackend requested, StageBackend& resolved) noexcept {
        switch (requested) {
            case StageBackend::Automatic: resolved = StageBackend::Scalar; return true;
            case StageBackend::Scalar:
            case StageBackend::X86Bmi2:
            case StageBackend::X86Avx2:
            case StageBackend::X86Avx512F:
            case StageBackend::X86Avx512VBMI:
            case StageBackend::Arm64Neon:
            case StageBackend::Arm64Sve:
            case StageBackend::Arm64Sve2:
                resolved = requested;
                return true;
        }
        return false;
    }

    static constexpr internal::dispatch_registry::FusionBackend to_fusion_backend(
        const StageBackend numerical, const StageBackend integer) noexcept {
        using internal::dispatch_registry::FusionBackend;
        if (numerical == StageBackend::X86Avx2 && integer == StageBackend::X86Avx2) return FusionBackend::X86Avx2Avx2;
        if (numerical == StageBackend::X86Avx2 && integer == StageBackend::X86Bmi2) return FusionBackend::X86Avx2Bmi2;
        if (numerical == StageBackend::X86Avx512F && integer == StageBackend::X86Avx512VBMI) return FusionBackend::X86Avx512FVbmi;
        if (numerical == StageBackend::Arm64Neon && integer == StageBackend::Arm64Neon) return FusionBackend::Arm64NeonNeon;
        if (numerical == StageBackend::Arm64Sve && integer == StageBackend::Arm64Sve) return FusionBackend::Arm64SveSve;
        if (numerical == StageBackend::Arm64Sve && integer == StageBackend::Arm64Sve2) return FusionBackend::Arm64SveSve2;
        return FusionBackend::None;
    }

    static detail::SignedQuantizedValue sign_extend_runtime(const detail::RawPackedValue value, const u8 bits) noexcept {
        if (bits == 1) return static_cast<detail::SignedQuantizedValue>(value & 1U);
        const u32 mask = bits == 32 ? 0xFFFFFFFFU : (u32{1} << bits) - 1U;
        const u32 masked = value & mask;
        const u32 sign_bit = u32{1} << (bits - 1U);
        const i64 extended = (masked & sign_bit) != 0 ? static_cast<i64>(masked) - (i64{1} << bits)
                                                       : static_cast<i64>(masked);
        return static_cast<detail::SignedQuantizedValue>(extended);
    }

    RuntimePipelineReport make_report() const noexcept {
        return {requested_.numerical_backend, requested_.integer_backend, stages_.numerical_backend,
                stages_.integer_backend, requested_.strategy, actual_strategy_, PipelineFallbackReason::None, {}};
    }

    RuntimePipelineRequest requested_{};
    detail::RuntimeStageFunctions stages_{};
    const internal::dispatch_registry::FusionBackendDescriptor* fusion_ = nullptr;
    PipelineStrategy actual_strategy_ = PipelineStrategy::Staged;
    bool configured_ = false;
};
}  // namespace pernix

#endif  // PERNIX_PIPELINE_HPP
