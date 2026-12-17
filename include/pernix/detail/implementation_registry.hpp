#ifndef PERNIX_DETAIL_IMPLEMENTATION_REGISTRY_HPP
#define PERNIX_DETAIL_IMPLEMENTATION_REGISTRY_HPP

#include <pernix/detail/cpu_features.hpp>
#include <pernix/detail/layout.hpp>
#include <pernix/dispatch/select.h>

#include <array>
#include <initializer_list>
#include <span>
#include <string_view>
#include <type_traits>

namespace pernix::internal {
namespace dispatch_registry {
using SelectBlockF32            = Kernel<KernelBlockF32Func> (*)(u8, u32);
using SelectBlocksF32           = Kernel<KernelBlocksF32Func> (*)(u8, u32);
using SelectBlockF64            = Kernel<KernelBlockF64Func> (*)(u8, u32);
using SelectBlocksF64           = Kernel<KernelBlocksF64Func> (*)(u8, u32);
using SelectDecompressBlockF32  = Kernel<KernelBlockF32Func> (*)(u8, u32, bool);
using SelectDecompressBlocksF32 = Kernel<KernelBlocksF32Func> (*)(u8, u32, bool);
using SelectDecompressBlockF64  = Kernel<KernelBlockF64Func> (*)(u8, u32, bool);
using SelectDecompressBlocksF64 = Kernel<KernelBlocksF64Func> (*)(u8, u32, bool);

enum CpuFeature : u32 {
    CpuAvx2       = 1U << 0U,
    CpuBmi2       = 1U << 1U,
    CpuAvx512F    = 1U << 2U,
    CpuAvx512Dq   = 1U << 3U,
    CpuAvx512Bw   = 1U << 4U,
    CpuAvx512Vl   = 1U << 5U,
    CpuAvx512Vbmi = 1U << 6U,
    CpuNeon       = 1U << 7U,
    CpuSve2       = 1U << 8U,
    CpuSve        = 1U << 9U,
};

enum BackendCapability : u16 {
    CapabilityF32            = 1U << 0U,
    CapabilityF64            = 1U << 1U,
    CapabilityCompression    = 1U << 2U,
    CapabilityDecompression  = 1U << 3U,
    CapabilityBatch          = 1U << 4U,
    CapabilityQuantization   = 1U << 5U,
    CapabilityDequantization = 1U << 6U,
    CapabilityPacking        = 1U << 7U,
    CapabilityUnpacking      = 1U << 8U,
    CapabilitySignedValues   = 1U << 9U,
    CapabilityUnsignedValues = 1U << 10U,
    CapabilityThreadSafe     = 1U << 11U,
};

enum class NumericalContract : u8 {
    CanonicalModern,
    LegacyUnspecified,
};

// Shared configuration and execution facts for every registered CPU
// implementation. Category-specific descriptors keep their own operation
// masks and callbacks, while compile/runtime availability and layout limits
// use this common representation.
struct CapabilitySet {
    u32 required_cpu_features;
    bool compiled;
    u8 min_bit_width;
    u8 max_bit_width;
    u16 block_size_mask;
    bool batch;
    bool thread_safe;
    NumericalContract numerical_contract = NumericalContract::CanonicalModern;
};

struct CodecCapabilities {
    CapabilitySet common;
    u16 operations_and_types;
    std::array<u16, 33> compression_block_sizes_by_width;
    std::array<u16, 33> decompression_block_sizes_by_width;
};

inline constexpr u16 kSupportedBlockSizeMask = (1U << 0U) | (1U << 1U) | (1U << 2U) | (1U << 3U) | (1U << 4U);
inline constexpr u16 kCodecCapabilities      = CapabilityF32 | CapabilityF64 | CapabilityCompression | CapabilityDecompression |
                                          CapabilityBatch | CapabilitySignedValues | CapabilityUnsignedValues | CapabilityThreadSafe;
inline constexpr u16 kScalarCodecCapabilities = kCodecCapabilities | CapabilityQuantization | CapabilityDequantization |
                                                CapabilityPacking | CapabilityUnpacking;
inline constexpr u16 kDecompressionCapabilities = CapabilityF32 | CapabilityF64 | CapabilityDecompression | CapabilityBatch |
                                                  CapabilitySignedValues | CapabilityUnsignedValues | CapabilityThreadSafe;

constexpr std::array<u16, 33> all_width_block_masks(const u16 block_mask) noexcept {
    std::array<u16, 33> masks{};
    for (usize bits = 1; bits < masks.size(); ++bits) {
        masks[bits] = block_mask;
    }
    return masks;
}

constexpr u16 block_size_bit(const u32 block_size) noexcept {
    switch (block_size) {
        case 64:
            return 1U << 0U;
        case 128:
            return 1U << 1U;
        case 256:
            return 1U << 2U;
        case 512:
            return 1U << 3U;
        case 1024:
            return 1U << 4U;
        default:
            return 0;
    }
}

constexpr bool avx2_compression_store_fits(const u8 bit_width, const u32 block_size) noexcept {
    if (bit_width == 0) {
        return false;
    }
    const u32 values              = (block_size * 8U) / bit_width;
    const u32 iterations          = values / 8U;
    const u32 remainder           = values % 8U;
    const u32 full_store_bytes    = ((static_cast<u32>(bit_width) + 3U) / 4U) * 4U;
    const u64 last_full_store_end = iterations == 0 ? 0U : static_cast<u64>(iterations - 1U) * bit_width + full_store_bytes;
    const u64 tail_store_end      = static_cast<u64>(iterations) * bit_width + ((static_cast<u64>(bit_width) * remainder + 7U) / 8U);
    return last_full_store_end <= block_size && tail_store_end <= block_size;
}

constexpr CodecCapabilities make_codec_capabilities(const Backend backend, const u32 required_cpu_features,
                                                     const u16 operations_and_types) noexcept {
    auto compress_masks   = all_width_block_masks(kSupportedBlockSizeMask);
    auto decompress_masks = all_width_block_masks(kSupportedBlockSizeMask);
    if (backend == Backend::X86Avx2) {
        for (u8 bits = 1; bits <= 24; ++bits) {
            u16 supported_blocks = 0;
            for (const u32 block_size : {64U, 128U, 256U, 512U, 1024U}) {
                if (avx2_compression_store_fits(bits, block_size)) {
                    supported_blocks |= block_size_bit(block_size);
                }
            }
            compress_masks[bits] = supported_blocks;
        }
    }
    const u8 maximum_width = backend == Backend::Fallback ? 32 : 24;
    CapabilitySet common{required_cpu_features, true, 1, maximum_width, kSupportedBlockSizeMask, true,
                         (operations_and_types & CapabilityThreadSafe) != 0};
    if (backend != Backend::Fallback) common.numerical_contract = NumericalContract::LegacyUnspecified;
    return {common,
            operations_and_types, compress_masks, decompress_masks};
}

struct BackendDescriptor {
    Backend backend;
    std::string_view name;
    CodecCapabilities capabilities;
    SelectBlockF32 compress_block_f32;
    SelectBlocksF32 compress_blocks_f32;
    SelectBlockF64 compress_block_f64;
    SelectBlocksF64 compress_blocks_f64;
    SelectDecompressBlockF32 decompress_block_f32;
    SelectDecompressBlocksF32 decompress_blocks_f32;
    SelectDecompressBlockF64 decompress_block_f64;
    SelectDecompressBlocksF64 decompress_blocks_f64;
};

#define PERNIX_BACKEND_DESCRIPTOR(BACKEND, PREFIX, NAME, FEATURES, CAPABILITIES)                                                          \
    BackendDescriptor {                                                                                                                   \
        Backend::BACKEND, NAME, make_codec_capabilities(Backend::BACKEND, FEATURES, CAPABILITIES), &select_##PREFIX##_compress_block_f32,  \
            &select_##PREFIX##_compress_blocks_f32, &select_##PREFIX##_compress_block_f64, &select_##PREFIX##_compress_blocks_f64,        \
            &select_##PREFIX##_decompress_block_f32, &select_##PREFIX##_decompress_blocks_f32, &select_##PREFIX##_decompress_block_f64,   \
            &select_##PREFIX##_decompress_blocks_f64                                                                                      \
    }

inline constexpr BackendDescriptor kBackendDescriptors[] = {
    PERNIX_BACKEND_DESCRIPTOR(Fallback, fallback, "scalar", 0U, kScalarCodecCapabilities),
#if defined(PERNIX_BUILD_FALLBACK_STDPAR)
    PERNIX_BACKEND_DESCRIPTOR(FallbackStdpar, fallback_stdpar, "stdpar", 0U, kCodecCapabilities),
#endif
#if defined(PERNIX_BUILD_X86_AVX512_VBMI)
    PERNIX_BACKEND_DESCRIPTOR(X86Avx512Vbmi, avx512vbmi, "x86-avx512-vbmi",
                              CpuAvx512F | CpuAvx512Dq | CpuAvx512Bw | CpuAvx512Vl | CpuAvx512Vbmi, kCodecCapabilities),
#endif
#if defined(PERNIX_BUILD_X86_BMI2)
    // This retained complete codec uses AVX2 numerical kernels plus BMI2
    // packing. The independent BMI2 stage above remains BMI2-only.
    PERNIX_BACKEND_DESCRIPTOR(X86Bmi2, bmi2, "x86-bmi2", CpuAvx2 | CpuBmi2, kCodecCapabilities),
#endif
#if defined(PERNIX_BUILD_X86_AVX2)
    PERNIX_BACKEND_DESCRIPTOR(X86Avx2, avx2, "x86-avx2", CpuAvx2, kCodecCapabilities),
#endif
#if defined(PERNIX_BUILD_ARM64_SVE2)
    PERNIX_BACKEND_DESCRIPTOR(Arm64Sve, sve2, "arm64-sve2", CpuSve | CpuSve2, 0U),
#endif
#if defined(PERNIX_BUILD_ARM64_NEON)
    PERNIX_BACKEND_DESCRIPTOR(Arm64Neon, neon, "arm64-neon", CpuNeon, kDecompressionCapabilities),
#endif
};

#undef PERNIX_BACKEND_DESCRIPTOR

constexpr u32 cpu_feature_mask(const CpuFeatures& features) noexcept {
    u32 mask = 0;
    if (features.avx2) {
        mask |= CpuAvx2;
    }
    if (features.bmi2) {
        mask |= CpuBmi2;
    }
    if (features.avx512f) {
        mask |= CpuAvx512F;
    }
    if (features.avx512dq) {
        mask |= CpuAvx512Dq;
    }
    if (features.avx512bw) {
        mask |= CpuAvx512Bw;
    }
    if (features.avx512vl) {
        mask |= CpuAvx512Vl;
    }
    if (features.avx512vbmi) {
        mask |= CpuAvx512Vbmi;
    }
    if (features.neon) {
        mask |= CpuNeon;
    }
    if (features.sve) {
        mask |= CpuSve;
    }
    if (features.sve2) {
        mask |= CpuSve2;
    }
    return mask;
}

enum class StageBackend : u8 {
    Scalar,
    X86Bmi2,
    X86Avx2,
    X86Avx512F,
    X86Avx512VBMI,
    Arm64Neon,
    Arm64Sve,
    Arm64Sve2,
};

enum StageOperation : u8 {
    StageQuantization   = 1U << 0U,
    StageDequantization = 1U << 1U,
    StagePacking        = 1U << 2U,
    StageUnpacking      = 1U << 3U,
};

enum StageValueRepresentation : u8 {
    StageFloat32 = 1U << 0U,
    StageFloat64 = 1U << 1U,
    StageSignedI32 = 1U << 2U,
    StageRawU32 = 1U << 3U,
    StagePackedBytes = 1U << 4U,
};

enum class FusionBackend : u8 {
    None,
    X86Avx2Avx2,
    X86Avx2Bmi2,
    X86Avx512FVbmi,
    Arm64NeonNeon,
    Arm64SveSve,
    Arm64SveSve2,
};

using FusionCompressF32 = pernix_status (*)(u8, u32, const f32*, f32, u8*, u32) noexcept;
using FusionCompressF64 = pernix_status (*)(u8, u32, const f64*, f64, u8*, u32) noexcept;
using FusionDecompressF32 = pernix_status (*)(u8, u32, const u8*, f32, f32*, u32, bool) noexcept;
using FusionDecompressF64 = pernix_status (*)(u8, u32, const u8*, f64, f64*, u32, bool) noexcept;

struct FusionBackendDescriptor {
    FusionBackend backend;
    std::string_view name;
    StageBackend quantize_backend;
    StageBackend pack_backend;
    StageBackend unpack_backend;
    StageBackend dequantize_backend;
    CapabilitySet capabilities;
    u16 operations_and_types;
    FusionCompressF32 compress_f32;
    FusionCompressF64 compress_f64;
    FusionDecompressF32 decompress_f32;
    FusionDecompressF64 decompress_f64;
};

constexpr bool fusion_runtime_supported(const FusionBackendDescriptor& descriptor, const CpuFeatures& features) noexcept {
    const u32 detected = cpu_feature_mask(features);
    return descriptor.capabilities.compiled && (detected & descriptor.capabilities.required_cpu_features) ==
                                                     descriptor.capabilities.required_cpu_features;
}

inline constexpr u16 kRegisterFusionCapabilities = CapabilityF32 | CapabilityF64 | CapabilityCompression |
                                                   CapabilityDecompression | CapabilityBatch | CapabilitySignedValues |
                                                   CapabilityUnsignedValues | CapabilityThreadSafe;

#if defined(PERNIX_BUILD_LIB) || defined(PERNIX_USE_COMPILED_LIB)
PERNIX_API const FusionBackendDescriptor* find_fusion_backend(FusionBackend backend) noexcept;
PERNIX_API std::span<const FusionBackendDescriptor> registered_fusion_backends() noexcept;
PERNIX_API bool fusion_backend_available(FusionBackend backend) noexcept;
#else
inline const FusionBackendDescriptor* find_fusion_backend(FusionBackend) noexcept { return nullptr; }
inline std::span<const FusionBackendDescriptor> registered_fusion_backends() noexcept { return {}; }
inline bool fusion_backend_available(FusionBackend) noexcept { return false; }
#endif

struct StageCapabilities {
    CapabilitySet common;
    u8 operations;
    u8 value_representations;
};

struct StageBackendDescriptor {
    StageBackend backend;
    std::string_view name;
    StageCapabilities capabilities;
};

inline constexpr u8 kScalarStageOperations = StageQuantization | StageDequantization | StagePacking | StageUnpacking;
inline constexpr u8 kScalarStageValues = StageFloat32 | StageFloat64 | StageSignedI32 | StageRawU32 | StagePackedBytes;
inline constexpr u8 kBmi2StageOperations = StagePacking | StageUnpacking;
inline constexpr u8 kBmi2StageValues = StageSignedI32 | StageRawU32 | StagePackedBytes;
inline constexpr u8 kAvx2StageOperations   = StageQuantization | StageDequantization | StagePacking | StageUnpacking;
inline constexpr u8 kAvx2StageValues       = StageFloat32 | StageFloat64 | StageSignedI32 | StageRawU32 | StagePackedBytes;
inline constexpr u8 kAvx512FStageOperations = StageQuantization | StageDequantization;
inline constexpr u8 kAvx512FStageValues = StageFloat32 | StageFloat64 | StageSignedI32 | StageRawU32;
inline constexpr u8 kAvx512VBMIStageOperations = StagePacking | StageUnpacking;
inline constexpr u8 kAvx512VBMIStageValues = StageSignedI32 | StageRawU32 | StagePackedBytes;
inline constexpr u8 kNeonStageOperations = StageQuantization | StageDequantization | StagePacking | StageUnpacking;
inline constexpr u8 kNeonStageValues = StageFloat32 | StageFloat64 | StageSignedI32 | StageRawU32 | StagePackedBytes;
inline constexpr u8 kSveStageOperations = StageQuantization | StageDequantization | StagePacking | StageUnpacking;
inline constexpr u8 kSveStageValues = StageFloat32 | StageFloat64 | StageSignedI32 | StageRawU32 | StagePackedBytes;
inline constexpr u8 kSve2StageOperations = StagePacking | StageUnpacking;
inline constexpr u8 kSve2StageValues = StageSignedI32 | StageRawU32 | StagePackedBytes;

constexpr StageCapabilities make_stage_capabilities(const u32 required_cpu_features, const bool compiled,
                                                     const u8 operations, const u8 value_representations) noexcept {
    return {{required_cpu_features, compiled, 1, 32, kSupportedBlockSizeMask, true, true}, operations, value_representations};
}

inline constexpr StageBackendDescriptor kStageBackendDescriptors[] = {
    {StageBackend::Scalar, "scalar", make_stage_capabilities(0U, true, kScalarStageOperations, kScalarStageValues)},
#if defined(PERNIX_BUILD_X86_BMI2_STAGES)
    {StageBackend::X86Bmi2, "x86-bmi2", make_stage_capabilities(CpuBmi2, true, kBmi2StageOperations, kBmi2StageValues)},
#else
    {StageBackend::X86Bmi2, "x86-bmi2", make_stage_capabilities(CpuBmi2, false, kBmi2StageOperations, kBmi2StageValues)},
#endif
#if defined(PERNIX_BUILD_X86_AVX2_STAGES)
    {StageBackend::X86Avx2, "x86-avx2", make_stage_capabilities(CpuAvx2, true, kAvx2StageOperations, kAvx2StageValues)},
#else
    {StageBackend::X86Avx2, "x86-avx2", make_stage_capabilities(CpuAvx2, false, kAvx2StageOperations, kAvx2StageValues)},
#endif
#if defined(PERNIX_BUILD_X86_AVX512F_STAGES)
    {StageBackend::X86Avx512F, "x86-avx512f", make_stage_capabilities(CpuAvx512F, true, kAvx512FStageOperations, kAvx512FStageValues)},
#else
    {StageBackend::X86Avx512F, "x86-avx512f", make_stage_capabilities(CpuAvx512F, false, kAvx512FStageOperations, kAvx512FStageValues)},
#endif
#if defined(PERNIX_BUILD_X86_AVX512VBMI_STAGES)
    {StageBackend::X86Avx512VBMI, "x86-avx512vbmi",
     make_stage_capabilities(CpuAvx512F | CpuAvx512Bw | CpuAvx512Vbmi, true, kAvx512VBMIStageOperations, kAvx512VBMIStageValues)},
#else
    {StageBackend::X86Avx512VBMI, "x86-avx512vbmi",
     make_stage_capabilities(CpuAvx512F | CpuAvx512Bw | CpuAvx512Vbmi, false, kAvx512VBMIStageOperations, kAvx512VBMIStageValues)},
#endif
#if defined(PERNIX_BUILD_ARM64_NEON_STAGES)
    {StageBackend::Arm64Neon, "arm64-neon", make_stage_capabilities(CpuNeon, true, kNeonStageOperations, kNeonStageValues)},
#else
    {StageBackend::Arm64Neon, "arm64-neon", make_stage_capabilities(CpuNeon, false, kNeonStageOperations, kNeonStageValues)},
#endif
#if defined(PERNIX_BUILD_ARM64_SVE_STAGES)
    {StageBackend::Arm64Sve, "arm64-sve", make_stage_capabilities(CpuSve, true, kSveStageOperations, kSveStageValues)},
#else
    {StageBackend::Arm64Sve, "arm64-sve", make_stage_capabilities(CpuSve, false, kSveStageOperations, kSveStageValues)},
#endif
#if defined(PERNIX_BUILD_ARM64_SVE2_STAGES)
    {StageBackend::Arm64Sve2, "arm64-sve2", make_stage_capabilities(CpuSve | CpuSve2, true, kSve2StageOperations, kSve2StageValues)},
#else
    {StageBackend::Arm64Sve2, "arm64-sve2", make_stage_capabilities(CpuSve | CpuSve2, false, kSve2StageOperations, kSve2StageValues)},
#endif
};

constexpr const StageBackendDescriptor* find_stage_backend(const StageBackend backend) noexcept {
    for (const auto& descriptor : kStageBackendDescriptors) {
        if (descriptor.backend == backend) {
            return &descriptor;
        }
    }
    return nullptr;
}

constexpr bool supports_stage_operation(const StageBackendDescriptor& descriptor, const StageOperation operation,
                                        const u8 bit_width, const u32 block_size, const u8 value_representation,
                                        const bool batch = false, const bool parallel = false) noexcept {
    if (!descriptor.capabilities.common.compiled || bit_width < descriptor.capabilities.common.min_bit_width ||
        bit_width > descriptor.capabilities.common.max_bit_width ||
        (descriptor.capabilities.common.block_size_mask & block_size_bit(block_size)) == 0 ||
        (descriptor.capabilities.operations & static_cast<u8>(operation)) == 0 ||
        (descriptor.capabilities.value_representations & value_representation) != value_representation ||
        (batch && !descriptor.capabilities.common.batch) || (parallel && !descriptor.capabilities.common.thread_safe)) {
        return false;
    }
    return true;
}

constexpr bool stage_runtime_supported(const StageBackendDescriptor& descriptor, const CpuFeatures& features) noexcept {
    const u32 detected = cpu_feature_mask(features);
    return descriptor.capabilities.common.compiled &&
           (detected & descriptor.capabilities.common.required_cpu_features) == descriptor.capabilities.common.required_cpu_features;
}

inline bool stage_backend_available(const StageBackend backend) noexcept {
    const auto* descriptor = find_stage_backend(backend);
    return descriptor != nullptr && stage_runtime_supported(*descriptor, get_cached_cpu_features());
}

constexpr bool is_known_backend(const Backend backend) noexcept {
    switch (backend) {
        case Backend::Auto:
        case Backend::Fallback:
        case Backend::X86Avx2:
        case Backend::X86Bmi2:
        case Backend::X86Avx512Vbmi:
        case Backend::Arm64Neon:
        case Backend::Arm64Sve:
        case Backend::FallbackStdpar:
            return true;
        default:
            return false;
    }
}

constexpr const BackendDescriptor* find_backend(const Backend backend) noexcept {
    for (const auto& descriptor : kBackendDescriptors) {
        if (descriptor.backend == backend) {
            return &descriptor;
        }
    }
    return nullptr;
}

constexpr bool supports(const BackendDescriptor& descriptor, const CpuFeatures& features) noexcept {
    const u32 detected             = cpu_feature_mask(features);
    const u16 required_operations  = CapabilityF32 | CapabilityF64 | CapabilityCompression | CapabilityDecompression | CapabilityBatch;
    const u32 required_features = descriptor.capabilities.common.required_cpu_features;
    const bool runtime_supported   = descriptor.capabilities.common.compiled && (detected & required_features) == required_features;
    const bool operation_supported = (descriptor.capabilities.operations_and_types & required_operations) == required_operations;
    return runtime_supported && operation_supported;
}

constexpr bool supports_bit_width(const BackendDescriptor& descriptor, const u8 bit_width) noexcept {
    return bit_width >= descriptor.capabilities.common.min_bit_width && bit_width <= descriptor.capabilities.common.max_bit_width;
}

constexpr bool supports_block_size(const BackendDescriptor& descriptor, const u32 block_size) noexcept {
    return (descriptor.capabilities.common.block_size_mask & block_size_bit(block_size)) != 0;
}

constexpr bool supports_operation_block_size(const BackendDescriptor& descriptor, const bool compression, const u8 bit_width,
                                             const u32 block_size) noexcept {
    if (!supports_bit_width(descriptor, bit_width) || !supports_block_size(descriptor, block_size)) {
        return false;
    }
    const u16 block_mask = compression ? descriptor.capabilities.compression_block_sizes_by_width[bit_width]
                                       : descriptor.capabilities.decompression_block_sizes_by_width[bit_width];
    return (block_mask & block_size_bit(block_size)) != 0;
}

constexpr pernix_status resolve_codec_backend_for(const Backend requested, bool compression, u8 bit_width, u32 block_size,
                                                    const CpuFeatures& features, Backend* resolved,
                                                    bool validate_layout) noexcept;

inline pernix_status resolve(const Backend requested, Backend* resolved) noexcept {
    if (resolved == nullptr) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }

    return resolve_codec_backend_for(requested, true, 0, 0, get_cached_cpu_features(), resolved, false);
}

constexpr pernix_status resolve_codec_backend_for(const Backend requested, const bool compression,
                                                    const u8 bit_width, const u32 block_size,
                                                    const CpuFeatures& features, Backend* resolved,
                                                    const bool validate_layout) noexcept {
    if (resolved == nullptr) return PERNIX_STATUS_INVALID_ARGUMENT;
    if (validate_layout && !detail::is_valid_bit_width(bit_width)) return PERNIX_STATUS_UNSUPPORTED_BIT_WIDTH;
    if (validate_layout && !detail::is_valid_block_size(block_size)) return PERNIX_STATUS_UNSUPPORTED_BLOCK_SIZE;

    const auto eligible = [&](const Backend candidate) constexpr {
        const BackendDescriptor* descriptor = find_backend(candidate);
        return descriptor != nullptr && supports(*descriptor, features) &&
               (requested != Backend::Auto ||
                descriptor->capabilities.common.numerical_contract == NumericalContract::CanonicalModern) &&
               (!validate_layout || supports_operation_block_size(*descriptor, compression, bit_width, block_size));
    };
    if (requested == Backend::Auto) {
        // The legacy complete-codec interface can automatically select only
        // implementations with the canonical numerical contract. Scalar is
        // the one implementation whose contract is established for all
        // inputs; legacy ISA kernels remain available through explicit IDs.
        constexpr Backend candidate = Backend::Fallback;
        if (eligible(candidate)) {
            *resolved = candidate;
            return PERNIX_STATUS_OK;
        }
        return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
    }
    if (!is_known_backend(requested)) return PERNIX_STATUS_UNSUPPORTED_BACKEND;
    if (!eligible(requested)) return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
    *resolved = requested;
    return PERNIX_STATUS_OK;
}

template <typename Selector, typename... Args>
auto select(const Backend backend, const Selector selector, Args... args) noexcept {
    using KernelType                    = std::invoke_result_t<Selector, const BackendDescriptor&, Args...>;
    const BackendDescriptor* descriptor = find_backend(backend);
    if (descriptor == nullptr) {
        return KernelType::failure(is_known_backend(backend) ? PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION
                                                             : PERNIX_STATUS_UNSUPPORTED_BACKEND);
    }
    return selector(*descriptor, args...);
}

struct CompressBlockF32 {
    Kernel<KernelBlockF32Func> operator()(const BackendDescriptor& d, const u8 w, const u32 b) const { return d.compress_block_f32(w, b); }
};

struct CompressBlocksF32 {
    Kernel<KernelBlocksF32Func> operator()(const BackendDescriptor& d, const u8 w, const u32 b) const {
        return d.compress_blocks_f32(w, b);
    }
};

struct CompressBlockF64 {
    Kernel<KernelBlockF64Func> operator()(const BackendDescriptor& d, const u8 w, const u32 b) const { return d.compress_block_f64(w, b); }
};

struct CompressBlocksF64 {
    Kernel<KernelBlocksF64Func> operator()(const BackendDescriptor& d, const u8 w, const u32 b) const {
        return d.compress_blocks_f64(w, b);
    }
};

struct DecompressBlockF32 {
    Kernel<KernelBlockF32Func> operator()(const BackendDescriptor& d, const u8 w, const u32 b, const bool s) const {
        return d.decompress_block_f32(w, b, s);
    }
};

struct DecompressBlocksF32 {
    Kernel<KernelBlocksF32Func> operator()(const BackendDescriptor& d, const u8 w, const u32 b, const bool s) const {
        return d.decompress_blocks_f32(w, b, s);
    }
};

struct DecompressBlockF64 {
    Kernel<KernelBlockF64Func> operator()(const BackendDescriptor& d, const u8 w, const u32 b, const bool s) const {
        return d.decompress_block_f64(w, b, s);
    }
};

struct DecompressBlocksF64 {
    Kernel<KernelBlocksF64Func> operator()(const BackendDescriptor& d, const u8 w, const u32 b, const bool s) const {
        return d.decompress_blocks_f64(w, b, s);
    }
};
}  // namespace dispatch_registry

#if !defined(PERNIX_BUILD_LIB) || defined(PERNIX_IMPLEMENT_DISPATCH_REGISTRY)
#if defined(PERNIX_BUILD_LIB)
#define PERNIX_DISPATCH_LINKAGE
#else
#define PERNIX_DISPATCH_LINKAGE inline
#endif

PERNIX_DISPATCH_LINKAGE pernix_status resolve_backend(const Backend requested, Backend* resolved) noexcept {
    return dispatch_registry::resolve(requested, resolved);
}

PERNIX_DISPATCH_LINKAGE bool dispatch_registry::thread_safe(const Backend backend) noexcept {
    const auto* descriptor = dispatch_registry::find_backend(backend);
    return descriptor && descriptor->capabilities.common.thread_safe;
}

PERNIX_DISPATCH_LINKAGE pernix_status dispatch_registry::resolve_codec_backend(const Backend requested, const bool compression,
                                                                                const u8 bit_width, const u32 block_size,
                                                                                Backend* resolved) noexcept {
    if (resolved == nullptr) {
        return PERNIX_STATUS_INVALID_ARGUMENT;
    }
    return dispatch_registry::resolve_codec_backend_for(requested, compression, bit_width, block_size,
                                                        get_cached_cpu_features(), resolved, true);
}

PERNIX_DISPATCH_LINKAGE Kernel<KernelBlockF32Func> select_compress_block_f32(const Backend backend, const u8 bit_width,
                                                                             const u32 block_size) {
    return dispatch_registry::select(backend, dispatch_registry::CompressBlockF32{}, bit_width, block_size);
}

PERNIX_DISPATCH_LINKAGE Kernel<KernelBlocksF32Func> select_compress_blocks_f32(const Backend backend, const u8 bit_width,
                                                                               const u32 block_size) {
    return dispatch_registry::select(backend, dispatch_registry::CompressBlocksF32{}, bit_width, block_size);
}

PERNIX_DISPATCH_LINKAGE Kernel<KernelBlockF64Func> select_compress_block_f64(const Backend backend, const u8 bit_width,
                                                                             const u32 block_size) {
    return dispatch_registry::select(backend, dispatch_registry::CompressBlockF64{}, bit_width, block_size);
}

PERNIX_DISPATCH_LINKAGE Kernel<KernelBlocksF64Func> select_compress_blocks_f64(const Backend backend, const u8 bit_width,
                                                                               const u32 block_size) {
    return dispatch_registry::select(backend, dispatch_registry::CompressBlocksF64{}, bit_width, block_size);
}

PERNIX_DISPATCH_LINKAGE Kernel<KernelBlockF32Func> select_decompress_block_f32(const Backend backend, const u8 bit_width,
                                                                               const u32 block_size, const bool sign_values) {
    return dispatch_registry::select(backend, dispatch_registry::DecompressBlockF32{}, bit_width, block_size, sign_values);
}

PERNIX_DISPATCH_LINKAGE Kernel<KernelBlocksF32Func> select_decompress_blocks_f32(const Backend backend, const u8 bit_width,
                                                                                 const u32 block_size, const bool sign_values) {
    return dispatch_registry::select(backend, dispatch_registry::DecompressBlocksF32{}, bit_width, block_size, sign_values);
}

PERNIX_DISPATCH_LINKAGE Kernel<KernelBlockF64Func> select_decompress_block_f64(const Backend backend, const u8 bit_width,
                                                                               const u32 block_size, const bool sign_values) {
    return dispatch_registry::select(backend, dispatch_registry::DecompressBlockF64{}, bit_width, block_size, sign_values);
}

PERNIX_DISPATCH_LINKAGE Kernel<KernelBlocksF64Func> select_decompress_blocks_f64(const Backend backend, const u8 bit_width,
                                                                                 const u32 block_size, const bool sign_values) {
    return dispatch_registry::select(backend, dispatch_registry::DecompressBlocksF64{}, bit_width, block_size, sign_values);
}

#undef PERNIX_DISPATCH_LINKAGE
#endif
}  // namespace pernix::internal

#endif  // PERNIX_REGISTRY_IMPL_H
