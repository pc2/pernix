#include <pernix/operations.hpp>
#include <pernix/detail/implementation_registry.hpp>
#include <pernix/pipeline.hpp>

#include <array>
#include <utility>

namespace pernix::internal::runtime_stage_dispatch {
namespace {
using namespace pernix::detail;
using namespace pernix::internal::dispatch_registry;

template <typename BackendTag, unsigned Bits, typename FloatT>
void quantize(std::span<const FloatT> input, const FloatT inverse_scale,
              std::span<SignedQuantizedValue> output) noexcept {
    backend_implementation<BackendTag>::template quantize_unchecked<Bits>(input, inverse_scale, output);
}

template <typename BackendTag, unsigned Bits, typename IntegerT>
void pack_one(std::span<const IntegerT> input, std::span<u8> output, const u32 block_bytes) noexcept {
    if constexpr (std::is_same_v<BackendTag, backend::Scalar>) {
        scalar::pack_values_unchecked<Bits>(input, output);
#if defined(PERNIX_BUILD_X86_BMI2_STAGES)
    } else if constexpr (std::is_same_v<BackendTag, backend::BMI2>) {
        pernix::internal::bmi2_stage::pack_block_unchecked<Bits>(block_bytes, input, output);
#endif
#if defined(PERNIX_BUILD_X86_AVX2_STAGES)
    } else if constexpr (std::is_same_v<BackendTag, backend::AVX2>) {
        pernix::internal::avx2_stage::pack_unchecked<Bits>(input, output);
#endif
#if defined(PERNIX_BUILD_X86_AVX512VBMI_STAGES)
    } else if constexpr (std::is_same_v<BackendTag, backend::AVX512VBMI>) {
        pernix::internal::avx512vbmi_stage::pack_unchecked<Bits>(input, output);
#endif
#if defined(PERNIX_BUILD_ARM64_NEON_STAGES)
    } else if constexpr (std::is_same_v<BackendTag, backend::NEON>) {
        pernix::internal::neon_stage::pack_unchecked<Bits>(input, output);
#endif
#if defined(PERNIX_BUILD_ARM64_SVE_STAGES)
    } else if constexpr (std::is_same_v<BackendTag, backend::SVE>) {
        pernix::internal::sve_stage::pack_unchecked<Bits>(input, output);
#endif
#if defined(PERNIX_BUILD_ARM64_SVE2_STAGES)
    } else if constexpr (std::is_same_v<BackendTag, backend::SVE2>) {
        pernix::internal::sve2_stage::pack_unchecked<Bits>(input, output);
#endif
    } else {
        static_cast<void>(input);
        static_cast<void>(output);
        static_cast<void>(block_bytes);
    }
}

template <typename BackendTag, unsigned Bits>
void pack(std::span<const SignedQuantizedValue> input, std::span<u8> output, const u32 blocks,
          const u32 block_bytes) noexcept {
    const usize values_per_block = elements_per_block(static_cast<u8>(Bits), block_bytes);
    for (u32 block = 0; block < blocks; ++block) {
        const usize value_offset = static_cast<usize>(block) * values_per_block;
        const usize byte_offset = static_cast<usize>(block) * block_bytes;
        pack_one<BackendTag, Bits>(input.subspan(value_offset, values_per_block),
                                   output.subspan(byte_offset, block_bytes), block_bytes);
    }
}

template <typename BackendTag, unsigned Bits>
void unpack_one(std::span<const u8> input, std::span<RawPackedValue> output, const u32 block_bytes) noexcept {
    if constexpr (std::is_same_v<BackendTag, backend::Scalar>) {
        scalar::unpack_values_unchecked<Bits>(input, output);
#if defined(PERNIX_BUILD_X86_BMI2_STAGES)
    } else if constexpr (std::is_same_v<BackendTag, backend::BMI2>) {
        pernix::internal::bmi2_stage::unpack_block_unchecked<Bits>(block_bytes, input, output);
#endif
#if defined(PERNIX_BUILD_X86_AVX2_STAGES)
    } else if constexpr (std::is_same_v<BackendTag, backend::AVX2>) {
        pernix::internal::avx2_stage::unpack_unchecked<Bits>(input, output);
#endif
#if defined(PERNIX_BUILD_X86_AVX512VBMI_STAGES)
    } else if constexpr (std::is_same_v<BackendTag, backend::AVX512VBMI>) {
        pernix::internal::avx512vbmi_stage::unpack_unchecked<Bits>(input, output);
#endif
#if defined(PERNIX_BUILD_ARM64_NEON_STAGES)
    } else if constexpr (std::is_same_v<BackendTag, backend::NEON>) {
        pernix::internal::neon_stage::unpack_unchecked<Bits>(input, output);
#endif
#if defined(PERNIX_BUILD_ARM64_SVE_STAGES)
    } else if constexpr (std::is_same_v<BackendTag, backend::SVE>) {
        pernix::internal::sve_stage::unpack_unchecked<Bits>(input, output);
#endif
#if defined(PERNIX_BUILD_ARM64_SVE2_STAGES)
    } else if constexpr (std::is_same_v<BackendTag, backend::SVE2>) {
        pernix::internal::sve2_stage::unpack_unchecked<Bits>(input, output);
#endif
    } else {
        static_cast<void>(input);
        static_cast<void>(output);
        static_cast<void>(block_bytes);
    }
}

template <typename BackendTag, unsigned Bits>
void unpack(std::span<const u8> input, std::span<RawPackedValue> output, const u32 blocks,
            const u32 block_bytes) noexcept {
    const usize values_per_block = elements_per_block(static_cast<u8>(Bits), block_bytes);
    for (u32 block = 0; block < blocks; ++block) {
        const usize value_offset = static_cast<usize>(block) * values_per_block;
        const usize byte_offset = static_cast<usize>(block) * block_bytes;
        unpack_one<BackendTag, Bits>(input.subspan(byte_offset, block_bytes),
                                     output.subspan(value_offset, values_per_block), block_bytes);
    }
}

template <typename BackendTag, unsigned Bits, typename IntegerT, typename FloatT>
void dequantize(std::span<const IntegerT> input, const FloatT scale, std::span<FloatT> output) noexcept {
    backend_implementation<BackendTag>::template dequantize_unchecked<Bits>(input, scale, output);
}

template <typename BackendTag, typename FloatT, std::size_t... Index>
constexpr auto make_quantize_table(std::index_sequence<Index...>) {
    return std::array{&quantize<BackendTag, static_cast<unsigned>(Index + 1U), FloatT>...};
}

template <typename BackendTag, std::size_t... Index>
constexpr auto make_pack_table(std::index_sequence<Index...>) {
    return std::array{&pack<BackendTag, static_cast<unsigned>(Index + 1U)>...};
}

template <typename BackendTag, std::size_t... Index>
constexpr auto make_unpack_table(std::index_sequence<Index...>) {
    return std::array{&unpack<BackendTag, static_cast<unsigned>(Index + 1U)>...};
}

template <typename BackendTag>
bool fill_numerical(const u8 bit_width, RuntimeStageFunctions& functions) noexcept {
    if (bit_width < 1 || bit_width > 32) return false;
    const usize index = static_cast<usize>(bit_width - 1U);
    static constexpr auto q32 = make_quantize_table<BackendTag, f32>(std::make_index_sequence<32>{});
    static constexpr auto q64 = make_quantize_table<BackendTag, f64>(std::make_index_sequence<32>{});
    functions.quantize_f32 = q32[index];
    functions.quantize_f64 = q64[index];
    functions.dequantize_signed_f32 = &dequantize<BackendTag, 1, SignedQuantizedValue, f32>;
    functions.dequantize_signed_f64 = &dequantize<BackendTag, 1, SignedQuantizedValue, f64>;
    functions.dequantize_raw_f32 = &dequantize<BackendTag, 1, RawPackedValue, f32>;
    functions.dequantize_raw_f64 = &dequantize<BackendTag, 1, RawPackedValue, f64>;
    return true;
}

template <typename BackendTag>
bool fill_integer(const u8 bit_width, const u32 block_bytes, RuntimeStageFunctions& functions) noexcept {
    if (bit_width < 1 || bit_width > 32) return false;
    if (!is_valid_block_size(block_bytes)) return false;
    const usize width_index = static_cast<usize>(bit_width - 1U);
    static constexpr auto packers = make_pack_table<BackendTag>(std::make_index_sequence<32>{});
    static constexpr auto unpackers = make_unpack_table<BackendTag>(std::make_index_sequence<32>{});
    functions.pack = packers[width_index];
    functions.unpack = unpackers[width_index];
    return true;
}

template <typename BackendTag>
bool try_fill_numerical(const u8 bit_width, RuntimeStageFunctions& functions) noexcept {
    return fill_numerical<BackendTag>(bit_width, functions);
}

template <typename BackendTag>
bool try_fill_integer(const u8 bit_width, const u32 block_bytes, RuntimeStageFunctions& functions) noexcept {
    return fill_integer<BackendTag>(bit_width, block_bytes, functions);
}

bool fill_numerical_backend(const StageBackend backend, const u8 bit_width,
                            RuntimeStageFunctions& functions) noexcept {
    switch (backend) {
        case StageBackend::Scalar:
            return try_fill_numerical<backend::Scalar>(bit_width, functions);
#if defined(PERNIX_BUILD_X86_AVX2_STAGES)
        case StageBackend::X86Avx2:
            return try_fill_numerical<backend::AVX2>(bit_width, functions);
#endif
#if defined(PERNIX_BUILD_X86_AVX512F_STAGES)
        case StageBackend::X86Avx512F:
            return try_fill_numerical<backend::AVX512F>(bit_width, functions);
#endif
#if defined(PERNIX_BUILD_ARM64_NEON_STAGES)
        case StageBackend::Arm64Neon:
            return try_fill_numerical<backend::NEON>(bit_width, functions);
#endif
#if defined(PERNIX_BUILD_ARM64_SVE_STAGES)
        case StageBackend::Arm64Sve:
            return try_fill_numerical<backend::SVE>(bit_width, functions);
#endif
        default:
            return false;
    }
}

bool fill_integer_backend(const StageBackend backend, const u8 bit_width, const u32 block_bytes,
                          RuntimeStageFunctions& functions) noexcept {
    switch (backend) {
        case StageBackend::Scalar:
            return try_fill_integer<backend::Scalar>(bit_width, block_bytes, functions);
#if defined(PERNIX_BUILD_X86_BMI2_STAGES)
        case StageBackend::X86Bmi2:
            return try_fill_integer<backend::BMI2>(bit_width, block_bytes, functions);
#endif
#if defined(PERNIX_BUILD_X86_AVX2_STAGES)
        case StageBackend::X86Avx2:
            return try_fill_integer<backend::AVX2>(bit_width, block_bytes, functions);
#endif
#if defined(PERNIX_BUILD_X86_AVX512VBMI_STAGES)
        case StageBackend::X86Avx512VBMI:
            return try_fill_integer<backend::AVX512VBMI>(bit_width, block_bytes, functions);
#endif
#if defined(PERNIX_BUILD_ARM64_NEON_STAGES)
        case StageBackend::Arm64Neon:
            return try_fill_integer<backend::NEON>(bit_width, block_bytes, functions);
#endif
#if defined(PERNIX_BUILD_ARM64_SVE_STAGES)
        case StageBackend::Arm64Sve:
            return try_fill_integer<backend::SVE>(bit_width, block_bytes, functions);
#endif
#if defined(PERNIX_BUILD_ARM64_SVE2_STAGES)
        case StageBackend::Arm64Sve2:
            return try_fill_integer<backend::SVE2>(bit_width, block_bytes, functions);
#endif
        default:
            return false;
    }
}

const StageBackendDescriptor* resolve_descriptor(StageBackend requested, const StageBackend fallback) noexcept {
    if (requested == StageBackend::Automatic) requested = fallback;
    return find_stage_backend(requested);
}
}  // namespace

pernix_status resolve_runtime_stage_functions(const StageBackend numerical_backend, const StageBackend integer_backend,
                                               const u8 bit_width, const u32 block_bytes,
                                               RuntimeStageFunctions* output) noexcept {
    using namespace pernix::internal::dispatch_registry;
    if (output == nullptr) return PERNIX_STATUS_INVALID_ARGUMENT;
    if (!is_valid_bit_width(bit_width)) return PERNIX_STATUS_UNSUPPORTED_BIT_WIDTH;
    if (!is_valid_block_size(block_bytes)) return PERNIX_STATUS_UNSUPPORTED_BLOCK_SIZE;

    const auto* numerical = resolve_descriptor(numerical_backend, StageBackend::Scalar);
    const auto* integer = resolve_descriptor(integer_backend, StageBackend::Scalar);
    if (numerical == nullptr || integer == nullptr) return PERNIX_STATUS_UNSUPPORTED_BACKEND;

    constexpr u8 numerical_values = StageFloat32 | StageFloat64 | StageSignedI32 | StageRawU32;
    constexpr u8 integer_pack_values = StageSignedI32 | StagePackedBytes;
    constexpr u8 integer_unpack_values = StagePackedBytes | StageRawU32;
    const bool numerical_supports_pipeline =
        supports_stage_operation(*numerical, StageQuantization, bit_width, block_bytes, StageFloat32, true) &&
        supports_stage_operation(*numerical, StageQuantization, bit_width, block_bytes, StageFloat64, true) &&
        supports_stage_operation(*numerical, StageDequantization, bit_width, block_bytes, numerical_values, true);
    const bool integer_supports_pipeline =
        supports_stage_operation(*integer, StagePacking, bit_width, block_bytes, integer_pack_values, true) &&
        supports_stage_operation(*integer, StageUnpacking, bit_width, block_bytes, integer_unpack_values, true);
    if (!numerical_supports_pipeline || !integer_supports_pipeline ||
        !stage_runtime_supported(*numerical, get_cached_cpu_features()) ||
        !stage_runtime_supported(*integer, get_cached_cpu_features())) {
        return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
    }

    RuntimeStageFunctions candidate;
    candidate.numerical_backend = numerical->backend;
    candidate.integer_backend = integer->backend;
    candidate.thread_safe = numerical->capabilities.common.thread_safe && integer->capabilities.common.thread_safe;
    if (!fill_numerical_backend(numerical->backend, bit_width, candidate) ||
        !fill_integer_backend(integer->backend, bit_width, block_bytes, candidate) ||
        candidate.quantize_f32 == nullptr || candidate.quantize_f64 == nullptr || candidate.pack == nullptr ||
        candidate.unpack == nullptr || candidate.dequantize_signed_f32 == nullptr || candidate.dequantize_signed_f64 == nullptr ||
        candidate.dequantize_raw_f32 == nullptr || candidate.dequantize_raw_f64 == nullptr) {
        return PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
    }
    *output = candidate;
    return PERNIX_STATUS_OK;
}
}  // namespace pernix::internal::runtime_stage_dispatch

namespace pernix::detail {
pernix_status resolve_runtime_stage_functions(const StageBackend numerical_backend, const StageBackend integer_backend,
                                              const u8 bit_width, const u32 block_bytes,
                                              RuntimeStageFunctions* output) noexcept {
    return internal::runtime_stage_dispatch::resolve_runtime_stage_functions(
        numerical_backend, integer_backend, bit_width, block_bytes, output);
}
}  // namespace pernix::detail
