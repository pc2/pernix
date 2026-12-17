#ifndef PERNIX_VALIDATION_CAPABILITIES_HPP
#define PERNIX_VALIDATION_CAPABILITIES_HPP

#include <pernix/detail/implementation_registry.hpp>

#include <cstdint>
#include <string_view>

#include <validation/operations.hpp>

namespace pernix::validation {
using BackendDescriptor = pernix::internal::dispatch_registry::BackendDescriptor;

enum class AvailabilityReason : std::uint8_t {
    Available,
    NotCompiled,
    RuntimeCpuUnsupported,
    OperationUnsupported,
    BenchmarkAdapterUnsupported,
    BitWidthUnsupported,
    BlockSizeUnsupported,
    OperationConfigurationUnsupported,
    ValueTypeUnsupported,
    SignModeUnsupported,
    NativeBatchUnsupported,
    ThreadSafetyUnsupported,
};

constexpr std::string_view availability_reason_name(const AvailabilityReason reason) noexcept {
    switch (reason) {
        case AvailabilityReason::Available:
            return "available";
        case AvailabilityReason::NotCompiled:
            return "not compiled";
        case AvailabilityReason::RuntimeCpuUnsupported:
            return "compiled but required CPU or OS state is unavailable";
        case AvailabilityReason::OperationUnsupported:
            return "operation not implemented";
        case AvailabilityReason::BenchmarkAdapterUnsupported:
            return "operation has no benchmark adapter";
        case AvailabilityReason::BitWidthUnsupported:
            return "bit width unsupported";
        case AvailabilityReason::BlockSizeUnsupported:
            return "compressed block size unsupported";
        case AvailabilityReason::OperationConfigurationUnsupported:
            return "operation has no safe kernel for this bit width and block size";
        case AvailabilityReason::ValueTypeUnsupported:
            return "value type unsupported";
        case AvailabilityReason::SignModeUnsupported:
            return "sign mode unsupported";
        case AvailabilityReason::NativeBatchUnsupported:
            return "native multi-block operation unsupported";
        case AvailabilityReason::ThreadSafetyUnsupported:
            return "backend is not declared thread-safe";
    }
    return "unknown";
}

constexpr bool supports_operation(const BackendDescriptor& descriptor, const Operation operation) noexcept {
    using namespace pernix::internal::dispatch_registry;
    const std::uint16_t caps = descriptor.capabilities.operations_and_types;
    switch (operation) {
        case Operation::Compress:
            return (caps & CapabilityCompression) != 0;
        case Operation::Decompress:
            return (caps & CapabilityDecompression) != 0;
        case Operation::Quantize:
            return (caps & CapabilityQuantization) != 0;
        case Operation::Dequantize:
            return (caps & CapabilityDequantization) != 0;
        case Operation::Pack:
            return (caps & CapabilityPacking) != 0;
        case Operation::Unpack:
            return (caps & CapabilityUnpacking) != 0;
    }
    return false;
}

constexpr bool supports_value_type(const BackendDescriptor& descriptor, const Operation operation, const ValueType value_type) noexcept {
    using namespace pernix::internal::dispatch_registry;
    if (uses_float_values(operation)) {
        if (value_type != ValueType::Float32 && value_type != ValueType::Float64)
            return false;
        const auto required = value_type == ValueType::Float32 ? CapabilityF32 : CapabilityF64;
        return (descriptor.capabilities.operations_and_types & required) != 0;
    }
    if (operation == Operation::Pack || operation == Operation::Unpack) {
        if (value_type == ValueType::Signed32) {
            return (descriptor.capabilities.operations_and_types & CapabilitySignedValues) != 0;
        }
        if (value_type == ValueType::Raw32) {
            return (descriptor.capabilities.operations_and_types & CapabilityUnsignedValues) != 0;
        }
    }
    return false;
}

constexpr bool supports_sign_mode(const BackendDescriptor& descriptor, const Operation operation, const SignMode sign_mode) noexcept {
    using namespace pernix::internal::dispatch_registry;
    if (operation != Operation::Decompress && operation != Operation::Dequantize) {
        return sign_mode == SignMode::NotApplicable;
    }
    if (sign_mode == SignMode::Signed) {
        return (descriptor.capabilities.operations_and_types & CapabilitySignedValues) != 0;
    }
    if (sign_mode == SignMode::Unsigned) {
        return (descriptor.capabilities.operations_and_types & CapabilityUnsignedValues) != 0;
    }
    return false;
}

constexpr bool supports_native_batch(const BackendDescriptor& descriptor) noexcept {
    return (descriptor.capabilities.operations_and_types & pernix::internal::dispatch_registry::CapabilityBatch) != 0;
}

constexpr bool is_thread_safe(const BackendDescriptor& descriptor) noexcept {
    return (descriptor.capabilities.operations_and_types & pernix::internal::dispatch_registry::CapabilityThreadSafe) != 0;
}

inline bool runtime_supported(const BackendDescriptor& descriptor,
                              const pernix::internal::CpuFeatures& features = pernix::internal::get_cached_cpu_features()) noexcept {
    using namespace pernix::internal::dispatch_registry;
    const std::uint32_t detected = cpu_feature_mask(features);
    const auto required = descriptor.capabilities.common.required_cpu_features;
    return descriptor.capabilities.common.compiled && (detected & required) == required;
}

constexpr AvailabilityReason configuration_reason(const BackendDescriptor& descriptor, const Operation operation,
                                                  const std::uint8_t bit_width, const std::uint32_t block_size, const ValueType value_type,
                                                  const SignMode sign_mode, const bool native_batch = false,
                                                  const bool parallel = false) noexcept {
    using namespace pernix::internal::dispatch_registry;
    if (!supports_operation(descriptor, operation)) {
        return AvailabilityReason::OperationUnsupported;
    }
    if (bit_width < descriptor.capabilities.common.min_bit_width ||
        bit_width > descriptor.capabilities.common.max_bit_width) {
        return AvailabilityReason::BitWidthUnsupported;
    }
    if (!pernix::internal::dispatch_registry::supports_block_size(descriptor, block_size)) {
        return AvailabilityReason::BlockSizeUnsupported;
    }
    if ((operation == Operation::Compress || operation == Operation::Decompress) &&
        !pernix::internal::dispatch_registry::supports_operation_block_size(descriptor, operation == Operation::Compress, bit_width,
                                                                            block_size)) {
        return AvailabilityReason::OperationConfigurationUnsupported;
    }
    if (!supports_value_type(descriptor, operation, value_type)) {
        return AvailabilityReason::ValueTypeUnsupported;
    }
    if (!supports_sign_mode(descriptor, operation, sign_mode)) {
        return AvailabilityReason::SignModeUnsupported;
    }
    if (native_batch && !supports_native_batch(descriptor)) {
        return AvailabilityReason::NativeBatchUnsupported;
    }
    if (parallel && !is_thread_safe(descriptor)) {
        return AvailabilityReason::ThreadSafetyUnsupported;
    }
    return AvailabilityReason::Available;
}

inline AvailabilityReason availability_reason(
    const BackendDescriptor& descriptor,
    const pernix::internal::CpuFeatures& features = pernix::internal::get_cached_cpu_features()) noexcept {
    return runtime_supported(descriptor, features) ? AvailabilityReason::Available : AvailabilityReason::RuntimeCpuUnsupported;
}

inline AvailabilityReason backend_availability(
    const pernix::Backend backend, const pernix::internal::CpuFeatures& features = pernix::internal::get_cached_cpu_features()) noexcept {
    const auto* descriptor = pernix::internal::dispatch_registry::find_backend(backend);
    if (descriptor == nullptr) {
        return AvailabilityReason::NotCompiled;
    }
    return availability_reason(*descriptor, features);
}
}  // namespace pernix::validation

#endif  // PERNIX_VALIDATION_CAPABILITIES_HPP
