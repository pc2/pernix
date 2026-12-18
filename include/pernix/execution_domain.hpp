#ifndef PERNIX_EXECUTION_DOMAIN_HPP
#define PERNIX_EXECUTION_DOMAIN_HPP

#include <cstdint>

namespace pernix::execution {

enum class Domain : std::uint8_t { Cpu, Cuda };
enum class DomainPreference : std::uint8_t { CpuOnly, CudaOnly, Automatic };
enum class MemoryDomain : std::uint8_t { PageableHost, PinnedHost, CudaDevice };
enum class DomainSelectionStatus : std::uint8_t {
    Success,
    InvalidRequest,
    CpuUnsupported,
    CudaNotCompiled,
    CudaRuntimeUnavailable,
    CudaDeviceUnavailable,
    CudaImplementationUnsupported,
    TransferNotPermitted,
};
enum class DomainSelectionReason : std::uint8_t {
    ExplicitCpu,
    ExplicitCuda,
    HostDefault,
    DeviceResident,
    OptInCudaOffload,
    CpuFallback,
};

struct DomainRequest {
    DomainPreference preference{DomainPreference::CpuOnly};
    MemoryDomain input_memory{MemoryDomain::PageableHost};
    MemoryDomain output_memory{MemoryDomain::PageableHost};
    bool cpu_compatible{true};
    bool cuda_compatible{};
    bool cuda_compiled{};
    bool cuda_runtime_available{};
    bool cuda_device_available{};
    bool permit_transfers{};
    // Automatic host-to-device offload is opt-in. No heuristic or CUDA runtime
    // initialization is implied by the default request.
    bool permit_cuda_offload{};
    int cuda_device_ordinal{-1};
};

struct DomainSelection {
    DomainSelectionStatus status{DomainSelectionStatus::InvalidRequest};
    DomainPreference preference{DomainPreference::CpuOnly};
    Domain requested{Domain::Cpu};
    Domain actual{Domain::Cpu};
    DomainSelectionReason reason{DomainSelectionReason::HostDefault};
    bool transfers_required{};
    int cuda_device_ordinal{-1};
    DomainSelectionStatus cuda_fallback_status{DomainSelectionStatus::Success};
    [[nodiscard]] constexpr bool ok() const noexcept { return status == DomainSelectionStatus::Success; }
    [[nodiscard]] explicit constexpr operator bool() const noexcept { return ok(); }
};

[[nodiscard]] constexpr bool valid_memory_domain(const MemoryDomain domain) noexcept {
    return domain == MemoryDomain::PageableHost || domain == MemoryDomain::PinnedHost ||
           domain == MemoryDomain::CudaDevice;
}

[[nodiscard]] constexpr DomainSelection select_domain(const DomainRequest& request) noexcept {
    DomainSelection result{};
    result.preference = request.preference;
    const bool input_device = request.input_memory == MemoryDomain::CudaDevice;
    const bool output_device = request.output_memory == MemoryDomain::CudaDevice;
    result.requested = request.preference == DomainPreference::CudaOnly ||
                       (request.preference == DomainPreference::Automatic &&
                        (request.permit_cuda_offload || input_device || output_device))
        ? Domain::Cuda : Domain::Cpu;
    result.cuda_device_ordinal = request.cuda_device_ordinal;
    if ((request.preference != DomainPreference::CpuOnly && request.preference != DomainPreference::CudaOnly &&
         request.preference != DomainPreference::Automatic) ||
        !valid_memory_domain(request.input_memory) || !valid_memory_domain(request.output_memory) ||
        request.cuda_device_ordinal < -1) {
        result.status = DomainSelectionStatus::InvalidRequest;
        return result;
    }

    const bool cpu_memory_ok = !input_device && !output_device;
    const bool cuda_memory_ok = (input_device && output_device) || request.permit_transfers;
    const auto cuda_failure = [&]() constexpr {
        if (!cuda_memory_ok) return DomainSelectionStatus::TransferNotPermitted;
        if (!request.cuda_compiled) return DomainSelectionStatus::CudaNotCompiled;
        if (!request.cuda_runtime_available) return DomainSelectionStatus::CudaRuntimeUnavailable;
        if (!request.cuda_device_available) return DomainSelectionStatus::CudaDeviceUnavailable;
        if (!request.cuda_compatible) return DomainSelectionStatus::CudaImplementationUnsupported;
        return DomainSelectionStatus::Success;
    };

    if (request.preference == DomainPreference::CpuOnly) {
        result.actual = Domain::Cpu;
        result.reason = DomainSelectionReason::ExplicitCpu;
        result.transfers_required = false;
        result.status = cpu_memory_ok && request.cpu_compatible ? DomainSelectionStatus::Success
                                                               : DomainSelectionStatus::CpuUnsupported;
        return result;
    }
    if (request.preference == DomainPreference::CudaOnly) {
        result.actual = Domain::Cuda;
        result.reason = DomainSelectionReason::ExplicitCuda;
        result.transfers_required = !(input_device && output_device);
        result.status = cuda_failure();
        return result;
    }

    if (input_device && output_device) {
        result.actual = Domain::Cuda;
        result.reason = DomainSelectionReason::DeviceResident;
        result.transfers_required = false;
        result.status = cuda_failure();
        return result;
    }
    if (input_device || output_device) {
        result.actual = Domain::Cuda;
        result.reason = DomainSelectionReason::DeviceResident;
        result.transfers_required = true;
        result.status = request.permit_transfers ? cuda_failure() : DomainSelectionStatus::TransferNotPermitted;
        return result;
    }
    if (request.permit_cuda_offload) {
        result.actual = Domain::Cuda;
        result.reason = DomainSelectionReason::OptInCudaOffload;
        result.transfers_required = true;
        result.status = cuda_failure();
        if (result.status != DomainSelectionStatus::Success && request.cpu_compatible) {
            result.cuda_fallback_status = result.status;
            result.actual = Domain::Cpu;
            result.reason = DomainSelectionReason::CpuFallback;
            result.status = DomainSelectionStatus::Success;
            result.transfers_required = false;
        }
        return result;
    }
    result.actual = Domain::Cpu;
    result.reason = DomainSelectionReason::HostDefault;
    result.status = request.cpu_compatible ? DomainSelectionStatus::Success : DomainSelectionStatus::CpuUnsupported;
    result.transfers_required = false;
    return result;
}

}  // namespace pernix::execution

#endif  // PERNIX_EXECUTION_DOMAIN_HPP
