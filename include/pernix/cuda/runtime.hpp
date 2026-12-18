#ifndef PERNIX_CUDA_RUNTIME_HPP
#define PERNIX_CUDA_RUNTIME_HPP

#include <pernix/cuda/host_pipeline.hpp>
#include <pernix/execution_domain.hpp>
#include <pernix/pipeline.hpp>

#include <cfenv>
#include <cstdint>
#include <limits>
#include <span>
#include <string_view>
#include <type_traits>

namespace pernix::runtime {

enum class HostOperationStatus : std::uint8_t { Success, SelectionFailure, CpuFailure, CudaFailure };
enum class HostTransferStrategy : std::uint8_t {
    None,
    InternalPinnedStaging,
    CallerPinned,
};

struct RuntimeOperationReport {
    HostOperationStatus status{HostOperationStatus::SelectionFailure};
    execution::DomainSelection selection{};
    pernix_status cpu_status{PERNIX_STATUS_OK};
    cuda::Status cuda_status{};
    std::string_view implementation{};
    PipelineStrategy cpu_strategy{PipelineStrategy::Automatic};
    PipelineStrategy actual_cpu_strategy{PipelineStrategy::Automatic};
    cuda::PipelineStrategy cuda_strategy{cuda::PipelineStrategy::Fused};
    HostTransferStrategy transfer_strategy{HostTransferStrategy::None};
    std::size_t chunks{};
    bool completion_pending{};
    [[nodiscard]] constexpr bool ok() const noexcept { return status == HostOperationStatus::Success; }
    [[nodiscard]] explicit constexpr operator bool() const noexcept { return ok(); }
};

using HostOperationReport = RuntimeOperationReport;

struct HostPipelineRequest {
    execution::DomainRequest domain{};
    unsigned bit_width{};
    unsigned block_bytes{};
    StageBackend numerical_backend{StageBackend::Automatic};
    StageBackend integer_backend{StageBackend::Automatic};
    PipelineStrategy cpu_strategy{PipelineStrategy::Automatic};
    cuda::PipelineStrategy cuda_strategy{cuda::PipelineStrategy::Fused};
    cuda::RoundingMode rounding{cuda::RoundingMode::NearestEven};
};

namespace detail {
inline bool cpu_rounding_matches(const cuda::RoundingMode rounding) noexcept {
    int expected = FE_TONEAREST;
    switch (rounding) {
        case cuda::RoundingMode::NearestEven: expected = FE_TONEAREST; break;
        case cuda::RoundingMode::Downward: expected = FE_DOWNWARD; break;
        case cuda::RoundingMode::Upward: expected = FE_UPWARD; break;
        case cuda::RoundingMode::TowardZero: expected = FE_TOWARDZERO; break;
    }
    return std::fegetround() == expected;
}

inline bool valid_rounding(const cuda::RoundingMode rounding) noexcept {
    return rounding == cuda::RoundingMode::NearestEven || rounding == cuda::RoundingMode::Downward ||
           rounding == cuda::RoundingMode::Upward || rounding == cuda::RoundingMode::TowardZero;
}

inline execution::DomainRequest resolve_cuda_capabilities(
    execution::DomainRequest request, const int device_ordinal, const bool context_compatible) noexcept {
    request.cuda_compiled = cuda::compiled();
    request.cuda_compatible = context_compatible;
    request.cuda_device_ordinal = device_ordinal >= 0 ? device_ordinal : request.cuda_device_ordinal;
    const bool requests_cuda = request.preference == execution::DomainPreference::CudaOnly ||
        (request.preference == execution::DomainPreference::Automatic && request.permit_cuda_offload &&
         request.permit_transfers);
    if (requests_cuda && context_compatible) {
        // A successfully created context already performed runtime, device, and
        // architecture checks. Avoid repeating CUDA discovery on each warm call.
        request.cuda_runtime_available = true;
        request.cuda_device_available = true;
    } else if (requests_cuda) {
        int count = 0;
        const auto status = cuda::device_count(count);
        request.cuda_runtime_available = status.ok();
        const int requested_device = request.cuda_device_ordinal;
        request.cuda_device_available = status.ok() && count > 0 &&
            (requested_device < 0 || requested_device < count);
    }
    return request;
}

inline execution::DomainRequest resolve_device_capabilities(
    execution::DomainRequest request, const cuda::Execution& execution_context,
    const bool canonical_policy) noexcept {
    request.cuda_compiled = cuda::compiled();
    request.cuda_compatible = false;
    if (request.preference == execution::DomainPreference::CpuOnly) return request;
    if (!request.cuda_compiled || !execution_context.initialized()) return request;

    int count = 0;
    const auto status = cuda::device_count(count);
    request.cuda_runtime_available = status.ok();
    const int selected_device = execution_context.device_ordinal();
    const bool requested_device_matches = request.cuda_device_ordinal < 0 ||
                                          request.cuda_device_ordinal == selected_device;
    request.cuda_device_ordinal = selected_device;
    request.cuda_device_available = status.ok() && count > 0 && selected_device >= 0 &&
                                    selected_device < count && requested_device_matches;
    if (request.cuda_device_available) {
        cuda::DeviceProperties properties{};
        const auto property_status = cuda::device_properties(selected_device, properties);
        request.cuda_device_available = property_status.ok();
        const int capability = properties.major * 10 + properties.minor;
        request.cuda_compatible = canonical_policy && property_status.ok() &&
                                  capability >= cuda::minimum_compute_capability();
    }
    return request;
}

inline bool valid_pipeline_strategy(const cuda::PipelineStrategy strategy) noexcept {
    return strategy == cuda::PipelineStrategy::Staged || strategy == cuda::PipelineStrategy::Fused;
}
}  // namespace detail

// Device-resident runtime entry points only resolve execution eligibility and
// enqueue the existing direct pipeline. They perform no transfers or allocation;
// successful reports set completion_pending until the caller waits on the same
// Execution stream.
template <typename FloatT>
[[nodiscard]] RuntimeOperationReport enqueue_compress_device(
    cuda::DeviceSpan<const FloatT> input, const FloatT inverse_scale,
    cuda::DeviceSpan<std::uint8_t> output, cuda::DeviceSpan<std::byte> workspace,
    const std::size_t blocks, const HostPipelineRequest& request,
    const cuda::Execution& execution_context) {
    static_assert(std::is_same_v<FloatT, f32> || std::is_same_v<FloatT, f64>);
    RuntimeOperationReport report{};
    report.cuda_strategy = request.cuda_strategy;
    if (request.domain.input_memory != execution::MemoryDomain::CudaDevice ||
        request.domain.output_memory != execution::MemoryDomain::CudaDevice ||
        request.bit_width == 0 || request.bit_width > 32 ||
        !pernix::detail::is_valid_block_size(request.block_bytes) ||
        !detail::valid_rounding(request.rounding) || !detail::valid_pipeline_strategy(request.cuda_strategy)) {
        report.selection.status = execution::DomainSelectionStatus::InvalidRequest;
        return report;
    }
    const bool canonical_policy = request.numerical_backend == StageBackend::Automatic &&
                                  request.integer_backend == StageBackend::Automatic &&
                                  request.cpu_strategy == PipelineStrategy::Automatic;
    const auto resolved_request = detail::resolve_device_capabilities(
        request.domain, execution_context, canonical_policy);
    report.selection = execution::select_domain(resolved_request);
    if (!report.selection) return report;
    if (report.selection.actual != execution::Domain::Cuda) {
        report.selection.status = execution::DomainSelectionStatus::CudaImplementationUnsupported;
        return report;
    }

    report.cuda_status = cuda::RuntimePipeline<FloatT>::compress(
        input, inverse_scale, output, workspace, request.bit_width, request.block_bytes, blocks,
        execution_context, request.rounding, request.cuda_strategy);
    report.status = report.cuda_status ? HostOperationStatus::Success : HostOperationStatus::CudaFailure;
    report.implementation = request.cuda_strategy == cuda::PipelineStrategy::Fused
        ? "cuda/device/fused" : "cuda/device/staged";
    report.chunks = blocks == 0 ? 0 : 1;
    report.completion_pending = report.cuda_status.ok() && blocks != 0;
    return report;
}

template <typename FloatT>
[[nodiscard]] RuntimeOperationReport enqueue_decompress_device(
    cuda::DeviceSpan<const std::uint8_t> input, const FloatT scale,
    cuda::DeviceSpan<FloatT> output, cuda::DeviceSpan<std::byte> workspace,
    const std::size_t blocks, const bool signed_values, const HostPipelineRequest& request,
    const cuda::Execution& execution_context) {
    static_assert(std::is_same_v<FloatT, f32> || std::is_same_v<FloatT, f64>);
    RuntimeOperationReport report{};
    report.cuda_strategy = request.cuda_strategy;
    if (request.domain.input_memory != execution::MemoryDomain::CudaDevice ||
        request.domain.output_memory != execution::MemoryDomain::CudaDevice ||
        request.bit_width == 0 || request.bit_width > 32 ||
        !pernix::detail::is_valid_block_size(request.block_bytes) ||
        !detail::valid_rounding(request.rounding) || !detail::valid_pipeline_strategy(request.cuda_strategy)) {
        report.selection.status = execution::DomainSelectionStatus::InvalidRequest;
        return report;
    }
    const bool canonical_policy = request.numerical_backend == StageBackend::Automatic &&
                                  request.integer_backend == StageBackend::Automatic &&
                                  request.cpu_strategy == PipelineStrategy::Automatic;
    const auto resolved_request = detail::resolve_device_capabilities(
        request.domain, execution_context, canonical_policy);
    report.selection = execution::select_domain(resolved_request);
    if (!report.selection) return report;
    if (report.selection.actual != execution::Domain::Cuda) {
        report.selection.status = execution::DomainSelectionStatus::CudaImplementationUnsupported;
        return report;
    }

    report.cuda_status = cuda::RuntimePipeline<FloatT>::decompress(
        input, scale, output, workspace, request.bit_width, request.block_bytes, blocks,
        signed_values, execution_context, request.rounding, request.cuda_strategy);
    report.status = report.cuda_status ? HostOperationStatus::Success : HostOperationStatus::CudaFailure;
    report.implementation = request.cuda_strategy == cuda::PipelineStrategy::Fused
        ? "cuda/device/fused" : "cuda/device/staged";
    report.chunks = blocks == 0 ? 0 : 1;
    report.completion_pending = report.cuda_status.ok() && blocks != 0;
    return report;
}

// Additive host-resident dispatcher. CPU-only requests do not query or
// initialize CUDA. Automatic GPU offload only occurs when both the caller's
// permit_cuda_offload and permit_transfers flags are set; otherwise host spans
// use the existing CPU runtime dispatcher. Device spans remain on the direct
// pernix::cuda APIs.
template <typename FloatT>
[[nodiscard]] HostOperationReport compress_host(
    const std::span<const FloatT> input, const FloatT inverse_scale,
    const std::span<std::uint8_t> output, const std::size_t blocks,
    const HostPipelineRequest& request, cuda::HostPipelineContext<FloatT>* cuda_context = nullptr) {
    static_assert(std::is_same_v<FloatT, f32> || std::is_same_v<FloatT, f64>);
    HostOperationReport report{};
    report.cpu_strategy = request.cpu_strategy;
    report.cuda_strategy = request.cuda_strategy;
    if (request.domain.input_memory == execution::MemoryDomain::CudaDevice ||
        request.domain.output_memory == execution::MemoryDomain::CudaDevice ||
        request.bit_width == 0 || request.bit_width > 32 || !pernix::detail::is_valid_block_size(request.block_bytes) ||
        !detail::valid_rounding(request.rounding)) {
        report.selection.status = execution::DomainSelectionStatus::InvalidRequest;
        report.status = HostOperationStatus::SelectionFailure;
        return report;
    }
    const bool matching_context = cuda_context != nullptr && cuda_context->initialized() &&
        cuda_context->config().bit_width == request.bit_width &&
        cuda_context->config().block_bytes == request.block_bytes &&
        cuda_context->config().strategy == request.cuda_strategy;
    const bool canonical_policy = request.numerical_backend == StageBackend::Automatic &&
        request.integer_backend == StageBackend::Automatic &&
        request.cpu_strategy == PipelineStrategy::Automatic;
    const bool context_compatible = matching_context && canonical_policy;
    const auto resolved_request = detail::resolve_cuda_capabilities(
        request.domain, matching_context ? cuda_context->info().device_ordinal : -1, context_compatible);
    report.selection = execution::select_domain(resolved_request);
    if (!report.selection) {
        report.status = HostOperationStatus::SelectionFailure;
        return report;
    }
    if (report.selection.actual == execution::Domain::Cuda) {
        if (cuda_context == nullptr || !context_compatible) {
            report.selection.status = execution::DomainSelectionStatus::CudaImplementationUnsupported;
            report.status = HostOperationStatus::SelectionFailure;
            return report;
        }
        if (request.domain.input_memory == execution::MemoryDomain::PinnedHost &&
            request.domain.output_memory == execution::MemoryDomain::PinnedHost) {
            report.transfer_strategy = HostTransferStrategy::CallerPinned;
            report.cuda_status = cuda_context->wait();
            if (report.cuda_status) {
                report.cuda_status = cuda_context->enqueue_compress(
                    cuda::PinnedHostSpan<const FloatT>{input.data(), input.size()},
                    cuda::PinnedHostSpan<std::uint8_t>{output.data(), output.size()},
                    blocks, inverse_scale, request.rounding);
            }
            if (report.cuda_status) report.cuda_status = cuda_context->wait();
        } else {
            report.transfer_strategy = HostTransferStrategy::InternalPinnedStaging;
            report.cuda_status = cuda_context->compress(
                {input.data(), input.size()}, {output.data(), output.size()}, blocks,
                inverse_scale, request.rounding);
        }
        report.status = report.cuda_status ? HostOperationStatus::Success : HostOperationStatus::CudaFailure;
        report.implementation = request.cuda_strategy == cuda::PipelineStrategy::Fused
            ? "cuda/host-chunked/fused" : "cuda/host-chunked/staged";
        const auto max_chunk = cuda_context->info().max_codec_blocks_per_chunk;
        report.chunks = blocks == 0 ? 0 : blocks / max_chunk + (blocks % max_chunk != 0 ? 1U : 0U);
        return report;
    }

    if (!detail::cpu_rounding_matches(request.rounding)) {
        report.status = HostOperationStatus::CpuFailure;
        report.cpu_status = PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
        report.implementation = "cpu/rounding-environment-mismatch";
        return report;
    }
    if (blocks > std::numeric_limits<u32>::max()) {
        report.status = HostOperationStatus::CpuFailure;
        report.cpu_status = PERNIX_STATUS_INVALID_ARGUMENT;
        report.implementation = "cpu/block-count-out-of-range";
        return report;
    }
    RuntimePipelineRequest cpu_request{};
    cpu_request.bit_width = static_cast<u8>(request.bit_width);
    cpu_request.block_bytes = request.block_bytes;
    cpu_request.numerical_backend = request.numerical_backend;
    cpu_request.integer_backend = request.integer_backend;
    cpu_request.strategy = request.cpu_strategy;
    RuntimePipelineDispatcher dispatcher;
    report.cpu_status = RuntimePipelineDispatcher::create(cpu_request, dispatcher);
    if (report.cpu_status == PERNIX_STATUS_OK) {
        report.cpu_status = dispatcher.compress_blocks<FloatT>(input, inverse_scale, output,
                                                               static_cast<u32>(blocks));
    }
    report.status = report.cpu_status == PERNIX_STATUS_OK ? HostOperationStatus::Success
                                                          : HostOperationStatus::CpuFailure;
    report.implementation = dispatcher.implementation_name();
    report.actual_cpu_strategy = dispatcher.strategy();
    report.chunks = blocks == 0 ? 0 : 1;
    return report;
}

template <typename FloatT>
[[nodiscard]] HostOperationReport decompress_host(
    const std::span<const std::uint8_t> input, const FloatT scale,
    const std::span<FloatT> output, const std::size_t blocks, const bool signed_values,
    const HostPipelineRequest& request, cuda::HostPipelineContext<FloatT>* cuda_context = nullptr) {
    static_assert(std::is_same_v<FloatT, f32> || std::is_same_v<FloatT, f64>);
    HostOperationReport report{};
    report.cpu_strategy = request.cpu_strategy;
    report.cuda_strategy = request.cuda_strategy;
    if (request.domain.input_memory == execution::MemoryDomain::CudaDevice ||
        request.domain.output_memory == execution::MemoryDomain::CudaDevice ||
        request.bit_width == 0 || request.bit_width > 32 || !pernix::detail::is_valid_block_size(request.block_bytes) ||
        !detail::valid_rounding(request.rounding)) {
        report.selection.status = execution::DomainSelectionStatus::InvalidRequest;
        report.status = HostOperationStatus::SelectionFailure;
        return report;
    }
    const bool matching_context = cuda_context != nullptr && cuda_context->initialized() &&
        cuda_context->config().bit_width == request.bit_width &&
        cuda_context->config().block_bytes == request.block_bytes &&
        cuda_context->config().strategy == request.cuda_strategy;
    const bool canonical_policy = request.numerical_backend == StageBackend::Automatic &&
        request.integer_backend == StageBackend::Automatic &&
        request.cpu_strategy == PipelineStrategy::Automatic;
    const bool context_compatible = matching_context && canonical_policy;
    const auto resolved_request = detail::resolve_cuda_capabilities(
        request.domain, matching_context ? cuda_context->info().device_ordinal : -1, context_compatible);
    report.selection = execution::select_domain(resolved_request);
    if (!report.selection) {
        report.status = HostOperationStatus::SelectionFailure;
        return report;
    }
    if (report.selection.actual == execution::Domain::Cuda) {
        if (cuda_context == nullptr || !context_compatible) {
            report.selection.status = execution::DomainSelectionStatus::CudaImplementationUnsupported;
            report.status = HostOperationStatus::SelectionFailure;
            return report;
        }
        if (request.domain.input_memory == execution::MemoryDomain::PinnedHost &&
            request.domain.output_memory == execution::MemoryDomain::PinnedHost) {
            report.transfer_strategy = HostTransferStrategy::CallerPinned;
            report.cuda_status = cuda_context->wait();
            if (report.cuda_status) {
                report.cuda_status = cuda_context->enqueue_decompress(
                    cuda::PinnedHostSpan<const std::uint8_t>{input.data(), input.size()},
                    cuda::PinnedHostSpan<FloatT>{output.data(), output.size()}, blocks,
                    scale, signed_values, request.rounding);
            }
            if (report.cuda_status) report.cuda_status = cuda_context->wait();
        } else {
            report.transfer_strategy = HostTransferStrategy::InternalPinnedStaging;
            report.cuda_status = cuda_context->decompress(
                {input.data(), input.size()}, {output.data(), output.size()}, blocks,
                scale, signed_values, request.rounding);
        }
        report.status = report.cuda_status ? HostOperationStatus::Success : HostOperationStatus::CudaFailure;
        report.implementation = request.cuda_strategy == cuda::PipelineStrategy::Fused
            ? "cuda/host-chunked/fused" : "cuda/host-chunked/staged";
        const auto max_chunk = cuda_context->info().max_codec_blocks_per_chunk;
        report.chunks = blocks == 0 ? 0 : blocks / max_chunk + (blocks % max_chunk != 0 ? 1U : 0U);
        return report;
    }

    if (!detail::cpu_rounding_matches(request.rounding)) {
        report.status = HostOperationStatus::CpuFailure;
        report.cpu_status = PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION;
        report.implementation = "cpu/rounding-environment-mismatch";
        return report;
    }
    if (blocks > std::numeric_limits<u32>::max()) {
        report.status = HostOperationStatus::CpuFailure;
        report.cpu_status = PERNIX_STATUS_INVALID_ARGUMENT;
        report.implementation = "cpu/block-count-out-of-range";
        return report;
    }
    RuntimePipelineRequest cpu_request{};
    cpu_request.bit_width = static_cast<u8>(request.bit_width);
    cpu_request.block_bytes = request.block_bytes;
    cpu_request.numerical_backend = request.numerical_backend;
    cpu_request.integer_backend = request.integer_backend;
    cpu_request.strategy = request.cpu_strategy;
    RuntimePipelineDispatcher dispatcher;
    report.cpu_status = RuntimePipelineDispatcher::create(cpu_request, dispatcher);
    if (report.cpu_status == PERNIX_STATUS_OK) {
        report.cpu_status = dispatcher.decompress_blocks<FloatT>(input, scale, output,
            static_cast<u32>(blocks), signed_values);
    }
    report.status = report.cpu_status == PERNIX_STATUS_OK ? HostOperationStatus::Success
                                                          : HostOperationStatus::CpuFailure;
    report.implementation = dispatcher.implementation_name();
    report.actual_cpu_strategy = dispatcher.strategy();
    report.chunks = blocks == 0 ? 0 : 1;
    return report;
}

}  // namespace pernix::runtime

#endif  // PERNIX_CUDA_RUNTIME_HPP
