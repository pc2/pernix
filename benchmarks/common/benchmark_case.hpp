#ifndef PERNIX_BENCHMARKS_COMMON_BENCHMARK_CASE_HPP
#define PERNIX_BENCHMARKS_COMMON_BENCHMARK_CASE_HPP

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <type_traits>

#include <validation/capabilities.hpp>
#include <validation/execution.hpp>
#include <validation/operations.hpp>
#include <validation/registry.hpp>
#include <validation/workload.hpp>

#include "config.hpp"

namespace pernix::benchmarks {
enum class PipelineStrategy : std::uint8_t {
    Fused,
    Staged,
    RegisterFused,
};

enum class RuntimeSelection : std::uint8_t {
    None,
    Explicit,
    Automatic,
};

struct BenchmarkCase {
    const validation::BackendDescriptor* backend = nullptr;
    validation::Operation operation              = validation::Operation::Compress;
    validation::ValueType value_type             = validation::ValueType::Float32;
    validation::SignMode sign_mode               = validation::SignMode::NotApplicable;
    validation::ExecutionPolicy execution_policy = validation::ExecutionPolicy::Sequential;
    MeasurementMode measurement_mode             = MeasurementMode::Kernel;
    validation::Distribution distribution        = validation::Distribution::Uniform;
    std::uint8_t bit_width                       = 1;
    std::uint32_t block_bytes                    = 64;
    WorkloadSize size{};
    std::uint64_t seed         = 0;
    unsigned requested_threads = 1;
    PipelineStrategy pipeline_strategy = PipelineStrategy::Fused;
    bool force_parallel = true;
    std::size_t min_bytes_per_thread = 16384;
    bool explicit_sequential = false;
    RuntimeSelection runtime_selection = RuntimeSelection::None;
    const pernix::internal::dispatch_registry::StageBackendDescriptor* stage_backend = nullptr;
    const pernix::internal::dispatch_registry::StageBackendDescriptor* stage_backend_secondary = nullptr;
    const pernix::internal::dispatch_registry::FusionBackendDescriptor* fusion_backend = nullptr;
};

template <typename FloatT>
std::optional<validation::Workload> case_workload(const BenchmarkCase& benchmark_case) noexcept {
    const std::size_t value_bytes = benchmark_case.value_type == validation::ValueType::Float64 ? sizeof(double) : sizeof(std::uint32_t);
    return validation::make_workload(benchmark_case.operation, benchmark_case.bit_width, benchmark_case.block_bytes, value_bytes,
                                     benchmark_case.size.bytes, benchmark_case.size.single_block);
}

inline std::string benchmark_name(const BenchmarkCase& benchmark_case) {
    std::string backend_name = benchmark_case.backend == nullptr ? "unknown" : std::string(benchmark_case.backend->name);
    if (benchmark_case.runtime_selection == RuntimeSelection::Automatic) {
        backend_name = "runtime-auto";
    } else if (benchmark_case.runtime_selection == RuntimeSelection::Explicit) {
        backend_name = "runtime-explicit";
    } else if (benchmark_case.fusion_backend != nullptr) {
        backend_name = std::string(benchmark_case.fusion_backend->name);
    } else if (benchmark_case.stage_backend != nullptr) {
        backend_name = std::string(benchmark_case.stage_backend->name);
        if (benchmark_case.operation == validation::Operation::Compress || benchmark_case.operation == validation::Operation::Decompress) {
            using StageBackend = pernix::internal::dispatch_registry::StageBackend;
            const auto primary_backend = benchmark_case.stage_backend->backend;
            const auto secondary_backend = benchmark_case.stage_backend_secondary == nullptr
                                               ? StageBackend::Scalar
                                               : benchmark_case.stage_backend_secondary->backend;
            if (primary_backend == StageBackend::Arm64Neon || secondary_backend == StageBackend::Arm64Neon ||
                primary_backend == StageBackend::Arm64Sve || secondary_backend == StageBackend::Arm64Sve ||
                primary_backend == StageBackend::Arm64Sve2 || secondary_backend == StageBackend::Arm64Sve2) {
                const std::string primary_name(benchmark_case.stage_backend->name);
                const std::string secondary_name = benchmark_case.stage_backend_secondary == nullptr
                                                       ? "scalar"
                                                       : std::string(benchmark_case.stage_backend_secondary->name);
                const std::string first = benchmark_case.operation == validation::Operation::Compress
                                              ? primary_name
                                              : secondary_name;
                const std::string second = benchmark_case.operation == validation::Operation::Compress
                                               ? secondary_name
                                               : primary_name;
                backend_name = first + "+" + second;
            } else if (benchmark_case.stage_backend_secondary != nullptr &&
                (benchmark_case.stage_backend->backend == pernix::internal::dispatch_registry::StageBackend::X86Avx2 ||
                 benchmark_case.stage_backend->backend == pernix::internal::dispatch_registry::StageBackend::X86Avx512F)) {
                const std::string first = benchmark_case.operation == validation::Operation::Compress
                                              ? std::string(benchmark_case.stage_backend->name)
                                              : std::string(benchmark_case.stage_backend_secondary->name);
                const std::string second = benchmark_case.operation == validation::Operation::Compress
                                               ? std::string(benchmark_case.stage_backend_secondary->name)
                                               : std::string(benchmark_case.stage_backend->name);
                backend_name = first + "+" + second;
            } else {
                backend_name = "scalar+" + backend_name;
            }
        }
    }
    std::string name = "cpu/" + backend_name + "/" +
                       std::string(validation::operation_name(benchmark_case.operation)) + "/" +
                       std::string(measurement_mode_name(benchmark_case.measurement_mode));
    if (validation::uses_float_values(benchmark_case.operation)) {
        name += "/" + std::string(validation::value_type_name(benchmark_case.value_type));
    }
    if (benchmark_case.operation == validation::Operation::Pack || benchmark_case.operation == validation::Operation::Unpack) {
        name += "/" + std::string(validation::value_type_name(benchmark_case.value_type));
    }
    if (benchmark_case.operation == validation::Operation::Decompress || benchmark_case.operation == validation::Operation::Dequantize) {
        name += "/" + std::string(validation::sign_mode_name(benchmark_case.sign_mode));
    }
    if (benchmark_case.pipeline_strategy == PipelineStrategy::Staged) {
        name += "/pipeline:staged";
    } else if (benchmark_case.pipeline_strategy == PipelineStrategy::RegisterFused) {
        name += "/pipeline:register-fused";
    }
    if (benchmark_case.runtime_selection == RuntimeSelection::Automatic) name += "/dispatch:auto";
    if (benchmark_case.runtime_selection == RuntimeSelection::Explicit) name += "/dispatch:explicit";
    name += "/bits:" + std::to_string(benchmark_case.bit_width);
    if (benchmark_case.operation != validation::Operation::Quantize && benchmark_case.operation != validation::Operation::Dequantize) {
        name += "/block:" + std::to_string(benchmark_case.block_bytes);
    }
    name += "/size:" + benchmark_case.size.name() + "/" + std::string(validation::execution_policy_name(benchmark_case.execution_policy));
    if (benchmark_case.execution_policy == validation::ExecutionPolicy::OpenMp) {
        name += "/threads:" + std::to_string(benchmark_case.requested_threads);
        if (!benchmark_case.force_parallel) name += "/mode:auto";
    }
    if (benchmark_case.execution_policy == validation::ExecutionPolicy::Sequential && benchmark_case.explicit_sequential)
        name += "/policy:explicit";
    return name;
}
}  // namespace pernix::benchmarks

#endif  // PERNIX_BENCHMARKS_COMMON_BENCHMARK_CASE_HPP
