#ifndef PERNIX_BENCHMARKS_COMMON_REGISTRATION_HPP
#define PERNIX_BENCHMARKS_COMMON_REGISTRATION_HPP

#include <array>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include <benchmark/benchmark.h>
#include <validation/capabilities.hpp>
#include <validation/registry.hpp>

#include "../operations/compress.hpp"
#include "../operations/dequantize.hpp"
#include "../operations/decompress.hpp"
#include "../operations/pack.hpp"
#include "../operations/staged_pipeline.hpp"
#include "../operations/register_fused_pipeline.hpp"
#include "../operations/quantize.hpp"
#include "../operations/unpack.hpp"
#include "benchmark_case.hpp"
#include "config.hpp"
#include "metadata.hpp"

namespace pernix::benchmarks {
struct RegistryReport {
    std::size_t registered = 0;
    std::map<std::tuple<std::string, std::string, std::string>, std::size_t> filtered;
    std::vector<std::string> runtime_unavailable;
    std::vector<std::string> not_compiled;
    std::vector<std::string> operations_unavailable;

    std::string summary() const {
        std::ostringstream stream;
        stream << "registered=" << registered << "; backends=";
        const auto backends = validation::registered_backends();
        for (std::size_t index = 0; index < backends.size(); ++index) {
            if (index != 0)
                stream << ',';
            stream << backends[index].name;
        }
        stream << "; stage_backends=";
        const auto stage_backends = validation::registered_stage_backends();
        for (std::size_t index = 0; index < stage_backends.size(); ++index) {
            if (index != 0) stream << ',';
            stream << stage_backends[index].name;
            if (!stage_backends[index].capabilities.common.compiled) stream << "(not-compiled)";
        }
        stream << "; runtime_unavailable=" << (runtime_unavailable.empty() ? "none" : join_strings(runtime_unavailable, ","));
        stream << "; not_compiled=" << (not_compiled.empty() ? "none" : join_strings(not_compiled, ","));
        stream << "; unavailable_operations=" << (operations_unavailable.empty() ? "none" : join_strings(operations_unavailable, ","));
        return stream.str();
    }

    void print_diagnostics() const {
        for (const auto& backend : runtime_unavailable) {
            std::fprintf(stderr, "PERNIX benchmark: skipping backend %s: runtime CPU or OS capability is unavailable\n", backend.c_str());
        }
        if (!not_compiled.empty()) {
            std::fprintf(stderr, "PERNIX benchmark: implementations not compiled: %s\n", join_strings(not_compiled, ",").c_str());
        }
        for (const auto& operation : operations_unavailable) {
            std::fprintf(stderr, "PERNIX benchmark: operation %s has no registered implementation; not benchmarked\n", operation.c_str());
        }
        for (const auto& [key, count] : filtered) {
            const auto& [backend, operation, reason] = key;
            std::fprintf(stderr, "PERNIX benchmark: filtered %zu %s/%s configurations: %s\n", count, backend.c_str(), operation.c_str(),
                         reason.c_str());
        }
    }
};

std::size_t register_runtime_dispatch_benchmarks(const Options& options);
#if defined(PERNIX_BENCHMARK_CUDA)
std::size_t register_cuda_benchmarks(const Options& options);
#endif

inline void add_filtered(RegistryReport& report, const validation::BackendDescriptor& descriptor, const validation::Operation operation,
                         const validation::AvailabilityReason reason) {
    ++report.filtered[{std::string(descriptor.name), std::string(validation::operation_name(operation)),
                       std::string(validation::availability_reason_name(reason))}];
}

inline bool operation_has_adapter(const validation::BackendDescriptor& descriptor, const validation::Operation operation) {
    return validation::supports_operation(descriptor, operation) &&
           (operation == validation::Operation::Compress || operation == validation::Operation::Decompress ||
            descriptor.backend == pernix::Backend::Fallback);
}

template <typename FloatT>
bool selector_available(const BenchmarkCase& benchmark_case) {
    if (benchmark_case.fusion_backend != nullptr) {
        using namespace pernix::internal::dispatch_registry;
        const auto& descriptor = *benchmark_case.fusion_backend;
        if (!descriptor.capabilities.compiled || !fusion_backend_available(descriptor.backend) || !descriptor.capabilities.batch ||
            benchmark_case.bit_width < descriptor.capabilities.min_bit_width ||
            benchmark_case.bit_width > descriptor.capabilities.max_bit_width ||
            (descriptor.capabilities.block_size_mask & block_size_bit(benchmark_case.block_bytes)) == 0) return false;
        if (benchmark_case.operation == validation::Operation::Compress) {
            if constexpr (!std::is_same_v<FloatT, float> && !std::is_same_v<FloatT, double>) return false;
            if ((descriptor.operations_and_types & CapabilityCompression) == 0) return false;
            if constexpr (std::is_same_v<FloatT, float>) return descriptor.compress_f32 != nullptr;
            else return descriptor.compress_f64 != nullptr;
        }
        if (benchmark_case.operation == validation::Operation::Decompress) {
            if constexpr (!std::is_same_v<FloatT, float> && !std::is_same_v<FloatT, double>) return false;
            if ((descriptor.operations_and_types & CapabilityDecompression) == 0) return false;
            if (benchmark_case.sign_mode == validation::SignMode::Signed &&
                (descriptor.operations_and_types & CapabilitySignedValues) == 0) return false;
            if (benchmark_case.sign_mode == validation::SignMode::Unsigned &&
                (descriptor.operations_and_types & CapabilityUnsignedValues) == 0) return false;
            if constexpr (std::is_same_v<FloatT, float>) return descriptor.decompress_f32 != nullptr;
            else return descriptor.decompress_f64 != nullptr;
        }
        return false;
    }
    if (benchmark_case.stage_backend != nullptr) {
        using StageBackend = pernix::internal::dispatch_registry::StageBackend;
        if (benchmark_case.stage_backend->backend == StageBackend::Arm64Sve) {
            if (benchmark_case.operation == validation::Operation::Quantize) {
                if constexpr (std::is_same_v<FloatT, float> || std::is_same_v<FloatT, double>)
                    return stage_support::select_quantize<FloatT, pernix::backend::SVE>(benchmark_case.bit_width) != nullptr;
            }
            if (benchmark_case.operation == validation::Operation::Dequantize) {
                if constexpr (std::is_same_v<FloatT, float> || std::is_same_v<FloatT, double>)
                    return stage_support::select_dequantize<FloatT, pernix::backend::SVE>(benchmark_case.bit_width) != nullptr;
            }
            if (benchmark_case.operation == validation::Operation::Pack) {
                if constexpr (std::is_same_v<FloatT, pernix::detail::SignedQuantizedValue> ||
                              std::is_same_v<FloatT, pernix::detail::RawPackedValue>)
                    return stage_support::select_pack<pernix::backend::SVE, FloatT>(benchmark_case.bit_width,
                                                                                    benchmark_case.block_bytes) != nullptr;
            }
            if (benchmark_case.operation == validation::Operation::Unpack)
                return stage_support::select_unpack<pernix::backend::SVE>(benchmark_case.bit_width,
                                                                          benchmark_case.block_bytes) != nullptr;
            if (benchmark_case.operation == validation::Operation::Compress ||
                benchmark_case.operation == validation::Operation::Decompress) {
                if constexpr (std::is_same_v<FloatT, float> || std::is_same_v<FloatT, double>)
                    return select_staged_functions<FloatT>(benchmark_case) != nullptr;
            }
            return false;
        }
        if (benchmark_case.stage_backend->backend == StageBackend::Arm64Sve2) {
            if (benchmark_case.operation == validation::Operation::Pack) {
                if constexpr (std::is_same_v<FloatT, pernix::detail::SignedQuantizedValue> ||
                              std::is_same_v<FloatT, pernix::detail::RawPackedValue>)
                    return stage_support::select_pack<pernix::backend::SVE2, FloatT>(benchmark_case.bit_width,
                                                                                     benchmark_case.block_bytes) != nullptr;
            }
            if (benchmark_case.operation == validation::Operation::Unpack)
                return stage_support::select_unpack<pernix::backend::SVE2>(benchmark_case.bit_width,
                                                                           benchmark_case.block_bytes) != nullptr;
            return false;
        }
        if (benchmark_case.stage_backend->backend == StageBackend::Arm64Neon) {
            if (benchmark_case.operation == validation::Operation::Quantize) {
                if constexpr (std::is_same_v<FloatT, float> || std::is_same_v<FloatT, double>)
                    return stage_support::select_quantize<FloatT, pernix::backend::NEON>(benchmark_case.bit_width) != nullptr;
            }
            if (benchmark_case.operation == validation::Operation::Dequantize) {
                if constexpr (std::is_same_v<FloatT, float> || std::is_same_v<FloatT, double>)
                    return stage_support::select_dequantize<FloatT, pernix::backend::NEON>(benchmark_case.bit_width) != nullptr;
            }
            if (benchmark_case.operation == validation::Operation::Pack) {
                if constexpr (std::is_same_v<FloatT, pernix::detail::SignedQuantizedValue> ||
                              std::is_same_v<FloatT, pernix::detail::RawPackedValue>)
                    return stage_support::select_pack<pernix::backend::NEON, FloatT>(benchmark_case.bit_width,
                                                                                     benchmark_case.block_bytes) != nullptr;
            }
            if (benchmark_case.operation == validation::Operation::Unpack)
                return stage_support::select_unpack<pernix::backend::NEON>(benchmark_case.bit_width,
                                                                           benchmark_case.block_bytes) != nullptr;
            if (benchmark_case.operation == validation::Operation::Compress ||
                benchmark_case.operation == validation::Operation::Decompress) {
                if constexpr (std::is_same_v<FloatT, float> || std::is_same_v<FloatT, double>)
                    return select_staged_functions<FloatT>(benchmark_case) != nullptr;
            }
            return false;
        }
        if (benchmark_case.stage_backend->backend == StageBackend::Scalar &&
            benchmark_case.stage_backend_secondary != nullptr &&
            benchmark_case.stage_backend_secondary->backend == StageBackend::Arm64Neon &&
            (benchmark_case.operation == validation::Operation::Compress ||
             benchmark_case.operation == validation::Operation::Decompress)) {
            if constexpr (std::is_same_v<FloatT, float> || std::is_same_v<FloatT, double>)
                return select_staged_functions<FloatT>(benchmark_case) != nullptr;
        }
        if (benchmark_case.stage_backend->backend == StageBackend::Scalar &&
            benchmark_case.stage_backend_secondary != nullptr &&
            benchmark_case.stage_backend_secondary->backend == StageBackend::Arm64Sve &&
            (benchmark_case.operation == validation::Operation::Compress ||
             benchmark_case.operation == validation::Operation::Decompress)) {
            if constexpr (std::is_same_v<FloatT, float> || std::is_same_v<FloatT, double>)
                return select_staged_functions<FloatT>(benchmark_case) != nullptr;
        }
        if (benchmark_case.stage_backend_secondary != nullptr &&
            benchmark_case.stage_backend_secondary->backend == StageBackend::Arm64Sve2 &&
            (benchmark_case.stage_backend->backend == StageBackend::Scalar ||
             benchmark_case.stage_backend->backend == StageBackend::Arm64Neon ||
             benchmark_case.stage_backend->backend == StageBackend::Arm64Sve) &&
            (benchmark_case.operation == validation::Operation::Compress ||
             benchmark_case.operation == validation::Operation::Decompress)) {
            if constexpr (std::is_same_v<FloatT, float> || std::is_same_v<FloatT, double>)
                return select_staged_functions<FloatT>(benchmark_case) != nullptr;
        }
        if (benchmark_case.stage_backend->backend == StageBackend::X86Bmi2) {
            if (benchmark_case.operation == validation::Operation::Pack) {
                if constexpr (std::is_same_v<FloatT, pernix::detail::SignedQuantizedValue> ||
                              std::is_same_v<FloatT, pernix::detail::RawPackedValue>)
                    return stage_support::select_pack<pernix::backend::BMI2, FloatT>(benchmark_case.bit_width,
                                                                                    benchmark_case.block_bytes) != nullptr;
            }
            if (benchmark_case.operation == validation::Operation::Unpack)
                return stage_support::select_unpack<pernix::backend::BMI2>(benchmark_case.bit_width,
                                                                           benchmark_case.block_bytes) != nullptr;
            if (benchmark_case.operation == validation::Operation::Compress ||
                benchmark_case.operation == validation::Operation::Decompress) {
                if constexpr (std::is_same_v<FloatT, float> || std::is_same_v<FloatT, double>)
                    return pipeline_support::select_staged_pipeline<FloatT, pernix::backend::BMI2,
                                                                    pernix::backend::BMI2>(benchmark_case.bit_width,
                                                                                           benchmark_case.block_bytes) != nullptr;
            }
            return false;
        }
        if (benchmark_case.stage_backend->backend == StageBackend::X86Avx2) {
            if (benchmark_case.operation == validation::Operation::Pack) {
                if constexpr (std::is_same_v<FloatT, pernix::detail::SignedQuantizedValue> ||
                              std::is_same_v<FloatT, pernix::detail::RawPackedValue>)
                    return stage_support::select_pack<pernix::backend::AVX2, FloatT>(benchmark_case.bit_width,
                                                                                     benchmark_case.block_bytes) != nullptr;
            }
            if (benchmark_case.operation == validation::Operation::Unpack)
                return stage_support::select_unpack<pernix::backend::AVX2>(benchmark_case.bit_width, benchmark_case.block_bytes) != nullptr;
            if (benchmark_case.operation == validation::Operation::Quantize) {
                if constexpr (std::is_same_v<FloatT, float> || std::is_same_v<FloatT, double>)
                    return stage_support::select_quantize<FloatT, pernix::backend::AVX2>(benchmark_case.bit_width) != nullptr;
            }
            if (benchmark_case.operation == validation::Operation::Dequantize) {
                if constexpr (std::is_same_v<FloatT, float> || std::is_same_v<FloatT, double>)
                    return stage_support::select_dequantize<FloatT, pernix::backend::AVX2>(benchmark_case.bit_width) != nullptr;
            }
            if (benchmark_case.operation == validation::Operation::Compress ||
                benchmark_case.operation == validation::Operation::Decompress) {
                if constexpr (std::is_same_v<FloatT, float> || std::is_same_v<FloatT, double>)
                    return select_staged_functions<FloatT>(benchmark_case) != nullptr;
            }
        }
        if (benchmark_case.stage_backend->backend == StageBackend::X86Avx512F) {
            if (benchmark_case.operation == validation::Operation::Quantize) {
                if constexpr (std::is_same_v<FloatT, float> || std::is_same_v<FloatT, double>)
                    return stage_support::select_quantize<FloatT, pernix::backend::AVX512F>(benchmark_case.bit_width) != nullptr;
            }
            if (benchmark_case.operation == validation::Operation::Dequantize) {
                if constexpr (std::is_same_v<FloatT, float> || std::is_same_v<FloatT, double>)
                    return stage_support::select_dequantize<FloatT, pernix::backend::AVX512F>(benchmark_case.bit_width) != nullptr;
            }
            if (benchmark_case.operation == validation::Operation::Compress ||
                benchmark_case.operation == validation::Operation::Decompress) {
                if constexpr (std::is_same_v<FloatT, float> || std::is_same_v<FloatT, double>)
                    return select_staged_functions<FloatT>(benchmark_case) != nullptr;
            }
            return false;
        }
        if (benchmark_case.stage_backend->backend == StageBackend::X86Avx512VBMI) {
            if (benchmark_case.operation == validation::Operation::Pack) {
                if constexpr (std::is_same_v<FloatT, pernix::detail::SignedQuantizedValue> ||
                              std::is_same_v<FloatT, pernix::detail::RawPackedValue>)
                    return stage_support::select_pack<pernix::backend::AVX512VBMI, FloatT>(benchmark_case.bit_width,
                                                                                           benchmark_case.block_bytes) != nullptr;
            }
            if (benchmark_case.operation == validation::Operation::Unpack)
                return stage_support::select_unpack<pernix::backend::AVX512VBMI>(benchmark_case.bit_width,
                                                                                 benchmark_case.block_bytes) != nullptr;
            if (benchmark_case.operation == validation::Operation::Compress ||
                benchmark_case.operation == validation::Operation::Decompress) {
                if constexpr (std::is_same_v<FloatT, float> || std::is_same_v<FloatT, double>)
                    return select_staged_functions<FloatT>(benchmark_case) != nullptr;
            }
            return false;
        }
        return false;
    }
    const auto& descriptor = *benchmark_case.backend;
    if (benchmark_case.operation == validation::Operation::Compress) {
        if constexpr (!std::is_same_v<FloatT, float> && !std::is_same_v<FloatT, double>) {
            return false;
        } else {
        if constexpr (std::is_same_v<FloatT, float>) {
            if (!descriptor.compress_block_f32(benchmark_case.bit_width, benchmark_case.block_bytes))
                return false;
            return benchmark_case.size.single_block ||
                   static_cast<bool>(descriptor.compress_blocks_f32(benchmark_case.bit_width, benchmark_case.block_bytes));
        } else {
            if (!descriptor.compress_block_f64(benchmark_case.bit_width, benchmark_case.block_bytes))
                return false;
            return benchmark_case.size.single_block ||
                   static_cast<bool>(descriptor.compress_blocks_f64(benchmark_case.bit_width, benchmark_case.block_bytes));
        }
        }
    }
    if (benchmark_case.operation == validation::Operation::Decompress) {
        if constexpr (!std::is_same_v<FloatT, float> && !std::is_same_v<FloatT, double>) {
            return false;
        } else {
            const bool sign_values = benchmark_case.sign_mode == validation::SignMode::Signed;
            if constexpr (std::is_same_v<FloatT, float>) {
                if (!descriptor.decompress_block_f32(benchmark_case.bit_width, benchmark_case.block_bytes, sign_values))
                    return false;
                return benchmark_case.size.single_block || static_cast<bool>(descriptor.decompress_blocks_f32(
                                                              benchmark_case.bit_width, benchmark_case.block_bytes, sign_values));
            } else {
                if (!descriptor.decompress_block_f64(benchmark_case.bit_width, benchmark_case.block_bytes, sign_values))
                    return false;
                return benchmark_case.size.single_block || static_cast<bool>(descriptor.decompress_blocks_f64(
                                                              benchmark_case.bit_width, benchmark_case.block_bytes, sign_values));
            }
        }
    }
    if (benchmark_case.operation == validation::Operation::Quantize) {
        if constexpr (std::is_same_v<FloatT, float> || std::is_same_v<FloatT, double>) {
            return stage_support::select_quantize<FloatT>(benchmark_case.bit_width) != nullptr;
        }
    }
    if (benchmark_case.operation == validation::Operation::Dequantize) {
        if constexpr (std::is_same_v<FloatT, float> || std::is_same_v<FloatT, double>) {
            return stage_support::select_dequantize<FloatT>(benchmark_case.bit_width) != nullptr;
        }
    }
    if (benchmark_case.operation == validation::Operation::Pack) {
        if constexpr (std::is_same_v<FloatT, pernix::detail::SignedQuantizedValue> ||
                      std::is_same_v<FloatT, pernix::detail::RawPackedValue>) {
            return stage_support::select_pack<pernix::backend::Scalar, FloatT>(benchmark_case.bit_width,
                                                                               benchmark_case.block_bytes) != nullptr;
        }
    }
    if (benchmark_case.operation == validation::Operation::Unpack) {
        return stage_support::select_unpack<pernix::backend::Scalar>(benchmark_case.bit_width, benchmark_case.block_bytes) != nullptr;
    }
    return false;
}

template <typename ValueT>
void register_case(RegistryReport& report, const BenchmarkCase& benchmark_case) {
    if (benchmark_case.stage_backend == nullptr && benchmark_case.backend != nullptr &&
        benchmark_case.backend->backend == pernix::Backend::Arm64Neon &&
        benchmark_case.operation == validation::Operation::Decompress &&
        benchmark_case.measurement_mode == MeasurementMode::Api) {
        ++report.filtered[{std::string(benchmark_case.backend->name), "decompress", "legacy public dispatcher unavailable"}];
        return;
    }
    if (!case_workload<ValueT>(benchmark_case) || !selector_available<ValueT>(benchmark_case)) {
        add_filtered(report, *benchmark_case.backend, benchmark_case.operation,
                     validation::AvailabilityReason::OperationConfigurationUnsupported);
        return;
    }
    const auto name  = benchmark_name(benchmark_case);
    auto* registered = benchmark::RegisterBenchmark(name.c_str(), [benchmark_case](benchmark::State& state) {
        if constexpr (std::is_same_v<ValueT, float> || std::is_same_v<ValueT, double>) {
            switch (benchmark_case.operation) {
                case validation::Operation::Compress:
                    if (benchmark_case.pipeline_strategy == PipelineStrategy::RegisterFused) {
                        run_register_fused_compress<ValueT>(state, benchmark_case);
                    } else if (benchmark_case.pipeline_strategy == PipelineStrategy::Staged) {
                        run_staged_compress<ValueT>(state, benchmark_case);
                    } else {
                        run_compress<ValueT>(state, benchmark_case);
                    }
                    break;
                case validation::Operation::Decompress:
                    if (benchmark_case.pipeline_strategy == PipelineStrategy::RegisterFused) {
                        run_register_fused_decompress<ValueT>(state, benchmark_case);
                    } else if (benchmark_case.pipeline_strategy == PipelineStrategy::Staged) {
                        run_staged_decompress<ValueT>(state, benchmark_case);
                    } else {
                        run_decompress<ValueT>(state, benchmark_case);
                    }
                    break;
                case validation::Operation::Quantize:
                    run_quantize<ValueT>(state, benchmark_case);
                    break;
                case validation::Operation::Dequantize:
                    if (benchmark_case.sign_mode == validation::SignMode::Signed) {
                        run_dequantize<ValueT, pernix::detail::SignedQuantizedValue>(state, benchmark_case);
                    } else {
                        run_dequantize<ValueT, pernix::detail::RawPackedValue>(state, benchmark_case);
                    }
                    break;
                default:
                    state.SkipWithError("floating-point benchmark selected for an integer operation");
                    break;
            }
        } else {
            if (benchmark_case.operation == validation::Operation::Pack) {
                run_pack<ValueT>(state, benchmark_case);
            } else if (benchmark_case.operation == validation::Operation::Unpack) {
                run_unpack(state, benchmark_case);
            } else {
                state.SkipWithError("integer benchmark selected for a floating-point operation");
            }
        }
    });
    registered->UseRealTime()->Unit(benchmark::kNanosecond);
    ++report.registered;
}

template <typename FloatT>
void register_fusion_pipeline_config(
    RegistryReport& report, const Options& options, const validation::BackendDescriptor& scalar_backend,
    const pernix::internal::dispatch_registry::FusionBackendDescriptor& fusion_backend,
    const validation::Operation operation, const validation::SignMode sign_mode,
    const std::uint8_t bit_width, const std::uint32_t block_bytes) {
    using namespace pernix::internal::dispatch_registry;
    const u16 required_operation = operation == validation::Operation::Compress
        ? CapabilityCompression : CapabilityDecompression;
    const u16 required_sign = sign_mode == validation::SignMode::Signed
        ? static_cast<u16>(CapabilitySignedValues)
        : sign_mode == validation::SignMode::Unsigned ? static_cast<u16>(CapabilityUnsignedValues) : u16{0};
    if ((fusion_backend.operations_and_types & required_operation) == 0 ||
        (fusion_backend.operations_and_types & required_sign) != required_sign ||
        (fusion_backend.capabilities.block_size_mask & block_size_bit(block_bytes)) == 0 ||
        bit_width < fusion_backend.capabilities.min_bit_width || bit_width > fusion_backend.capabilities.max_bit_width) return;
    if constexpr (std::is_same_v<FloatT, float>) {
        if ((fusion_backend.operations_and_types & CapabilityF32) == 0) return;
    } else {
        if ((fusion_backend.operations_and_types & CapabilityF64) == 0) return;
    }
    for (const auto size : options.sizes) {
        const std::array modes{MeasurementMode::Kernel, MeasurementMode::Api};
        const std::size_t mode_count = options.register_api_mode ? 2U : 1U;
        for (std::size_t mode_index = 0; mode_index < mode_count; ++mode_index) {
            const auto policy_count = options.register_openmp && (!size.single_block || options.openmp_single) ? 2U : 1U;
            for (std::size_t policy_index = 0; policy_index < policy_count; ++policy_index) {
                const auto policy = policy_index == 0 ? validation::ExecutionPolicy::Sequential
                                                       : validation::ExecutionPolicy::OpenMp;
                const auto thread_count = policy == validation::ExecutionPolicy::OpenMp
                    ? options.openmp_thread_counts.size() : 1U;
                for (std::size_t thread_index = 0; thread_index < thread_count; ++thread_index) {
                    if (policy == validation::ExecutionPolicy::OpenMp &&
                        (!fusion_backend.capabilities.thread_safe ||
                         (fusion_backend.operations_and_types & CapabilityThreadSafe) == 0)) {
                        ++report.filtered[{std::string(fusion_backend.name),
                            std::string(validation::operation_name(operation)), "thread-safety-unsupported"}];
                        continue;
                    }
                    BenchmarkCase benchmark_case{&scalar_backend, operation,
                        std::is_same_v<FloatT, float> ? validation::ValueType::Float32 : validation::ValueType::Float64,
                        sign_mode, policy, modes[mode_index], options.distribution, bit_width, block_bytes, size,
                        options.seed, policy == validation::ExecutionPolicy::OpenMp
                            ? options.openmp_thread_counts[thread_index] : 1U};
                    benchmark_case.fusion_backend = &fusion_backend;
                    benchmark_case.pipeline_strategy = PipelineStrategy::RegisterFused;
                    benchmark_case.force_parallel = !options.automatic_openmp;
                    benchmark_case.min_bytes_per_thread = options.min_bytes_per_thread;
                    benchmark_case.explicit_sequential = options.explicit_sequential;
                    register_case<FloatT>(report, benchmark_case);
                }
            }
        }
    }
}

template <typename ValueT>
void register_codec_case(RegistryReport& report, BenchmarkCase benchmark_case) {
    register_case<ValueT>(report, benchmark_case);
    if (benchmark_case.backend != nullptr && benchmark_case.backend->backend == pernix::Backend::Fallback &&
        (benchmark_case.operation == validation::Operation::Compress ||
         benchmark_case.operation == validation::Operation::Decompress)) {
        benchmark_case.pipeline_strategy = PipelineStrategy::Staged;
        register_case<ValueT>(report, benchmark_case);
    }
}

template <typename ValueT>
void register_operation_config(RegistryReport& report, const Options& options,
                               const validation::BackendDescriptor& descriptor, const validation::Operation operation,
                               const validation::ValueType value_type, const validation::SignMode sign_mode,
                               const std::uint8_t bit_width, const std::uint32_t block_bytes) {
    const auto reason = validation::configuration_reason(descriptor, operation, bit_width, block_bytes, value_type, sign_mode);
    if (reason != validation::AvailabilityReason::Available) {
        add_filtered(report, descriptor, operation, reason);
        return;
    }

    for (const auto size : options.sizes) {
        const auto size_reason = validation::configuration_reason(descriptor, operation, bit_width, block_bytes, value_type, sign_mode,
                                                                  !size.single_block);
        if (size_reason != validation::AvailabilityReason::Available) {
            add_filtered(report, descriptor, operation, size_reason);
            continue;
        }
        const std::array modes{MeasurementMode::Kernel, MeasurementMode::Api};
        const std::size_t mode_count = options.register_api_mode ? 2U : 1U;
        for (std::size_t mode_index = 0; mode_index < mode_count; ++mode_index) {
            const auto policy_count = options.register_openmp && (!size.single_block || options.openmp_single) ? 2U : 1U;
            for (std::size_t policy_index = 0; policy_index < policy_count; ++policy_index) {
                const auto policy = policy_index == 0 ? validation::ExecutionPolicy::Sequential : validation::ExecutionPolicy::OpenMp;
                const auto thread_count = policy == validation::ExecutionPolicy::OpenMp ? options.openmp_thread_counts.size() : 1U;
                for (std::size_t thread_index = 0; thread_index < thread_count; ++thread_index) {
                    if (policy == validation::ExecutionPolicy::OpenMp &&
                        validation::configuration_reason(descriptor, operation, bit_width, block_bytes, value_type, sign_mode, true,
                                                         true) != validation::AvailabilityReason::Available) {
                        add_filtered(report, descriptor, operation, validation::AvailabilityReason::ThreadSafetyUnsupported);
                        continue;
                    }
                    BenchmarkCase benchmark_case{&descriptor,
                                                 operation,
                                                 value_type,
                                                 sign_mode,
                                                 policy,
                                                 modes[mode_index],
                                                 options.distribution,
                                                 bit_width,
                                                 block_bytes,
                                                 size,
                                                 options.seed,
                                                 policy == validation::ExecutionPolicy::OpenMp
                                                     ? options.openmp_thread_counts[thread_index]
                                                     : 1U};
                    benchmark_case.force_parallel = !options.automatic_openmp;
                    benchmark_case.min_bytes_per_thread = options.min_bytes_per_thread;
                    benchmark_case.explicit_sequential = options.explicit_sequential;
                    register_case<ValueT>(report, benchmark_case);
                }
            }
        }
    }
}

template <typename ValueT>
void register_stage_operation_config(RegistryReport& report, const Options& options,
                                     const validation::BackendDescriptor& scalar_backend,
                                     const pernix::internal::dispatch_registry::StageBackendDescriptor& stage_backend,
                                     const validation::Operation operation, const validation::ValueType value_type,
                                     const validation::SignMode sign_mode,
                                     const pernix::internal::dispatch_registry::StageOperation stage_operation,
                                     const u8 value_representations, const u8 bit_width, const u32 block_bytes,
                                     const bool staged_pipeline = false) {
    using namespace pernix::internal::dispatch_registry;
    const auto add_stage_filter = [&](const validation::AvailabilityReason reason) {
        ++report.filtered[{std::string(stage_backend.name), std::string(validation::operation_name(operation)),
                           std::string(validation::availability_reason_name(reason))}];
    };
    if (!supports_stage_operation(stage_backend, stage_operation, bit_width, block_bytes, value_representations)) {
        add_stage_filter(validation::AvailabilityReason::OperationConfigurationUnsupported);
        return;
    }

    for (const auto size : options.sizes) {
        if (!supports_stage_operation(stage_backend, stage_operation, bit_width, block_bytes, value_representations,
                                      !size.single_block)) {
            add_stage_filter(validation::AvailabilityReason::NativeBatchUnsupported);
            continue;
        }
        const std::array modes{MeasurementMode::Kernel, MeasurementMode::Api};
        const std::size_t mode_count = options.register_api_mode ? 2U : 1U;
        for (std::size_t mode_index = 0; mode_index < mode_count; ++mode_index) {
            const auto policy_count = options.register_openmp && (!size.single_block || options.openmp_single) ? 2U : 1U;
            for (std::size_t policy_index = 0; policy_index < policy_count; ++policy_index) {
                const auto policy = policy_index == 0 ? validation::ExecutionPolicy::Sequential : validation::ExecutionPolicy::OpenMp;
                const auto thread_count = policy == validation::ExecutionPolicy::OpenMp ? options.openmp_thread_counts.size() : 1U;
                for (std::size_t thread_index = 0; thread_index < thread_count; ++thread_index) {
                    if (policy == validation::ExecutionPolicy::OpenMp &&
                        !supports_stage_operation(stage_backend, stage_operation, bit_width, block_bytes, value_representations,
                                                  !size.single_block, true)) {
                        add_stage_filter(validation::AvailabilityReason::ThreadSafetyUnsupported);
                        continue;
                    }
                    BenchmarkCase benchmark_case{&scalar_backend,
                                                 operation,
                                                 value_type,
                                                 sign_mode,
                                                 policy,
                                                 modes[mode_index],
                                                 options.distribution,
                                                 bit_width,
                                                 block_bytes,
                                                 size,
                                                 options.seed,
                                                 policy == validation::ExecutionPolicy::OpenMp
                                                     ? options.openmp_thread_counts[thread_index]
                                                     : 1U};
                    benchmark_case.stage_backend = &stage_backend;
                    benchmark_case.pipeline_strategy = staged_pipeline ? PipelineStrategy::Staged : PipelineStrategy::Fused;
                    benchmark_case.force_parallel = !options.automatic_openmp;
                    benchmark_case.min_bytes_per_thread = options.min_bytes_per_thread;
                    benchmark_case.explicit_sequential = options.explicit_sequential;
                    register_case<ValueT>(report, benchmark_case);
                }
            }
        }
    }
}

template <typename FloatT>
void register_mixed_pipeline_config(
    RegistryReport& report, const Options& options, const validation::BackendDescriptor& scalar_backend,
    const pernix::internal::dispatch_registry::StageBackendDescriptor& numeric_backend,
    const pernix::internal::dispatch_registry::StageBackendDescriptor& packing_backend,
    const validation::Operation operation, const validation::SignMode sign_mode, const u8 bit_width,
    const u32 block_bytes) {
    using namespace pernix::internal::dispatch_registry;
    const bool compression = operation == validation::Operation::Compress;
    const StageOperation float_operation = compression ? StageQuantization : StageDequantization;
    const StageOperation integer_operation = compression ? StagePacking : StageUnpacking;
    const u8 float_values = compression
                                ? static_cast<u8>((std::is_same_v<FloatT, float> ? StageFloat32 : StageFloat64) | StageSignedI32)
                                : static_cast<u8>((std::is_same_v<FloatT, float> ? StageFloat32 : StageFloat64) |
                                                  (sign_mode == validation::SignMode::Signed ? StageSignedI32 : StageRawU32));
    const u8 integer_values = compression ? static_cast<u8>(StageSignedI32 | StagePackedBytes)
                                          : static_cast<u8>(StageRawU32 | StagePackedBytes);
    if (!packing_backend.capabilities.common.compiled ||
        !stage_runtime_supported(packing_backend, pernix::internal::get_cached_cpu_features())) {
        const char* reason = packing_backend.capabilities.common.compiled ? "runtime-cpu-or-os-unavailable" : "stage-not-compiled";
        ++report.filtered[{std::string(numeric_backend.name) + "+" + std::string(packing_backend.name),
                           std::string(validation::operation_name(operation)), reason}];
        return;
    }
    for (const auto size : options.sizes) {
        const bool batch = !size.single_block;
        if (!supports_stage_operation(numeric_backend, float_operation, bit_width, block_bytes, float_values, batch) ||
            !supports_stage_operation(packing_backend, integer_operation, bit_width, block_bytes, integer_values, batch)) {
            ++report.filtered[{std::string(numeric_backend.name) + "+" + std::string(packing_backend.name),
                               std::string(validation::operation_name(operation)), "stage-capability-unsupported"}];
            continue;
        }
        const std::array modes{MeasurementMode::Kernel, MeasurementMode::Api};
        const std::size_t mode_count = options.register_api_mode ? 2U : 1U;
        for (std::size_t mode_index = 0; mode_index < mode_count; ++mode_index) {
            const auto policy_count = options.register_openmp && (!size.single_block || options.openmp_single) ? 2U : 1U;
            for (std::size_t policy_index = 0; policy_index < policy_count; ++policy_index) {
                const auto policy = policy_index == 0 ? validation::ExecutionPolicy::Sequential : validation::ExecutionPolicy::OpenMp;
                const auto thread_count = policy == validation::ExecutionPolicy::OpenMp ? options.openmp_thread_counts.size() : 1U;
                for (std::size_t thread_index = 0; thread_index < thread_count; ++thread_index) {
                    if (policy == validation::ExecutionPolicy::OpenMp &&
                        (!supports_stage_operation(numeric_backend, float_operation, bit_width, block_bytes, float_values, batch, true) ||
                         !supports_stage_operation(packing_backend, integer_operation, bit_width, block_bytes, integer_values, batch, true))) {
                        ++report.filtered[{std::string(numeric_backend.name) + "+" + std::string(packing_backend.name),
                                           std::string(validation::operation_name(operation)), "stage-thread-safety-unsupported"}];
                        continue;
                    }
                    BenchmarkCase benchmark_case{&scalar_backend, operation,
                                                 std::is_same_v<FloatT, float> ? validation::ValueType::Float32
                                                                               : validation::ValueType::Float64,
                                                 sign_mode, policy, modes[mode_index], options.distribution, bit_width,
                                                 block_bytes, size, options.seed,
                                                 policy == validation::ExecutionPolicy::OpenMp
                                                     ? options.openmp_thread_counts[thread_index]
                                                     : 1U};
                    benchmark_case.stage_backend = &numeric_backend;
                    benchmark_case.stage_backend_secondary = &packing_backend;
                    benchmark_case.pipeline_strategy = PipelineStrategy::Staged;
                    benchmark_case.force_parallel = !options.automatic_openmp;
                    benchmark_case.min_bytes_per_thread = options.min_bytes_per_thread;
                    benchmark_case.explicit_sequential = options.explicit_sequential;
                    register_case<FloatT>(report, benchmark_case);
                }
            }
        }
    }
}

template <typename FloatT>
void register_avx512f_pipeline_configs(
    RegistryReport& report, const Options& options, const validation::BackendDescriptor& scalar_backend,
    const pernix::internal::dispatch_registry::StageBackendDescriptor& numeric_backend,
    const u8 bit_width, const u32 block_bytes) {
    using namespace pernix::internal::dispatch_registry;
    for (const StageBackend packing_backend_id : {StageBackend::Scalar, StageBackend::X86Bmi2, StageBackend::X86Avx2,
                                                    StageBackend::X86Avx512VBMI}) {
        const auto* packing_backend = find_stage_backend(packing_backend_id);
        if (packing_backend == nullptr) continue;
        register_mixed_pipeline_config<FloatT>(report, options, scalar_backend, numeric_backend, *packing_backend,
                                               validation::Operation::Compress, validation::SignMode::NotApplicable,
                                               bit_width, block_bytes);
        for (const auto sign_mode : {validation::SignMode::Signed, validation::SignMode::Unsigned})
            register_mixed_pipeline_config<FloatT>(report, options, scalar_backend, numeric_backend, *packing_backend,
                                                   validation::Operation::Decompress, sign_mode, bit_width, block_bytes);
    }
}

template <typename FloatT>
void register_neon_pipeline_configs(
    RegistryReport& report, const Options& options, const validation::BackendDescriptor& scalar_backend,
    const pernix::internal::dispatch_registry::StageBackendDescriptor& neon_backend,
    const u8 bit_width, const u32 block_bytes) {
    using namespace pernix::internal::dispatch_registry;
    const auto* scalar_stages = find_stage_backend(StageBackend::Scalar);
    if (scalar_stages == nullptr) return;
    std::vector<std::pair<const StageBackendDescriptor*, const StageBackendDescriptor*>> combinations{
        std::pair{&neon_backend, &neon_backend},
        std::pair{&neon_backend, scalar_stages},
        std::pair{scalar_stages, &neon_backend},
    };
    for (const auto& [numeric_backend, integer_backend] : combinations) {
        register_mixed_pipeline_config<FloatT>(report, options, scalar_backend, *numeric_backend, *integer_backend,
                                               validation::Operation::Compress, validation::SignMode::NotApplicable,
                                               bit_width, block_bytes);
        for (const auto sign_mode : {validation::SignMode::Signed, validation::SignMode::Unsigned})
            register_mixed_pipeline_config<FloatT>(report, options, scalar_backend, *numeric_backend, *integer_backend,
                                                   validation::Operation::Decompress, sign_mode, bit_width, block_bytes);
    }
}

template <typename FloatT>
void register_sve_pipeline_configs(
    RegistryReport& report, const Options& options, const validation::BackendDescriptor& scalar_backend,
    const pernix::internal::dispatch_registry::StageBackendDescriptor& sve_backend,
    const u8 bit_width, const u32 block_bytes) {
    using namespace pernix::internal::dispatch_registry;
    const auto* scalar_stages = find_stage_backend(StageBackend::Scalar);
    const auto* neon_stages = find_stage_backend(StageBackend::Arm64Neon);
    if (scalar_stages == nullptr) return;
    std::vector<std::pair<const StageBackendDescriptor*, const StageBackendDescriptor*>> combinations{
        std::pair{&sve_backend, &sve_backend},
        std::pair{&sve_backend, scalar_stages},
        std::pair{scalar_stages, &sve_backend},
    };
    if (neon_stages != nullptr && neon_stages->capabilities.common.compiled) {
        combinations.emplace_back(&sve_backend, neon_stages);
        combinations.emplace_back(neon_stages, &sve_backend);
    }
    for (const auto& [numeric_backend, integer_backend] : combinations) {
        register_mixed_pipeline_config<FloatT>(report, options, scalar_backend, *numeric_backend, *integer_backend,
                                               validation::Operation::Compress, validation::SignMode::NotApplicable,
                                               bit_width, block_bytes);
        for (const auto sign_mode : {validation::SignMode::Signed, validation::SignMode::Unsigned})
            register_mixed_pipeline_config<FloatT>(report, options, scalar_backend, *numeric_backend, *integer_backend,
                                                   validation::Operation::Decompress, sign_mode, bit_width, block_bytes);
    }
}

template <typename FloatT>
void register_sve2_pipeline_configs(
    RegistryReport& report, const Options& options, const validation::BackendDescriptor& scalar_backend,
    const pernix::internal::dispatch_registry::StageBackendDescriptor& sve2_backend,
    const u8 bit_width, const u32 block_bytes) {
    using namespace pernix::internal::dispatch_registry;
    const auto* scalar_stages = find_stage_backend(StageBackend::Scalar);
    const auto* neon_stages = find_stage_backend(StageBackend::Arm64Neon);
    const auto* sve_stages = find_stage_backend(StageBackend::Arm64Sve);
    if (scalar_stages == nullptr) return;
    std::vector<std::pair<const StageBackendDescriptor*, const StageBackendDescriptor*>> combinations{
        std::pair{scalar_stages, &sve2_backend},
    };
    if (neon_stages != nullptr && neon_stages->capabilities.common.compiled)
        combinations.emplace_back(neon_stages, &sve2_backend);
    if (sve_stages != nullptr && sve_stages->capabilities.common.compiled)
        combinations.emplace_back(sve_stages, &sve2_backend);

    for (const auto& [numeric_backend, integer_backend] : combinations) {
        register_mixed_pipeline_config<FloatT>(report, options, scalar_backend, *numeric_backend, *integer_backend,
                                               validation::Operation::Compress, validation::SignMode::NotApplicable,
                                               bit_width, block_bytes);
        for (const auto sign_mode : {validation::SignMode::Signed, validation::SignMode::Unsigned})
            register_mixed_pipeline_config<FloatT>(report, options, scalar_backend, *numeric_backend, *integer_backend,
                                                   validation::Operation::Decompress, sign_mode, bit_width, block_bytes);
    }
}

inline void register_stage_benchmarks(RegistryReport& report, const Options& options) {
    using namespace pernix::internal::dispatch_registry;
    const auto* scalar_backend = validation::find_backend(pernix::Backend::Fallback);
    if (scalar_backend == nullptr) return;
    const auto features = pernix::internal::get_cached_cpu_features();
    const auto float_types = options.both_float_types
                                 ? std::array{validation::ValueType::Float32, validation::ValueType::Float64}
                                 : std::array{validation::ValueType::Float32, validation::ValueType::Float32};
    const std::size_t type_count = options.both_float_types ? 2U : 1U;

    for (const auto& fusion : registered_fusion_backends()) {
        const auto backend = fusion.backend;
        if (!fusion.capabilities.compiled) {
            report.not_compiled.emplace_back(std::string(fusion.name));
            continue;
        }
        if (!fusion_backend_available(backend)) {
            report.runtime_unavailable.emplace_back(std::string(fusion.name));
            continue;
        }
        for (const auto bits : options.bit_widths) {
            for (const auto block_bytes : options.block_sizes) {
                for (std::size_t type_index = 0; type_index < type_count; ++type_index) {
                    if (float_types[type_index] == validation::ValueType::Float32) {
                        register_fusion_pipeline_config<float>(report, options, *scalar_backend, fusion,
                            validation::Operation::Compress, validation::SignMode::NotApplicable, bits, block_bytes);
                        for (const auto sign_mode : {validation::SignMode::Signed, validation::SignMode::Unsigned})
                            register_fusion_pipeline_config<float>(report, options, *scalar_backend, fusion,
                                validation::Operation::Decompress, sign_mode, bits, block_bytes);
                    } else {
                        register_fusion_pipeline_config<double>(report, options, *scalar_backend, fusion,
                            validation::Operation::Compress, validation::SignMode::NotApplicable, bits, block_bytes);
                        for (const auto sign_mode : {validation::SignMode::Signed, validation::SignMode::Unsigned})
                            register_fusion_pipeline_config<double>(report, options, *scalar_backend, fusion,
                                validation::Operation::Decompress, sign_mode, bits, block_bytes);
                    }
                }
            }
        }
    }

    for (const auto& descriptor : validation::registered_stage_backends()) {
        if (descriptor.backend == StageBackend::Scalar) continue;
        if (!descriptor.capabilities.common.compiled) {
            report.not_compiled.emplace_back(std::string(descriptor.name) + "-stage");
            continue;
        }
        if (!stage_runtime_supported(descriptor, features)) {
            report.runtime_unavailable.emplace_back(std::string(descriptor.name) + "-stage");
            continue;
        }

        if (descriptor.backend == StageBackend::Arm64Neon) {
            for (const auto bits : options.bit_widths) {
                for (std::size_t type_index = 0; type_index < type_count; ++type_index) {
                    const auto value_type = float_types[type_index];
                    if (value_type == validation::ValueType::Float32) {
                        register_stage_operation_config<float>(report, options, *scalar_backend, descriptor,
                            validation::Operation::Quantize, value_type, validation::SignMode::NotApplicable,
                            StageQuantization, static_cast<u8>(StageFloat32 | StageSignedI32), bits, 64);
                        for (const auto sign_mode : {validation::SignMode::Signed, validation::SignMode::Unsigned})
                            register_stage_operation_config<float>(report, options, *scalar_backend, descriptor,
                                validation::Operation::Dequantize, value_type, sign_mode, StageDequantization,
                                static_cast<u8>(StageFloat32 | (sign_mode == validation::SignMode::Signed ? StageSignedI32 : StageRawU32)),
                                bits, 64);
                    } else {
                        register_stage_operation_config<double>(report, options, *scalar_backend, descriptor,
                            validation::Operation::Quantize, value_type, validation::SignMode::NotApplicable,
                            StageQuantization, static_cast<u8>(StageFloat64 | StageSignedI32), bits, 64);
                        for (const auto sign_mode : {validation::SignMode::Signed, validation::SignMode::Unsigned})
                            register_stage_operation_config<double>(report, options, *scalar_backend, descriptor,
                                validation::Operation::Dequantize, value_type, sign_mode, StageDequantization,
                                static_cast<u8>(StageFloat64 | (sign_mode == validation::SignMode::Signed ? StageSignedI32 : StageRawU32)),
                                bits, 64);
                    }
                }

                for (const auto block_bytes : options.block_sizes) {
                    for (const auto [value_type, value_representation] : {
                             std::pair{validation::ValueType::Signed32, static_cast<u8>(StageSignedI32 | StagePackedBytes)},
                             std::pair{validation::ValueType::Raw32, static_cast<u8>(StageRawU32 | StagePackedBytes)}}) {
                        if (value_type == validation::ValueType::Signed32)
                            register_stage_operation_config<pernix::detail::SignedQuantizedValue>(
                                report, options, *scalar_backend, descriptor, validation::Operation::Pack, value_type,
                                validation::SignMode::NotApplicable, StagePacking, value_representation, bits, block_bytes);
                        else
                            register_stage_operation_config<pernix::detail::RawPackedValue>(
                                report, options, *scalar_backend, descriptor, validation::Operation::Pack, value_type,
                                validation::SignMode::NotApplicable, StagePacking, value_representation, bits, block_bytes);
                    }
                    register_stage_operation_config<pernix::detail::RawPackedValue>(
                        report, options, *scalar_backend, descriptor, validation::Operation::Unpack,
                        validation::ValueType::Raw32, validation::SignMode::NotApplicable, StageUnpacking,
                        static_cast<u8>(StageRawU32 | StagePackedBytes), bits, block_bytes);

                    for (std::size_t type_index = 0; type_index < type_count; ++type_index) {
                        if (float_types[type_index] == validation::ValueType::Float32)
                            register_neon_pipeline_configs<float>(report, options, *scalar_backend, descriptor, bits, block_bytes);
                        else
                            register_neon_pipeline_configs<double>(report, options, *scalar_backend, descriptor, bits, block_bytes);
                    }
                }
            }
            continue;
        }

        if (descriptor.backend == StageBackend::Arm64Sve) {
            for (const auto bits : options.bit_widths) {
                for (std::size_t type_index = 0; type_index < type_count; ++type_index) {
                    const auto value_type = float_types[type_index];
                    if (value_type == validation::ValueType::Float32) {
                        register_stage_operation_config<float>(report, options, *scalar_backend, descriptor,
                            validation::Operation::Quantize, value_type, validation::SignMode::NotApplicable,
                            StageQuantization, static_cast<u8>(StageFloat32 | StageSignedI32), bits, 64);
                        for (const auto sign_mode : {validation::SignMode::Signed, validation::SignMode::Unsigned})
                            register_stage_operation_config<float>(report, options, *scalar_backend, descriptor,
                                validation::Operation::Dequantize, value_type, sign_mode, StageDequantization,
                                static_cast<u8>(StageFloat32 | (sign_mode == validation::SignMode::Signed ? StageSignedI32 : StageRawU32)),
                                bits, 64);
                    } else {
                        register_stage_operation_config<double>(report, options, *scalar_backend, descriptor,
                            validation::Operation::Quantize, value_type, validation::SignMode::NotApplicable,
                            StageQuantization, static_cast<u8>(StageFloat64 | StageSignedI32), bits, 64);
                        for (const auto sign_mode : {validation::SignMode::Signed, validation::SignMode::Unsigned})
                            register_stage_operation_config<double>(report, options, *scalar_backend, descriptor,
                                validation::Operation::Dequantize, value_type, sign_mode, StageDequantization,
                                static_cast<u8>(StageFloat64 | (sign_mode == validation::SignMode::Signed ? StageSignedI32 : StageRawU32)),
                                bits, 64);
                    }
                }

                for (const auto block_bytes : options.block_sizes) {
                    for (const auto [value_type, value_representation] : {
                             std::pair{validation::ValueType::Signed32, static_cast<u8>(StageSignedI32 | StagePackedBytes)},
                             std::pair{validation::ValueType::Raw32, static_cast<u8>(StageRawU32 | StagePackedBytes)}}) {
                        if (value_type == validation::ValueType::Signed32)
                            register_stage_operation_config<pernix::detail::SignedQuantizedValue>(
                                report, options, *scalar_backend, descriptor, validation::Operation::Pack, value_type,
                                validation::SignMode::NotApplicable, StagePacking, value_representation, bits, block_bytes);
                        else
                            register_stage_operation_config<pernix::detail::RawPackedValue>(
                                report, options, *scalar_backend, descriptor, validation::Operation::Pack, value_type,
                                validation::SignMode::NotApplicable, StagePacking, value_representation, bits, block_bytes);
                    }
                    register_stage_operation_config<pernix::detail::RawPackedValue>(
                        report, options, *scalar_backend, descriptor, validation::Operation::Unpack,
                        validation::ValueType::Raw32, validation::SignMode::NotApplicable, StageUnpacking,
                        static_cast<u8>(StageRawU32 | StagePackedBytes), bits, block_bytes);

                    for (std::size_t type_index = 0; type_index < type_count; ++type_index) {
                        if (float_types[type_index] == validation::ValueType::Float32)
                            register_sve_pipeline_configs<float>(report, options, *scalar_backend, descriptor, bits, block_bytes);
                        else
                            register_sve_pipeline_configs<double>(report, options, *scalar_backend, descriptor, bits, block_bytes);
                    }
                }
            }
            continue;
        }

        if (descriptor.backend == StageBackend::Arm64Sve2) {
            for (const auto bits : options.bit_widths) {
                for (const auto block_bytes : options.block_sizes) {
                    for (const auto [value_type, value_representation] : {
                             std::pair{validation::ValueType::Signed32, static_cast<u8>(StageSignedI32 | StagePackedBytes)},
                             std::pair{validation::ValueType::Raw32, static_cast<u8>(StageRawU32 | StagePackedBytes)}}) {
                        if (value_type == validation::ValueType::Signed32) {
                            register_stage_operation_config<pernix::detail::SignedQuantizedValue>(
                                report, options, *scalar_backend, descriptor, validation::Operation::Pack, value_type,
                                validation::SignMode::NotApplicable, StagePacking, value_representation, bits, block_bytes);
                        } else {
                            register_stage_operation_config<pernix::detail::RawPackedValue>(
                                report, options, *scalar_backend, descriptor, validation::Operation::Pack, value_type,
                                validation::SignMode::NotApplicable, StagePacking, value_representation, bits, block_bytes);
                        }
                    }
                    register_stage_operation_config<pernix::detail::RawPackedValue>(
                        report, options, *scalar_backend, descriptor, validation::Operation::Unpack,
                        validation::ValueType::Raw32, validation::SignMode::NotApplicable, StageUnpacking,
                        static_cast<u8>(StageRawU32 | StagePackedBytes), bits, block_bytes);

                    for (std::size_t type_index = 0; type_index < type_count; ++type_index) {
                        if (float_types[type_index] == validation::ValueType::Float32)
                            register_sve2_pipeline_configs<float>(report, options, *scalar_backend, descriptor, bits, block_bytes);
                        else
                            register_sve2_pipeline_configs<double>(report, options, *scalar_backend, descriptor, bits, block_bytes);
                    }
                }
            }
            continue;
        }

        if (descriptor.backend == StageBackend::X86Avx512F) {
            for (const auto bits : options.bit_widths) {
                for (std::size_t type_index = 0; type_index < type_count; ++type_index) {
                    const auto value_type = float_types[type_index];
                    if (value_type == validation::ValueType::Float32) {
                        register_stage_operation_config<float>(report, options, *scalar_backend, descriptor,
                            validation::Operation::Quantize, value_type, validation::SignMode::NotApplicable,
                            StageQuantization, static_cast<u8>(StageFloat32 | StageSignedI32), bits, 64);
                        for (const auto sign_mode : {validation::SignMode::Signed, validation::SignMode::Unsigned})
                            register_stage_operation_config<float>(report, options, *scalar_backend, descriptor,
                                validation::Operation::Dequantize, value_type, sign_mode, StageDequantization,
                                static_cast<u8>(StageFloat32 | (sign_mode == validation::SignMode::Signed ? StageSignedI32 : StageRawU32)),
                                bits, 64);
                    } else {
                        register_stage_operation_config<double>(report, options, *scalar_backend, descriptor,
                            validation::Operation::Quantize, value_type, validation::SignMode::NotApplicable,
                            StageQuantization, static_cast<u8>(StageFloat64 | StageSignedI32), bits, 64);
                        for (const auto sign_mode : {validation::SignMode::Signed, validation::SignMode::Unsigned})
                            register_stage_operation_config<double>(report, options, *scalar_backend, descriptor,
                                validation::Operation::Dequantize, value_type, sign_mode, StageDequantization,
                                static_cast<u8>(StageFloat64 | (sign_mode == validation::SignMode::Signed ? StageSignedI32 : StageRawU32)),
                                bits, 64);
                    }
                }
                for (const auto block_bytes : options.block_sizes) {
                    for (std::size_t type_index = 0; type_index < type_count; ++type_index) {
                        if (float_types[type_index] == validation::ValueType::Float32)
                            register_avx512f_pipeline_configs<float>(report, options, *scalar_backend, descriptor, bits, block_bytes);
                        else
                            register_avx512f_pipeline_configs<double>(report, options, *scalar_backend, descriptor, bits, block_bytes);
                    }
                }
            }
            continue;
        }

        if (descriptor.backend == StageBackend::X86Avx2) {
            for (const auto bits : options.bit_widths) {
                for (std::size_t type_index = 0; type_index < type_count; ++type_index) {
                    const auto value_type = float_types[type_index];
                    if (value_type == validation::ValueType::Float32) {
                        register_stage_operation_config<float>(report, options, *scalar_backend, descriptor,
                            validation::Operation::Quantize, value_type, validation::SignMode::NotApplicable,
                            StageQuantization, static_cast<u8>(StageFloat32 | StageSignedI32), bits, 64);
                        for (const auto sign_mode : {validation::SignMode::Signed, validation::SignMode::Unsigned})
                            register_stage_operation_config<float>(report, options, *scalar_backend, descriptor,
                                validation::Operation::Dequantize, value_type, sign_mode, StageDequantization,
                                static_cast<u8>(StageFloat32 | (sign_mode == validation::SignMode::Signed ? StageSignedI32 : StageRawU32)),
                                bits, 64);
                    } else {
                        register_stage_operation_config<double>(report, options, *scalar_backend, descriptor,
                            validation::Operation::Quantize, value_type, validation::SignMode::NotApplicable,
                            StageQuantization, static_cast<u8>(StageFloat64 | StageSignedI32), bits, 64);
                        for (const auto sign_mode : {validation::SignMode::Signed, validation::SignMode::Unsigned})
                            register_stage_operation_config<double>(report, options, *scalar_backend, descriptor,
                                validation::Operation::Dequantize, value_type, sign_mode, StageDequantization,
                                static_cast<u8>(StageFloat64 | (sign_mode == validation::SignMode::Signed ? StageSignedI32 : StageRawU32)),
                                bits, 64);
                    }
                }
                for (const auto block_bytes : options.block_sizes) {
                    for (const auto [value_type, value_representation] : {
                             std::pair{validation::ValueType::Signed32, static_cast<u8>(StageSignedI32 | StagePackedBytes)},
                             std::pair{validation::ValueType::Raw32,    static_cast<u8>(StageRawU32 | StagePackedBytes)   }
                    }) {
                        if (value_type == validation::ValueType::Signed32) {
                            register_stage_operation_config<pernix::detail::SignedQuantizedValue>(
                                report, options, *scalar_backend, descriptor, validation::Operation::Pack, value_type,
                                validation::SignMode::NotApplicable, StagePacking, value_representation, bits, block_bytes);
                        } else {
                            register_stage_operation_config<pernix::detail::RawPackedValue>(
                                report, options, *scalar_backend, descriptor, validation::Operation::Pack, value_type,
                                validation::SignMode::NotApplicable, StagePacking, value_representation, bits, block_bytes);
                        }
                    }
                    register_stage_operation_config<pernix::detail::RawPackedValue>(
                        report, options, *scalar_backend, descriptor, validation::Operation::Unpack, validation::ValueType::Raw32,
                        validation::SignMode::NotApplicable, StageUnpacking, static_cast<u8>(StageRawU32 | StagePackedBytes), bits,
                        block_bytes);

                    for (std::size_t type_index = 0; type_index < type_count; ++type_index) {
                        const auto value_type = float_types[type_index];
                        if (value_type == validation::ValueType::Float32) {
                            register_mixed_pipeline_config<float>(report, options, *scalar_backend, descriptor, descriptor,
                                                                       validation::Operation::Compress, validation::SignMode::NotApplicable,
                                                                       bits, block_bytes);
                            for (const auto sign_mode : {validation::SignMode::Signed, validation::SignMode::Unsigned})
                                register_mixed_pipeline_config<float>(report, options, *scalar_backend, descriptor, descriptor,
                                                                           validation::Operation::Decompress, sign_mode, bits, block_bytes);
                            register_mixed_pipeline_config<float>(report, options, *scalar_backend, descriptor,
                                *find_stage_backend(StageBackend::Scalar), validation::Operation::Compress,
                                validation::SignMode::NotApplicable, bits, block_bytes);
                            register_mixed_pipeline_config<float>(report, options, *scalar_backend, descriptor,
                                *find_stage_backend(StageBackend::X86Bmi2), validation::Operation::Compress,
                                validation::SignMode::NotApplicable, bits, block_bytes);
                            register_mixed_pipeline_config<float>(report, options, *scalar_backend, descriptor,
                                *find_stage_backend(StageBackend::X86Avx512VBMI), validation::Operation::Compress,
                                validation::SignMode::NotApplicable, bits, block_bytes);
                            for (const auto sign_mode : {validation::SignMode::Signed, validation::SignMode::Unsigned}) {
                                register_mixed_pipeline_config<float>(report, options, *scalar_backend, descriptor,
                                    *find_stage_backend(StageBackend::Scalar), validation::Operation::Decompress,
                                    sign_mode, bits, block_bytes);
                                register_mixed_pipeline_config<float>(report, options, *scalar_backend, descriptor,
                                    *find_stage_backend(StageBackend::X86Bmi2), validation::Operation::Decompress,
                                    sign_mode, bits, block_bytes);
                                register_mixed_pipeline_config<float>(report, options, *scalar_backend, descriptor,
                                    *find_stage_backend(StageBackend::X86Avx512VBMI), validation::Operation::Decompress,
                                    sign_mode, bits, block_bytes);
                            }
                        } else {
                            register_mixed_pipeline_config<double>(report, options, *scalar_backend, descriptor, descriptor,
                                                                        validation::Operation::Compress,
                                                                        validation::SignMode::NotApplicable, bits, block_bytes);
                            for (const auto sign_mode : {validation::SignMode::Signed, validation::SignMode::Unsigned})
                                register_mixed_pipeline_config<double>(report, options, *scalar_backend, descriptor, descriptor,
                                                                            validation::Operation::Decompress, sign_mode, bits,
                                                                            block_bytes);
                            register_mixed_pipeline_config<double>(
                                report, options, *scalar_backend, descriptor, *find_stage_backend(StageBackend::Scalar),
                                validation::Operation::Compress, validation::SignMode::NotApplicable, bits, block_bytes);
                            register_mixed_pipeline_config<double>(report, options, *scalar_backend, descriptor,
                                *find_stage_backend(StageBackend::X86Bmi2), validation::Operation::Compress,
                                validation::SignMode::NotApplicable, bits, block_bytes);
                            register_mixed_pipeline_config<double>(report, options, *scalar_backend, descriptor,
                                *find_stage_backend(StageBackend::X86Avx512VBMI), validation::Operation::Compress,
                                validation::SignMode::NotApplicable, bits, block_bytes);
                            for (const auto sign_mode : {validation::SignMode::Signed, validation::SignMode::Unsigned}) {
                                register_mixed_pipeline_config<double>(report, options, *scalar_backend, descriptor,
                                    *find_stage_backend(StageBackend::Scalar), validation::Operation::Decompress,
                                    sign_mode, bits, block_bytes);
                                register_mixed_pipeline_config<double>(report, options, *scalar_backend, descriptor,
                                    *find_stage_backend(StageBackend::X86Bmi2), validation::Operation::Decompress,
                                    sign_mode, bits, block_bytes);
                                register_mixed_pipeline_config<double>(report, options, *scalar_backend, descriptor,
                                    *find_stage_backend(StageBackend::X86Avx512VBMI), validation::Operation::Decompress,
                                    sign_mode, bits, block_bytes);
                            }
                        }
                    }
                }
            }
            continue;
        }

        for (const auto bits : options.bit_widths) {
            for (const auto block_bytes : options.block_sizes) {
                for (const auto [value_type, value_representation] :
                     {std::pair{validation::ValueType::Signed32, static_cast<u8>(StageSignedI32 | StagePackedBytes)},
                      std::pair{validation::ValueType::Raw32, static_cast<u8>(StageRawU32 | StagePackedBytes)}}) {
                    if (value_type == validation::ValueType::Signed32) {
                        register_stage_operation_config<pernix::detail::SignedQuantizedValue>(
                            report, options, *scalar_backend, descriptor, validation::Operation::Pack, value_type,
                            validation::SignMode::NotApplicable, StagePacking, value_representation, bits, block_bytes);
                    } else {
                        register_stage_operation_config<pernix::detail::RawPackedValue>(
                            report, options, *scalar_backend, descriptor, validation::Operation::Pack, value_type,
                            validation::SignMode::NotApplicable, StagePacking, value_representation, bits, block_bytes);
                    }
                }
                register_stage_operation_config<pernix::detail::RawPackedValue>(
                    report, options, *scalar_backend, descriptor, validation::Operation::Unpack, validation::ValueType::Raw32,
                    validation::SignMode::NotApplicable, StageUnpacking,
                    static_cast<u8>(StageRawU32 | StagePackedBytes), bits, block_bytes);

                for (std::size_t type_index = 0; type_index < type_count; ++type_index) {
                    const auto value_type = float_types[type_index];
                    if (value_type == validation::ValueType::Float32) {
                        register_stage_operation_config<float>(
                            report, options, *scalar_backend, descriptor, validation::Operation::Compress, value_type,
                            validation::SignMode::NotApplicable, StagePacking,
                            static_cast<u8>(StageSignedI32 | StagePackedBytes), bits, block_bytes, true);
                        for (const auto sign_mode : {validation::SignMode::Signed, validation::SignMode::Unsigned}) {
                            register_stage_operation_config<float>(
                                report, options, *scalar_backend, descriptor, validation::Operation::Decompress, value_type,
                                sign_mode, StageUnpacking, static_cast<u8>(StageRawU32 | StagePackedBytes), bits, block_bytes, true);
                        }
                    } else {
                        register_stage_operation_config<double>(
                            report, options, *scalar_backend, descriptor, validation::Operation::Compress, value_type,
                            validation::SignMode::NotApplicable, StagePacking,
                            static_cast<u8>(StageSignedI32 | StagePackedBytes), bits, block_bytes, true);
                        for (const auto sign_mode : {validation::SignMode::Signed, validation::SignMode::Unsigned}) {
                            register_stage_operation_config<double>(
                                report, options, *scalar_backend, descriptor, validation::Operation::Decompress, value_type,
                                sign_mode, StageUnpacking, static_cast<u8>(StageRawU32 | StagePackedBytes), bits, block_bytes, true);
                        }
                    }
                }
            }
        }
    }
}

inline RegistryReport register_benchmarks(const Options& options) {
    RegistryReport report;
    const auto features          = pernix::internal::get_cached_cpu_features();
    const auto backends          = validation::registered_backends();
    const auto float_types       = options.both_float_types ? std::array{validation::ValueType::Float32, validation::ValueType::Float64}
                                                            : std::array{validation::ValueType::Float32, validation::ValueType::Float32};
    const std::size_t type_count = options.both_float_types ? 2U : 1U;

    for (const auto& descriptor : backends) {
        const auto runtime_reason = validation::availability_reason(descriptor, features);
        if (runtime_reason != validation::AvailabilityReason::Available) {
            report.runtime_unavailable.emplace_back(descriptor.name);
            continue;
        }
        for (const auto operation : validation::kOperations) {
            if (!operation_has_adapter(descriptor, operation)) {
                const auto reason = validation::supports_operation(descriptor, operation)
                                        ? validation::AvailabilityReason::BenchmarkAdapterUnsupported
                                        : validation::AvailabilityReason::OperationUnsupported;
                add_filtered(report, descriptor, operation, reason);
                continue;
            }
            if (operation == validation::Operation::Compress) {
                for (std::size_t type_index = 0; type_index < type_count; ++type_index) {
                    const auto value_type = float_types[type_index];
                    for (const auto bits : options.bit_widths) {
                        for (const auto block_bytes : options.block_sizes) {
                            const auto reason = validation::configuration_reason(descriptor, operation, bits, block_bytes, value_type,
                                                                                 validation::SignMode::NotApplicable);
                            if (reason != validation::AvailabilityReason::Available) {
                                add_filtered(report, descriptor, operation, reason);
                                continue;
                            }
                            for (const auto size : options.sizes) {
                                const auto size_reason =
                                    validation::configuration_reason(descriptor, operation, bits, block_bytes, value_type,
                                                                     validation::SignMode::NotApplicable, !size.single_block);
                                if (size_reason != validation::AvailabilityReason::Available) {
                                    add_filtered(report, descriptor, operation, size_reason);
                                    continue;
                                }
                                const std::array modes{MeasurementMode::Kernel, MeasurementMode::Api};
                                const std::size_t mode_count = options.register_api_mode ? 2U : 1U;
                                for (std::size_t mode_index = 0; mode_index < mode_count; ++mode_index) {
                                    const auto policy_count = options.register_openmp && (!size.single_block || options.openmp_single) ? 2U : 1U;
                                    for (std::size_t policy_index = 0; policy_index < policy_count; ++policy_index) {
                                        const auto policy = policy_index == 0 ? validation::ExecutionPolicy::Sequential
                                                                              : validation::ExecutionPolicy::OpenMp;
                                        const auto thread_count =
                                            policy == validation::ExecutionPolicy::OpenMp ? options.openmp_thread_counts.size() : 1U;
                                        for (std::size_t thread_index = 0; thread_index < thread_count; ++thread_index) {
                                            BenchmarkCase benchmark_case{&descriptor,
                                                                         operation,
                                                                         value_type,
                                                                         validation::SignMode::NotApplicable,
                                                                         policy,
                                                                         modes[mode_index],
                                                                         options.distribution,
                                                                         bits,
                                                                         block_bytes,
                                                                         size,
                                                                         options.seed,
                                                                         policy == validation::ExecutionPolicy::OpenMp
                                                                             ? options.openmp_thread_counts[thread_index]
                                                                             : 1U};
                                            benchmark_case.force_parallel = !options.automatic_openmp;
                                            benchmark_case.min_bytes_per_thread = options.min_bytes_per_thread;
                                            benchmark_case.explicit_sequential = options.explicit_sequential;
                                            if (policy == validation::ExecutionPolicy::OpenMp &&
                                                validation::configuration_reason(descriptor, operation, bits, block_bytes, value_type,
                                                                                 validation::SignMode::NotApplicable, true,
                                                                                 true) != validation::AvailabilityReason::Available) {
                                                add_filtered(report, descriptor, operation,
                                                             validation::AvailabilityReason::ThreadSafetyUnsupported);
                                                continue;
                                            }
                                            if (value_type == validation::ValueType::Float32) {
                                                register_codec_case<float>(report, benchmark_case);
                                            } else {
                                                register_codec_case<double>(report, benchmark_case);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            } else if (operation == validation::Operation::Decompress) {
                for (std::size_t type_index = 0; type_index < type_count; ++type_index) {
                    const auto value_type = float_types[type_index];
                    for (const auto bits : options.bit_widths) {
                        for (const auto block_bytes : options.block_sizes) {
                            for (const auto sign_mode : {validation::SignMode::Signed, validation::SignMode::Unsigned}) {
                                const auto reason =
                                    validation::configuration_reason(descriptor, operation, bits, block_bytes, value_type, sign_mode);
                                if (reason != validation::AvailabilityReason::Available) {
                                    add_filtered(report, descriptor, operation, reason);
                                    continue;
                                }
                                for (const auto size : options.sizes) {
                                    const auto size_reason = validation::configuration_reason(descriptor, operation, bits, block_bytes,
                                                                                              value_type, sign_mode, !size.single_block);
                                    if (size_reason != validation::AvailabilityReason::Available) {
                                        add_filtered(report, descriptor, operation, size_reason);
                                        continue;
                                    }
                                    const std::array modes{MeasurementMode::Kernel, MeasurementMode::Api};
                                    const std::size_t mode_count = options.register_api_mode ? 2U : 1U;
                                    for (std::size_t mode_index = 0; mode_index < mode_count; ++mode_index) {
                                        const auto policy_count = options.register_openmp && (!size.single_block || options.openmp_single) ? 2U : 1U;
                                        for (std::size_t policy_index = 0; policy_index < policy_count; ++policy_index) {
                                            const auto policy = policy_index == 0 ? validation::ExecutionPolicy::Sequential
                                                                                  : validation::ExecutionPolicy::OpenMp;
                                            const auto thread_count =
                                                policy == validation::ExecutionPolicy::OpenMp ? options.openmp_thread_counts.size() : 1U;
                                            for (std::size_t thread_index = 0; thread_index < thread_count; ++thread_index) {
                                                BenchmarkCase benchmark_case{&descriptor,
                                                                             operation,
                                                                             value_type,
                                                                             sign_mode,
                                                                             policy,
                                                                             modes[mode_index],
                                                                             options.distribution,
                                                                             bits,
                                                                             block_bytes,
                                                                             size,
                                                                             options.seed,
                                                                             policy == validation::ExecutionPolicy::OpenMp
                                                                                 ? options.openmp_thread_counts[thread_index]
                                                                                 : 1U};
                                                benchmark_case.force_parallel = !options.automatic_openmp;
                                                benchmark_case.min_bytes_per_thread = options.min_bytes_per_thread;
                                                benchmark_case.explicit_sequential = options.explicit_sequential;
                                                if (policy == validation::ExecutionPolicy::OpenMp &&
                                                    validation::configuration_reason(descriptor, operation, bits, block_bytes, value_type,
                                                                                     sign_mode, true,
                                                                                     true) != validation::AvailabilityReason::Available) {
                                                    add_filtered(report, descriptor, operation,
                                                                 validation::AvailabilityReason::ThreadSafetyUnsupported);
                                                    continue;
                                                }
                                                if (value_type == validation::ValueType::Float32) {
                                                    register_codec_case<float>(report, benchmark_case);
                                                } else {
                                                    register_codec_case<double>(report, benchmark_case);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            } else if (operation == validation::Operation::Quantize) {
                for (std::size_t type_index = 0; type_index < type_count; ++type_index) {
                    const auto value_type = float_types[type_index];
                    for (const auto bits : options.bit_widths) {
                        if (value_type == validation::ValueType::Float32) {
                            register_operation_config<float>(report, options, descriptor, operation, value_type,
                                                             validation::SignMode::NotApplicable, bits, 64);
                        } else {
                            register_operation_config<double>(report, options, descriptor, operation, value_type,
                                                              validation::SignMode::NotApplicable, bits, 64);
                        }
                    }
                }
            } else if (operation == validation::Operation::Dequantize) {
                for (std::size_t type_index = 0; type_index < type_count; ++type_index) {
                    const auto value_type = float_types[type_index];
                    for (const auto bits : options.bit_widths) {
                        for (const auto sign_mode : {validation::SignMode::Signed, validation::SignMode::Unsigned}) {
                            if (value_type == validation::ValueType::Float32) {
                                register_operation_config<float>(report, options, descriptor, operation, value_type, sign_mode, bits, 64);
                            } else {
                                register_operation_config<double>(report, options, descriptor, operation, value_type, sign_mode, bits, 64);
                            }
                        }
                    }
                }
            } else if (operation == validation::Operation::Pack) {
                for (const auto [value_type, value_tag] :
                     {std::pair{validation::ValueType::Signed32, 0}, std::pair{validation::ValueType::Raw32, 1}}) {
                    for (const auto bits : options.bit_widths) {
                        for (const auto block_bytes : options.block_sizes) {
                            if (value_tag == 0) {
                                register_operation_config<pernix::detail::SignedQuantizedValue>(
                                    report, options, descriptor, operation, value_type, validation::SignMode::NotApplicable, bits,
                                    block_bytes);
                            } else {
                                register_operation_config<pernix::detail::RawPackedValue>(
                                    report, options, descriptor, operation, value_type, validation::SignMode::NotApplicable, bits,
                                    block_bytes);
                            }
                        }
                    }
                }
            } else if (operation == validation::Operation::Unpack) {
                for (const auto bits : options.bit_widths) {
                    for (const auto block_bytes : options.block_sizes) {
                        register_operation_config<pernix::detail::RawPackedValue>(
                            report, options, descriptor, operation, validation::ValueType::Raw32,
                            validation::SignMode::NotApplicable, bits, block_bytes);
                    }
                }
            }
        }
    }

    register_stage_benchmarks(report, options);
    report.registered += register_runtime_dispatch_benchmarks(options);
#if defined(PERNIX_BENCHMARK_CUDA)
    // CUDA cases allocate device buffers and run a correctness preflight at
    // registration time. Keep that work opt-in so ordinary CPU benchmark suites
    // remain CPU-only; a filter containing "cuda" explicitly selects the device suite.
    if (benchmark::GetBenchmarkFilter().find("cuda") != std::string::npos)
        report.registered += register_cuda_benchmarks(options);
#endif

    for (const auto operation :
         {validation::Operation::Quantize, validation::Operation::Dequantize, validation::Operation::Pack, validation::Operation::Unpack}) {
        bool implemented = false;
        for (const auto& descriptor : backends) {
            implemented = implemented || operation_has_adapter(descriptor, operation);
        }
        if (!implemented) {
            report.operations_unavailable.emplace_back(validation::operation_name(operation));
        }
    }
    for (const auto backend : {pernix::Backend::FallbackStdpar, pernix::Backend::X86Avx512Vbmi, pernix::Backend::X86Bmi2,
                               pernix::Backend::X86Avx2, pernix::Backend::Arm64Neon, pernix::Backend::Arm64Sve}) {
        if (validation::backend_availability(backend, features) == validation::AvailabilityReason::NotCompiled) {
            switch (backend) {
                case pernix::Backend::FallbackStdpar:
                    report.not_compiled.emplace_back("fallback-stdpar");
                    break;
                case pernix::Backend::X86Avx512Vbmi:
                    report.not_compiled.emplace_back("x86-avx512-vbmi");
                    break;
                case pernix::Backend::X86Bmi2:
                    report.not_compiled.emplace_back("x86-bmi2");
                    break;
                case pernix::Backend::X86Avx2:
                    report.not_compiled.emplace_back("x86-avx2");
                    break;
                case pernix::Backend::Arm64Neon:
                    report.not_compiled.emplace_back("arm64-neon");
                    break;
                case pernix::Backend::Arm64Sve:
                    report.not_compiled.emplace_back("arm64-sve2");
                    break;
                default:
                    break;
            }
        }
    }
    report.print_diagnostics();
    return report;
}
}  // namespace pernix::benchmarks

#endif  // PERNIX_BENCHMARKS_COMMON_REGISTRATION_HPP
