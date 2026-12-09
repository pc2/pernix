#ifndef PERNIX_BENCHMARKS_COMMON_REGISTRATION_HPP
#define PERNIX_BENCHMARKS_COMMON_REGISTRATION_HPP

#include <array>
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
#include "../operations/decompress.hpp"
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

inline void add_filtered(RegistryReport& report, const validation::BackendDescriptor& descriptor, const validation::Operation operation,
                         const validation::AvailabilityReason reason) {
    ++report.filtered[{std::string(descriptor.name), std::string(validation::operation_name(operation)),
                       std::string(validation::availability_reason_name(reason))}];
}

inline bool operation_has_adapter(const validation::BackendDescriptor& descriptor, const validation::Operation operation) {
    return operation == validation::Operation::Compress || operation == validation::Operation::Decompress
               ? validation::supports_operation(descriptor, operation)
               : false;
}

template <typename FloatT>
bool selector_available(const BenchmarkCase& benchmark_case) {
    const auto& descriptor = *benchmark_case.backend;
    if (benchmark_case.operation == validation::Operation::Compress) {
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
    const bool sign_values = benchmark_case.sign_mode == validation::SignMode::Signed;
    if constexpr (std::is_same_v<FloatT, float>) {
        if (!descriptor.decompress_block_f32(benchmark_case.bit_width, benchmark_case.block_bytes, sign_values))
            return false;
        return benchmark_case.size.single_block ||
               static_cast<bool>(descriptor.decompress_blocks_f32(benchmark_case.bit_width, benchmark_case.block_bytes, sign_values));
    } else {
        if (!descriptor.decompress_block_f64(benchmark_case.bit_width, benchmark_case.block_bytes, sign_values))
            return false;
        return benchmark_case.size.single_block ||
               static_cast<bool>(descriptor.decompress_blocks_f64(benchmark_case.bit_width, benchmark_case.block_bytes, sign_values));
    }
}

template <typename FloatT>
void register_case(RegistryReport& report, const BenchmarkCase& benchmark_case) {
    if (!case_workload<FloatT>(benchmark_case) || !selector_available<FloatT>(benchmark_case)) {
        add_filtered(report, *benchmark_case.backend, benchmark_case.operation,
                     validation::AvailabilityReason::OperationConfigurationUnsupported);
        return;
    }
    const auto name  = benchmark_name(benchmark_case);
    auto* registered = benchmark::RegisterBenchmark(name.c_str(), [benchmark_case](benchmark::State& state) {
        if (benchmark_case.operation == validation::Operation::Compress) {
            run_compress<FloatT>(state, benchmark_case);
        } else {
            run_decompress<FloatT>(state, benchmark_case);
        }
    });
    registered->UseRealTime()->Unit(benchmark::kNanosecond);
    ++report.registered;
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
                                    const auto policy_count = options.register_openmp && !size.single_block ? 2U : 1U;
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
                                            if (policy == validation::ExecutionPolicy::OpenMp &&
                                                validation::configuration_reason(descriptor, operation, bits, block_bytes, value_type,
                                                                                 validation::SignMode::NotApplicable, true,
                                                                                 true) != validation::AvailabilityReason::Available) {
                                                add_filtered(report, descriptor, operation,
                                                             validation::AvailabilityReason::ThreadSafetyUnsupported);
                                                continue;
                                            }
                                            if (value_type == validation::ValueType::Float32) {
                                                register_case<float>(report, benchmark_case);
                                            } else {
                                                register_case<double>(report, benchmark_case);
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
                                        const auto policy_count = options.register_openmp && !size.single_block ? 2U : 1U;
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
                                                if (policy == validation::ExecutionPolicy::OpenMp &&
                                                    validation::configuration_reason(descriptor, operation, bits, block_bytes, value_type,
                                                                                     sign_mode, true,
                                                                                     true) != validation::AvailabilityReason::Available) {
                                                    add_filtered(report, descriptor, operation,
                                                                 validation::AvailabilityReason::ThreadSafetyUnsupported);
                                                    continue;
                                                }
                                                if (value_type == validation::ValueType::Float32) {
                                                    register_case<float>(report, benchmark_case);
                                                } else {
                                                    register_case<double>(report, benchmark_case);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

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
