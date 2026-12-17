#ifndef PERNIX_BENCHMARKS_OPERATIONS_RUNTIME_PIPELINE_HPP
#define PERNIX_BENCHMARKS_OPERATIONS_RUNTIME_PIPELINE_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

#include <benchmark/benchmark.h>
#include <validation/datasets.hpp>
#include <validation/oracle.hpp>

#include <pernix/pernix.hpp>

#include "../common/benchmark_case.hpp"
#include "../common/buffers.hpp"
#include "../common/metrics.hpp"

namespace pernix::benchmarks {
inline pernix::RuntimePipelineRequest runtime_pipeline_request(const BenchmarkCase& benchmark_case) noexcept {
    pernix::RuntimePipelineRequest request{benchmark_case.bit_width, benchmark_case.block_bytes};
    if (benchmark_case.runtime_selection == RuntimeSelection::Automatic) {
        request.strategy = pernix::PipelineStrategy::Automatic;
        return request;
    }
    if (benchmark_case.stage_backend == nullptr || benchmark_case.stage_backend_secondary == nullptr) {
        request.strategy = static_cast<pernix::PipelineStrategy>(0xFFU);
        return request;
    }
    request.numerical_backend = benchmark_case.stage_backend->backend;
    request.integer_backend = benchmark_case.stage_backend_secondary->backend;
    request.strategy = benchmark_case.pipeline_strategy == PipelineStrategy::RegisterFused
                           ? pernix::PipelineStrategy::Fused
                           : pernix::PipelineStrategy::Staged;
    return request;
}

template <typename FloatT>
void run_runtime_pipeline(benchmark::State& state, const BenchmarkCase& benchmark_case) {
    static_assert(std::is_same_v<FloatT, float> || std::is_same_v<FloatT, double>);
    const auto workload = case_workload<FloatT>(benchmark_case);
    if (!workload || benchmark_case.runtime_selection == RuntimeSelection::None) {
        state.SkipWithError("invalid runtime pipeline benchmark workload");
        return;
    }

    pernix::RuntimePipelineDispatcher dispatcher;
    const auto create_status = pernix::RuntimePipelineDispatcher::create(runtime_pipeline_request(benchmark_case), dispatcher);
    if (create_status != PERNIX_STATUS_OK) {
        state.SkipWithError("runtime pipeline request could not resolve the advertised implementation");
        return;
    }

    pernix::RuntimePipelineReport last_report{};
    if (benchmark_case.operation == validation::Operation::Compress) {
        AlignedBuffer<FloatT> input(static_cast<std::size_t>(workload->values));
        AlignedBuffer<u8> output(static_cast<std::size_t>(workload->compressed_bytes));
        if (!validation::fill_float_dataset<FloatT>(input.span(), benchmark_case.bit_width, benchmark_case.seed,
                                                   benchmark_case.distribution)) {
            state.SkipWithError("runtime compression dataset generation failed");
            return;
        }
        const FloatT inverse_scale = static_cast<FloatT>(validation::signed_maximum(benchmark_case.bit_width));
        std::vector<u8> actual(benchmark_case.block_bytes, 0xA5U);
        std::vector<u8> expected(benchmark_case.block_bytes, 0);
        const auto first_input = std::span<const FloatT>(input.data(), static_cast<std::size_t>(workload->values_per_block));
        if (dispatcher.compress_blocks(first_input, inverse_scale, std::span<u8>(actual), 1, &last_report) != PERNIX_STATUS_OK ||
            !validation::compress_oracle<FloatT>(first_input, benchmark_case.bit_width, benchmark_case.block_bytes,
                                                 inverse_scale, expected) ||
            actual != expected) {
            state.SkipWithError("runtime compression preflight disagrees with the independent bit-level oracle");
            return;
        }

        for (auto _ : state) {
            const auto status = dispatcher.template compress_blocks<FloatT>(input.span(), inverse_scale, output.span(),
                                                                             workload->blocks, &last_report);
            if (status != PERNIX_STATUS_OK) {
                state.SkipWithError("runtime compression failed after successful preflight");
                return;
            }
            benchmark::DoNotOptimize(output.data());
            benchmark::ClobberMemory();
        }
    } else if (benchmark_case.operation == validation::Operation::Decompress) {
        AlignedBuffer<u8> input(static_cast<std::size_t>(workload->compressed_bytes));
        AlignedBuffer<FloatT> output(static_cast<std::size_t>(workload->values));
        if (!validation::fill_packed_dataset(input.span(), benchmark_case.bit_width, benchmark_case.block_bytes,
                                             workload->blocks, benchmark_case.seed, benchmark_case.distribution)) {
            state.SkipWithError("runtime decompression dataset generation failed");
            return;
        }
        const bool signed_values = benchmark_case.sign_mode == validation::SignMode::Signed;
        const FloatT scale = FloatT{1} / static_cast<FloatT>(validation::signed_maximum(benchmark_case.bit_width));
        std::vector<FloatT> actual(static_cast<std::size_t>(workload->values_per_block));
        std::vector<FloatT> expected(static_cast<std::size_t>(workload->values_per_block));
        const auto first_input = std::span<const u8>(input.data(), benchmark_case.block_bytes);
        if (dispatcher.decompress_blocks(first_input, scale, std::span<FloatT>(actual), 1, signed_values,
                                         &last_report) != PERNIX_STATUS_OK ||
            !validation::dequantize_oracle<FloatT>(first_input, benchmark_case.bit_width, benchmark_case.block_bytes,
                                                   1, scale, signed_values, expected) ||
            actual != expected) {
            state.SkipWithError("runtime decompression preflight disagrees with the independent numerical oracle");
            return;
        }

        for (auto _ : state) {
            const auto status = dispatcher.template decompress_blocks<FloatT>(input.span(), scale, output.span(),
                                                                                workload->blocks, signed_values, &last_report);
            if (status != PERNIX_STATUS_OK) {
                state.SkipWithError("runtime decompression failed after successful preflight");
                return;
            }
            benchmark::DoNotOptimize(output.data());
            benchmark::ClobberMemory();
        }
    } else {
        state.SkipWithError("runtime pipeline benchmark requires compression or decompression");
        return;
    }

    state.counters["actual_numerical_backend"] = static_cast<unsigned>(last_report.numerical_backend);
    state.counters["actual_integer_backend"] = static_cast<unsigned>(last_report.integer_backend);
    state.counters["requested_numerical_backend"] = static_cast<unsigned>(last_report.requested_numerical_backend);
    state.counters["requested_integer_backend"] = static_cast<unsigned>(last_report.requested_integer_backend);
    state.counters["actual_pipeline_strategy"] = static_cast<unsigned>(last_report.actual_strategy);
    state.counters["requested_pipeline_strategy"] = static_cast<unsigned>(last_report.requested_strategy);
    state.counters["execution_workers"] = last_report.execution.actual_threads;
    add_counters(state, *workload, 1, last_report.execution.actual_threads,
                 benchmark_case.operation);
}

template <typename RegistryReportT>
inline void register_runtime_resolution_benchmark(RegistryReportT& report, const std::string& name,
                                                  const pernix::RuntimePipelineRequest request) {
    pernix::RuntimePipelineDispatcher warmup;
    if (pernix::RuntimePipelineDispatcher::create(request, warmup) != PERNIX_STATUS_OK) return;
    auto* registered = benchmark::RegisterBenchmark(name.c_str(), [request](benchmark::State& state) {
        for (auto _ : state) {
            pernix::RuntimePipelineDispatcher resolved;
            const auto status = pernix::RuntimePipelineDispatcher::create(request, resolved);
            if (status != PERNIX_STATUS_OK) {
                state.SkipWithError("runtime implementation resolution failed after registration preflight");
                return;
            }
            benchmark::DoNotOptimize(resolved.implementation_name().data());
            benchmark::DoNotOptimize(resolved.numerical_backend());
            benchmark::DoNotOptimize(resolved.integer_backend());
        }
        state.SetItemsProcessed(state.iterations());
        state.counters["selections_per_second"] = benchmark::Counter(1.0, benchmark::Counter::kIsIterationInvariantRate);
        state.counters["ns_per_selection"] = benchmark::Counter(1.0, benchmark::Counter::kIsIterationInvariantRate |
                                                                           benchmark::Counter::kInvert);
    });
    registered->UseRealTime()->Unit(benchmark::kNanosecond);
    ++report.registered;
}
}  // namespace pernix::benchmarks

#endif  // PERNIX_BENCHMARKS_OPERATIONS_RUNTIME_PIPELINE_HPP
