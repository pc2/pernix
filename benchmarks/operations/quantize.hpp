#ifndef PERNIX_BENCHMARKS_OPERATIONS_QUANTIZE_HPP
#define PERNIX_BENCHMARKS_OPERATIONS_QUANTIZE_HPP

#include <algorithm>
#include <cstddef>
#include <span>
#include <type_traits>
#include <vector>

#include <benchmark/benchmark.h>
#include <validation/datasets.hpp>
#include <validation/oracle.hpp>

#include "../common/benchmark_case.hpp"
#include "../common/buffers.hpp"
#include "stage_support.hpp"

namespace pernix::benchmarks {
template <typename FloatT>
void run_quantize(benchmark::State& state, const BenchmarkCase benchmark_case) {
    static_assert(std::is_same_v<FloatT, float> || std::is_same_v<FloatT, double>);
    const auto workload = case_workload<FloatT>(benchmark_case);
    const auto stage_backend = benchmark_case.stage_backend == nullptr
                                   ? internal::dispatch_registry::StageBackend::Scalar
                                   : benchmark_case.stage_backend->backend;
    const auto* stages = stage_backend == internal::dispatch_registry::StageBackend::X86Avx2
                             ? stage_support::select_quantize<FloatT, backend::AVX2>(benchmark_case.bit_width)
                         : stage_backend == internal::dispatch_registry::StageBackend::X86Avx512F
                             ? stage_support::select_quantize<FloatT, backend::AVX512F>(benchmark_case.bit_width)
                         : stage_backend == internal::dispatch_registry::StageBackend::Arm64Neon
                             ? stage_support::select_quantize<FloatT, backend::NEON>(benchmark_case.bit_width)
                         : stage_backend == internal::dispatch_registry::StageBackend::Arm64Sve
                             ? stage_support::select_quantize<FloatT, backend::SVE>(benchmark_case.bit_width)
                             : stage_support::select_quantize<FloatT>(benchmark_case.bit_width);
    if (!workload || benchmark_case.backend == nullptr || stages == nullptr) {
        state.SkipWithError("invalid quantization benchmark workload");
        return;
    }

    AlignedBuffer<FloatT> input(static_cast<std::size_t>(workload->values));
    AlignedBuffer<detail::SignedQuantizedValue> output(static_cast<std::size_t>(workload->values));
    if (!validation::fill_float_dataset(input.span(), benchmark_case.bit_width, benchmark_case.seed, benchmark_case.distribution)) {
        state.SkipWithError("quantization dataset generation failed");
        return;
    }

    const FloatT inverse_scale = static_cast<FloatT>(validation::signed_maximum(benchmark_case.bit_width));
    const auto operation      = benchmark_case.measurement_mode == MeasurementMode::Api ? stages->api : stages->kernel;
    const auto first_values   = static_cast<std::size_t>(workload->values_per_block);
    if (operation(input.span().first(first_values), inverse_scale, output.span().first(first_values)) != PERNIX_STATUS_OK) {
        state.SkipWithError("quantization correctness preflight returned an error status");
        return;
    }
    for (std::size_t index = 0; index < first_values; ++index) {
        if (output.data()[index] != validation::quantize_oracle(input.data()[index], inverse_scale, benchmark_case.bit_width)) {
            state.SkipWithError("quantization correctness preflight disagrees with the independent oracle");
            return;
        }
    }

    auto invoke_range = [&](const std::uint64_t first, const std::uint64_t count) -> int {
        const auto offset = static_cast<std::size_t>(first * workload->values_per_block);
        const auto length = static_cast<std::size_t>(count * workload->values_per_block);
        return operation(std::span<const FloatT>(input.data() + offset, length), inverse_scale,
                         std::span<detail::SignedQuantizedValue>(output.data() + offset, length));
    };
    auto invoke_single = [&]() -> int {
        return operation(input.span().first(first_values), inverse_scale, output.span().first(first_values));
    };
    auto invoke_parallel_api = [&](auto policy, execution::Report* report) -> int {
        if constexpr (std::is_same_v<decltype(policy), execution::OpenMP>)
            return stages->parallel_api(input.span(), inverse_scale, output.span(), policy, report);
        else return stages->sequential_api(input.span(), inverse_scale, output.span(), policy, report);
    };
    stage_support::execute(state, benchmark_case, *workload, invoke_single, invoke_range, invoke_parallel_api, output.data());
}
}  // namespace pernix::benchmarks

#endif  // PERNIX_BENCHMARKS_OPERATIONS_QUANTIZE_HPP
