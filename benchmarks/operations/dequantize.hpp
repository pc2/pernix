#ifndef PERNIX_BENCHMARKS_OPERATIONS_DEQUANTIZE_HPP
#define PERNIX_BENCHMARKS_OPERATIONS_DEQUANTIZE_HPP

#include <cstddef>
#include <cstdint>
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
template <typename FloatT, typename IntegerT>
void run_dequantize(benchmark::State& state, const BenchmarkCase benchmark_case) {
    static_assert(std::is_same_v<FloatT, float> || std::is_same_v<FloatT, double>);
    static_assert(std::is_same_v<IntegerT, detail::SignedQuantizedValue> || std::is_same_v<IntegerT, detail::RawPackedValue>);
    const auto workload = case_workload<FloatT>(benchmark_case);
    const auto stage_backend = benchmark_case.stage_backend == nullptr
                                   ? internal::dispatch_registry::StageBackend::Scalar
                                   : benchmark_case.stage_backend->backend;
    const auto* stages = stage_backend == internal::dispatch_registry::StageBackend::X86Avx2
                             ? stage_support::select_dequantize<FloatT, backend::AVX2>(benchmark_case.bit_width)
                         : stage_backend == internal::dispatch_registry::StageBackend::X86Avx512F
                             ? stage_support::select_dequantize<FloatT, backend::AVX512F>(benchmark_case.bit_width)
                         : stage_backend == internal::dispatch_registry::StageBackend::Arm64Neon
                             ? stage_support::select_dequantize<FloatT, backend::NEON>(benchmark_case.bit_width)
                         : stage_backend == internal::dispatch_registry::StageBackend::Arm64Sve
                             ? stage_support::select_dequantize<FloatT, backend::SVE>(benchmark_case.bit_width)
                             : stage_support::select_dequantize<FloatT>(benchmark_case.bit_width);
    if (!workload || benchmark_case.backend == nullptr || stages == nullptr) {
        state.SkipWithError("invalid dequantization benchmark workload");
        return;
    }

    AlignedBuffer<IntegerT> input(static_cast<std::size_t>(workload->values));
    AlignedBuffer<FloatT> output(static_cast<std::size_t>(workload->values));
    std::vector<std::uint32_t> raw(static_cast<std::size_t>(workload->values));
    if (!validation::fill_raw_dataset(raw, benchmark_case.bit_width, benchmark_case.seed, benchmark_case.distribution)) {
        state.SkipWithError("dequantization dataset generation failed");
        return;
    }
    for (std::size_t index = 0; index < raw.size(); ++index) {
        if constexpr (std::is_same_v<IntegerT, detail::SignedQuantizedValue>) {
            input.data()[index] = validation::interpret_signed(raw[index], benchmark_case.bit_width);
        } else {
            input.data()[index] = raw[index];
        }
    }

    const FloatT scale = FloatT{1} / static_cast<FloatT>(validation::signed_maximum(benchmark_case.bit_width));
    const auto operation = [&] {
        if constexpr (std::is_same_v<IntegerT, detail::SignedQuantizedValue>) {
            return benchmark_case.measurement_mode == MeasurementMode::Api ? stages->signed_api : stages->signed_kernel;
        } else {
            return benchmark_case.measurement_mode == MeasurementMode::Api ? stages->unsigned_api : stages->unsigned_kernel;
        }
    }();
    const auto first_values = static_cast<std::size_t>(workload->values_per_block);
    const auto first_input  = input.span().first(first_values);
    const auto first_output = output.span().first(first_values);
    if (operation(first_input, scale, first_output) != PERNIX_STATUS_OK) {
        state.SkipWithError("dequantization correctness preflight returned an error status");
        return;
    }
    for (std::size_t index = 0; index < first_values; ++index) {
        const FloatT code = static_cast<FloatT>(first_input[index]);
        if (first_output[index] != code * scale) {
            state.SkipWithError("dequantization correctness preflight disagrees with the integer conversion oracle");
            return;
        }
    }

    auto invoke_range = [&](const std::uint64_t first, const std::uint64_t count) -> int {
        const auto offset = static_cast<std::size_t>(first * workload->values_per_block);
        const auto length = static_cast<std::size_t>(count * workload->values_per_block);
        const auto input_part  = std::span<const IntegerT>(input.data() + offset, length);
        const auto output_part = std::span<FloatT>(output.data() + offset, length);
        return operation(input_part, scale, output_part);
    };
    auto invoke_single = [&]() -> int {
        return operation(first_input, scale, first_output);
    };
    auto invoke_parallel_api = [&](auto policy, execution::Report* report) -> int {
        if constexpr (std::is_same_v<IntegerT, detail::SignedQuantizedValue>) {
            if constexpr (std::is_same_v<decltype(policy), execution::OpenMP>)
                return stages->signed_parallel_api(input.span(), scale, output.span(), policy, report);
            else return stages->signed_sequential_api(input.span(), scale, output.span(), policy, report);
        } else {
            if constexpr (std::is_same_v<decltype(policy), execution::OpenMP>)
                return stages->unsigned_parallel_api(input.span(), scale, output.span(), policy, report);
            else return stages->unsigned_sequential_api(input.span(), scale, output.span(), policy, report);
        }
    };
    stage_support::execute(state, benchmark_case, *workload, invoke_single, invoke_range, invoke_parallel_api, output.data());
}
}  // namespace pernix::benchmarks

#endif  // PERNIX_BENCHMARKS_OPERATIONS_DEQUANTIZE_HPP
