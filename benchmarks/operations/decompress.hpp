#ifndef PERNIX_BENCHMARKS_OPERATIONS_DECOMPRESS_HPP
#define PERNIX_BENCHMARKS_OPERATIONS_DECOMPRESS_HPP

#include <pernix/pernix.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <vector>

#include <benchmark/benchmark.h>
#include <validation/capabilities.hpp>
#include <validation/datasets.hpp>
#include <validation/oracle.hpp>

#include "../common/benchmark_case.hpp"
#include "../common/buffers.hpp"
#include "../common/metrics.hpp"

namespace pernix::benchmarks {
template <typename FloatT>
void run_decompress(benchmark::State& state, const BenchmarkCase benchmark_case) {
    static_assert(std::is_same_v<FloatT, float> || std::is_same_v<FloatT, double>);
    const auto workload = case_workload<FloatT>(benchmark_case);
    if (!workload || benchmark_case.backend == nullptr) {
        state.SkipWithError("invalid decompression benchmark workload");
        return;
    }

    AlignedBuffer<std::uint8_t> input(static_cast<std::size_t>(workload->compressed_bytes));
    AlignedBuffer<FloatT> output(static_cast<std::size_t>(workload->values));
    if (!validation::fill_packed_dataset(input.span(), benchmark_case.bit_width, benchmark_case.block_bytes, workload->blocks,
                                         benchmark_case.seed, benchmark_case.distribution)) {
        state.SkipWithError("decompression dataset generation failed");
        return;
    }

    const bool sign_values = benchmark_case.sign_mode == validation::SignMode::Signed;
    const FloatT scale     = FloatT{1} / static_cast<FloatT>(validation::signed_maximum(benchmark_case.bit_width));
    pernix::Dispatcher dispatcher;
    if (benchmark_case.measurement_mode == MeasurementMode::Api &&
        pernix::Dispatcher::create(benchmark_case.backend->backend, dispatcher) != PERNIX_STATUS_OK) {
        state.SkipWithError("public dispatcher could not select the registered backend");
        return;
    }

    const auto block_kernel = [&] {
        if constexpr (std::is_same_v<FloatT, float>) {
            return benchmark_case.backend->decompress_block_f32(benchmark_case.bit_width, benchmark_case.block_bytes, sign_values);
        } else {
            return benchmark_case.backend->decompress_block_f64(benchmark_case.bit_width, benchmark_case.block_bytes, sign_values);
        }
    }();
    const auto blocks_kernel = [&] {
        if constexpr (std::is_same_v<FloatT, float>) {
            return benchmark_case.backend->decompress_blocks_f32(benchmark_case.bit_width, benchmark_case.block_bytes, sign_values);
        } else {
            return benchmark_case.backend->decompress_blocks_f64(benchmark_case.bit_width, benchmark_case.block_bytes, sign_values);
        }
    }();
    if (!block_kernel || (!benchmark_case.size.single_block && !blocks_kernel)) {
        state.SkipWithError("decompression selector returned no kernel for an advertised configuration");
        return;
    }

    std::vector<FloatT> expected(static_cast<std::size_t>(workload->values_per_block));
    std::vector<FloatT> actual(static_cast<std::size_t>(workload->values_per_block));
    const auto first_input     = std::span<const std::uint8_t>(input.data(), benchmark_case.block_bytes);
    const auto first_output    = std::span<FloatT>(actual.data(), actual.size());
    const int preflight_status = benchmark_case.measurement_mode == MeasurementMode::Api
                                     ? static_cast<int>(dispatcher.decompress_block(benchmark_case.bit_width, benchmark_case.block_bytes,
                                                                                    first_input, scale, first_output, sign_values))
                                     : block_kernel.func(first_input.data(), scale, first_output.data());
    if (preflight_status != static_cast<int>(PERNIX_STATUS_OK)) {
        state.SkipWithError("decompression correctness preflight returned an error status");
        return;
    }
    if (!validation::dequantize_oracle<FloatT>(first_input, benchmark_case.bit_width, benchmark_case.block_bytes, 1, scale, sign_values,
                                               expected) ||
        actual != expected) {
        state.SkipWithError("decompression correctness preflight disagrees with the independent bit-level oracle");
        return;
    }

    auto invoke_batch = [&](const std::uint64_t first, const std::uint64_t count) -> int {
        const auto input_offset  = static_cast<std::size_t>(first * benchmark_case.block_bytes);
        const auto input_count   = static_cast<std::size_t>(count * benchmark_case.block_bytes);
        const auto output_offset = static_cast<std::size_t>(first * workload->values_per_block);
        const auto value_count   = static_cast<std::size_t>(count * workload->values_per_block);
        const auto input_part    = std::span<const std::uint8_t>(input.data() + input_offset, input_count);
        const auto output_part   = std::span<FloatT>(output.data() + output_offset, value_count);
        if (benchmark_case.measurement_mode == MeasurementMode::Api) {
            return static_cast<int>(dispatcher.decompress_blocks(benchmark_case.bit_width, benchmark_case.block_bytes, input_part, scale,
                                                                 output_part, static_cast<std::uint32_t>(count), sign_values));
        }
        return blocks_kernel.func(input_part.data(), scale, output_part.data(), static_cast<std::uint32_t>(count));
    };

    auto invoke_single = [&]() -> int {
        const auto input_part  = std::span<const std::uint8_t>(input.data(), benchmark_case.block_bytes);
        const auto output_part = std::span<FloatT>(output.data(), static_cast<std::size_t>(workload->values_per_block));
        if (benchmark_case.measurement_mode == MeasurementMode::Api) {
            return static_cast<int>(dispatcher.decompress_block(benchmark_case.bit_width, benchmark_case.block_bytes, input_part, scale,
                                                                output_part, sign_values));
        }
        return block_kernel.func(input_part.data(), scale, output_part.data());
    };

    unsigned actual_threads = 1;
    int warmup_status       = 0;
    if (benchmark_case.execution_policy == validation::ExecutionPolicy::OpenMp) {
        warmup_status = validation::execute_block_ranges(benchmark_case.execution_policy, workload->blocks,
                                                         benchmark_case.requested_threads, invoke_batch, &actual_threads);
    } else if (benchmark_case.size.single_block) {
        warmup_status = invoke_single();
    } else {
        warmup_status = invoke_batch(0, workload->blocks);
    }
    if (warmup_status != 0) {
        state.SkipWithError("decompression warm-up failed");
        return;
    }
    for (auto _ : state) {
        static_cast<void>(_);
        int status = 0;
        if (benchmark_case.execution_policy == validation::ExecutionPolicy::OpenMp) {
            status = validation::execute_block_ranges(benchmark_case.execution_policy, workload->blocks, benchmark_case.requested_threads,
                                                      invoke_batch);
        } else if (benchmark_case.size.single_block) {
            status = invoke_single();
        } else {
            status = invoke_batch(0, workload->blocks);
        }
        if (status != 0) {
            state.SkipWithError("decompression operation returned a non-success status");
            break;
        }
        benchmark::DoNotOptimize(output.data());
        benchmark::ClobberMemory();
    }
    add_counters(state, *workload,
                 benchmark_case.execution_policy == validation::ExecutionPolicy::OpenMp ? benchmark_case.requested_threads : 1,
                 actual_threads, benchmark_case.operation);
}
}  // namespace pernix::benchmarks

#endif  // PERNIX_BENCHMARKS_OPERATIONS_DECOMPRESS_HPP
