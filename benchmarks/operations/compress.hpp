#ifndef PERNIX_BENCHMARKS_OPERATIONS_COMPRESS_HPP
#define PERNIX_BENCHMARKS_OPERATIONS_COMPRESS_HPP

#include <pernix/pernix.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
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
void run_compress(benchmark::State& state, const BenchmarkCase benchmark_case) {
    static_assert(std::is_same_v<FloatT, float> || std::is_same_v<FloatT, double>);
    const auto workload = case_workload<FloatT>(benchmark_case);
    if (!workload || benchmark_case.backend == nullptr) {
        state.SkipWithError("invalid compression benchmark workload");
        return;
    }

    AlignedBuffer<FloatT> input(static_cast<std::size_t>(workload->values));
    AlignedBuffer<std::uint8_t> output(static_cast<std::size_t>(workload->compressed_bytes));
    if (!validation::fill_float_dataset<FloatT>(input.span(), benchmark_case.bit_width, benchmark_case.seed, benchmark_case.distribution)) {
        state.SkipWithError("compression dataset generation failed");
        return;
    }

    const FloatT inverse_scale = static_cast<FloatT>(validation::signed_maximum(benchmark_case.bit_width));
    pernix::Dispatcher dispatcher;
    if (benchmark_case.measurement_mode == MeasurementMode::Api &&
        pernix::Dispatcher::create(benchmark_case.backend->backend, dispatcher) != PERNIX_STATUS_OK) {
        state.SkipWithError("public dispatcher could not select the registered backend");
        return;
    }

    const auto block_kernel = [&] {
        if constexpr (std::is_same_v<FloatT, float>) {
            return benchmark_case.backend->compress_block_f32(benchmark_case.bit_width, benchmark_case.block_bytes);
        } else {
            return benchmark_case.backend->compress_block_f64(benchmark_case.bit_width, benchmark_case.block_bytes);
        }
    }();
    const auto blocks_kernel = [&] {
        if constexpr (std::is_same_v<FloatT, float>) {
            return benchmark_case.backend->compress_blocks_f32(benchmark_case.bit_width, benchmark_case.block_bytes);
        } else {
            return benchmark_case.backend->compress_blocks_f64(benchmark_case.bit_width, benchmark_case.block_bytes);
        }
    }();
    if (!block_kernel || (!benchmark_case.size.single_block && !blocks_kernel)) {
        state.SkipWithError("compression selector returned no kernel for an advertised configuration");
        return;
    }

    AlignedBuffer<std::uint8_t> guarded_output(static_cast<std::size_t>(benchmark_case.block_bytes) + 32U);
    std::fill(guarded_output.span().begin(), guarded_output.span().end(), std::uint8_t{0xa5});
    std::vector<std::uint8_t> expected(benchmark_case.block_bytes, 0);
    std::vector<std::uint32_t> actual_codes(static_cast<std::size_t>(workload->values_per_block));
    std::vector<std::uint32_t> expected_codes(static_cast<std::size_t>(workload->values_per_block));
    const auto first_input     = std::span<const FloatT>(input.data(), static_cast<std::size_t>(workload->values_per_block));
    const auto first_output    = std::span<std::uint8_t>(guarded_output.data(), benchmark_case.block_bytes);
    const int preflight_status = benchmark_case.measurement_mode == MeasurementMode::Api
                                     ? static_cast<int>(dispatcher.compress_block(benchmark_case.bit_width, benchmark_case.block_bytes,
                                                                                  first_input, inverse_scale, first_output))
                                     : block_kernel.func(first_input.data(), inverse_scale, first_output.data());
    if (preflight_status != static_cast<int>(PERNIX_STATUS_OK)) {
        state.SkipWithError("compression correctness preflight returned an error status");
        return;
    }
    if (!std::all_of(guarded_output.span().begin() + benchmark_case.block_bytes, guarded_output.span().end(),
                     [](const std::uint8_t byte) { return byte == 0xa5; })) {
        state.SkipWithError("compression kernel wrote beyond its declared output block");
        return;
    }
    if (!validation::compress_oracle<FloatT>(first_input, benchmark_case.bit_width, benchmark_case.block_bytes, inverse_scale, expected) ||
        !validation::unpack_raw_values(first_output, benchmark_case.bit_width, benchmark_case.block_bytes, 1, actual_codes) ||
        !validation::unpack_raw_values(expected, benchmark_case.bit_width, benchmark_case.block_bytes, 1, expected_codes) ||
        actual_codes != expected_codes) {
        state.SkipWithError("compression correctness preflight disagrees with the independent bit-level oracle");
        return;
    }

    auto invoke_batch = [&](const std::uint64_t first, const std::uint64_t count) -> int {
        const auto input_offset  = static_cast<std::size_t>(first * workload->values_per_block);
        const auto value_count   = static_cast<std::size_t>(count * workload->values_per_block);
        const auto output_offset = static_cast<std::size_t>(first * benchmark_case.block_bytes);
        const auto output_count  = static_cast<std::size_t>(count * benchmark_case.block_bytes);
        const auto input_part    = std::span<const FloatT>(input.data() + input_offset, value_count);
        const auto output_part   = std::span<std::uint8_t>(output.data() + output_offset, output_count);
        if (benchmark_case.measurement_mode == MeasurementMode::Api) {
            return static_cast<int>(dispatcher.compress_blocks(benchmark_case.bit_width, benchmark_case.block_bytes, input_part,
                                                               inverse_scale, output_part, static_cast<std::uint32_t>(count)));
        }
        return blocks_kernel.func(input_part.data(), inverse_scale, output_part.data(), static_cast<std::uint32_t>(count));
    };

    auto invoke_single = [&]() -> int {
        const auto input_part  = std::span<const FloatT>(input.data(), static_cast<std::size_t>(workload->values_per_block));
        const auto output_part = std::span<std::uint8_t>(output.data(), benchmark_case.block_bytes);
        if (benchmark_case.measurement_mode == MeasurementMode::Api) {
            return static_cast<int>(
                dispatcher.compress_block(benchmark_case.bit_width, benchmark_case.block_bytes, input_part, inverse_scale, output_part));
        }
        return block_kernel.func(input_part.data(), inverse_scale, output_part.data());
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
        state.SkipWithError("compression warm-up failed");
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
            state.SkipWithError("compression operation returned a non-success status");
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

#endif  // PERNIX_BENCHMARKS_OPERATIONS_COMPRESS_HPP
