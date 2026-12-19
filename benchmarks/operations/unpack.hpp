#ifndef PERNIX_BENCHMARKS_OPERATIONS_UNPACK_HPP
#define PERNIX_BENCHMARKS_OPERATIONS_UNPACK_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include <benchmark/benchmark.h>
#include <validation/datasets.hpp>
#include <validation/oracle.hpp>

#include "../common/benchmark_case.hpp"
#include "../common/buffers.hpp"
#include "stage_support.hpp"

namespace pernix::benchmarks {
inline void run_unpack(benchmark::State& state, const BenchmarkCase benchmark_case) {
    const auto workload = case_workload<detail::RawPackedValue>(benchmark_case);
    const stage_support::UnpackStages* stages = nullptr;
    if (benchmark_case.stage_backend == nullptr ||
        benchmark_case.stage_backend->backend == pernix::internal::dispatch_registry::StageBackend::Scalar) {
        stages = stage_support::select_unpack<backend::Scalar>(benchmark_case.bit_width, benchmark_case.block_bytes);
    } else {
        using StageBackend = pernix::internal::dispatch_registry::StageBackend;
        if (benchmark_case.stage_backend->backend == StageBackend::X86Bmi2) {
            stages = stage_support::select_unpack<backend::BMI2>(benchmark_case.bit_width, benchmark_case.block_bytes);
        } else if (benchmark_case.stage_backend->backend == StageBackend::X86Avx2) {
            stages = stage_support::select_unpack<backend::AVX2>(benchmark_case.bit_width, benchmark_case.block_bytes);
        } else if (benchmark_case.stage_backend->backend == StageBackend::X86Avx512VBMI) {
            stages = stage_support::select_unpack<backend::AVX512VBMI>(benchmark_case.bit_width, benchmark_case.block_bytes);
        } else if (benchmark_case.stage_backend->backend == StageBackend::Arm64Neon) {
            stages = stage_support::select_unpack<backend::NEON>(benchmark_case.bit_width, benchmark_case.block_bytes);
        } else if (benchmark_case.stage_backend->backend == StageBackend::Arm64Sve) {
            stages = stage_support::select_unpack<backend::SVE>(benchmark_case.bit_width, benchmark_case.block_bytes);
        } else if (benchmark_case.stage_backend->backend == StageBackend::Arm64Sve2) {
            stages = stage_support::select_unpack<backend::SVE2>(benchmark_case.bit_width, benchmark_case.block_bytes);
        }
    }
    if (!workload || benchmark_case.backend == nullptr || stages == nullptr) {
        state.SkipWithError("invalid unpacking benchmark workload");
        return;
    }

    AlignedBuffer<u8> input(static_cast<std::size_t>(workload->compressed_bytes));
    AlignedBuffer<detail::RawPackedValue> output(static_cast<std::size_t>(workload->values));
    if (!validation::fill_packed_dataset(input.span(), benchmark_case.bit_width, benchmark_case.block_bytes, workload->blocks,
                                         benchmark_case.seed, benchmark_case.distribution)) {
        state.SkipWithError("unpacking dataset generation failed");
        return;
    }

    const auto single_operation = benchmark_case.measurement_mode == MeasurementMode::Api ? stages->single_api : stages->single_kernel;
    const auto batch_operation  = benchmark_case.measurement_mode == MeasurementMode::Api ? stages->batch_api : stages->batch_kernel;
    const auto values_per_block = static_cast<std::size_t>(workload->values_per_block);
    std::vector<detail::RawPackedValue> expected(values_per_block);
    if (!validation::unpack_raw_values(input.span().first(benchmark_case.block_bytes), benchmark_case.bit_width,
                                       benchmark_case.block_bytes, 1, expected) ||
        single_operation(input.span().first(benchmark_case.block_bytes), output.span().first(values_per_block)) != PERNIX_STATUS_OK ||
        !std::equal(expected.begin(), expected.end(), output.data())) {
        state.SkipWithError("unpacking correctness preflight disagrees with the independent bit-level oracle");
        return;
    }

    auto invoke_range = [&](const std::uint64_t first, const std::uint64_t count) -> int {
        const auto input_offset  = static_cast<std::size_t>(first * benchmark_case.block_bytes);
        const auto input_count   = static_cast<std::size_t>(count * benchmark_case.block_bytes);
        const auto output_offset = static_cast<std::size_t>(first * workload->values_per_block);
        const auto value_count   = static_cast<std::size_t>(count * workload->values_per_block);
        return batch_operation(std::span<const u8>(input.data() + input_offset, input_count),
                               std::span<detail::RawPackedValue>(output.data() + output_offset, value_count), static_cast<u32>(count));
    };
    auto invoke_single = [&]() -> int {
        return single_operation(input.span().first(benchmark_case.block_bytes), output.span().first(values_per_block));
    };
    auto invoke_parallel_api = [&](auto policy, execution::Report* report) -> int {
        if constexpr (std::is_same_v<decltype(policy), execution::OpenMP>)
            return stages->parallel_api(input.span(), output.span(), workload->blocks, policy, report);
        else return stages->sequential_api(input.span(), output.span(), workload->blocks, policy, report);
    };
    stage_support::execute(state, benchmark_case, *workload, invoke_single, invoke_range, invoke_parallel_api, output.data());
}
}  // namespace pernix::benchmarks

#endif  // PERNIX_BENCHMARKS_OPERATIONS_UNPACK_HPP
