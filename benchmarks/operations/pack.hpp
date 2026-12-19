#ifndef PERNIX_BENCHMARKS_OPERATIONS_PACK_HPP
#define PERNIX_BENCHMARKS_OPERATIONS_PACK_HPP

#include <algorithm>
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
template <typename IntegerT>
void run_pack(benchmark::State& state, const BenchmarkCase benchmark_case) {
    static_assert(std::is_same_v<IntegerT, detail::SignedQuantizedValue> || std::is_same_v<IntegerT, detail::RawPackedValue>);
    const auto workload = case_workload<IntegerT>(benchmark_case);
    const stage_support::PackStages<IntegerT>* stages = nullptr;
    if (benchmark_case.stage_backend == nullptr ||
        benchmark_case.stage_backend->backend == pernix::internal::dispatch_registry::StageBackend::Scalar) {
        stages = stage_support::select_pack<backend::Scalar, IntegerT>(benchmark_case.bit_width, benchmark_case.block_bytes);
    } else {
        using StageBackend = pernix::internal::dispatch_registry::StageBackend;
        if (benchmark_case.stage_backend->backend == StageBackend::X86Bmi2) {
            stages = stage_support::select_pack<backend::BMI2, IntegerT>(benchmark_case.bit_width, benchmark_case.block_bytes);
        } else if (benchmark_case.stage_backend->backend == StageBackend::X86Avx2) {
            stages = stage_support::select_pack<backend::AVX2, IntegerT>(benchmark_case.bit_width, benchmark_case.block_bytes);
        } else if (benchmark_case.stage_backend->backend == StageBackend::X86Avx512VBMI) {
            stages = stage_support::select_pack<backend::AVX512VBMI, IntegerT>(benchmark_case.bit_width,
                                                                               benchmark_case.block_bytes);
        } else if (benchmark_case.stage_backend->backend == StageBackend::Arm64Neon) {
            stages = stage_support::select_pack<backend::NEON, IntegerT>(benchmark_case.bit_width,
                                                                         benchmark_case.block_bytes);
        } else if (benchmark_case.stage_backend->backend == StageBackend::Arm64Sve) {
            stages = stage_support::select_pack<backend::SVE, IntegerT>(benchmark_case.bit_width,
                                                                        benchmark_case.block_bytes);
        } else if (benchmark_case.stage_backend->backend == StageBackend::Arm64Sve2) {
            stages = stage_support::select_pack<backend::SVE2, IntegerT>(benchmark_case.bit_width,
                                                                         benchmark_case.block_bytes);
        }
    }
    if (!workload || benchmark_case.backend == nullptr || stages == nullptr) {
        state.SkipWithError("invalid packing benchmark workload");
        return;
    }

    AlignedBuffer<IntegerT> input(static_cast<std::size_t>(workload->values));
    AlignedBuffer<u8> output(static_cast<std::size_t>(workload->compressed_bytes));
    std::vector<std::uint32_t> raw(static_cast<std::size_t>(workload->values));
    if (!validation::fill_raw_dataset(raw, benchmark_case.bit_width, benchmark_case.seed, benchmark_case.distribution)) {
        state.SkipWithError("packing dataset generation failed");
        return;
    }
    for (std::size_t index = 0; index < raw.size(); ++index) {
        if constexpr (std::is_same_v<IntegerT, detail::SignedQuantizedValue>) {
            input.data()[index] = validation::interpret_signed(raw[index], benchmark_case.bit_width);
        } else {
            input.data()[index] = raw[index];
        }
    }

    const auto single_operation = benchmark_case.measurement_mode == MeasurementMode::Api ? stages->single_api : stages->single_kernel;
    const auto batch_operation  = benchmark_case.measurement_mode == MeasurementMode::Api ? stages->batch_api : stages->batch_kernel;
    const auto values_per_block = static_cast<std::size_t>(workload->values_per_block);
    std::vector<u8> expected(benchmark_case.block_bytes);
    std::vector<u32> expected_raw(values_per_block);
    for (std::size_t index = 0; index < values_per_block; ++index) {
        expected_raw[index] = static_cast<u32>(input.data()[index]);
    }
    if (!validation::pack_raw_values(expected_raw, benchmark_case.bit_width, benchmark_case.block_bytes, expected) ||
        single_operation(input.span().first(values_per_block), output.span().first(benchmark_case.block_bytes)) != PERNIX_STATUS_OK ||
        !std::equal(expected.begin(), expected.end(), output.data())) {
        state.SkipWithError("packing correctness preflight disagrees with the independent bit-level oracle");
        return;
    }

    auto invoke_range = [&](const std::uint64_t first, const std::uint64_t count) -> int {
        const auto input_offset  = static_cast<std::size_t>(first * workload->values_per_block);
        const auto value_count   = static_cast<std::size_t>(count * workload->values_per_block);
        const auto output_offset = static_cast<std::size_t>(first * benchmark_case.block_bytes);
        const auto output_count  = static_cast<std::size_t>(count * benchmark_case.block_bytes);
        return batch_operation(std::span<const IntegerT>(input.data() + input_offset, value_count),
                               std::span<u8>(output.data() + output_offset, output_count), static_cast<u32>(count));
    };
    auto invoke_single = [&]() -> int {
        return single_operation(input.span().first(values_per_block), output.span().first(benchmark_case.block_bytes));
    };
    auto invoke_parallel_api = [&](auto policy, execution::Report* report) -> int {
        if constexpr (std::is_same_v<decltype(policy), execution::OpenMP>)
            return stages->parallel_api(input.span(), output.span(), workload->blocks, policy, report);
        else return stages->sequential_api(input.span(), output.span(), workload->blocks, policy, report);
    };
    stage_support::execute(state, benchmark_case, *workload, invoke_single, invoke_range, invoke_parallel_api, output.data());
}
}  // namespace pernix::benchmarks

#endif  // PERNIX_BENCHMARKS_OPERATIONS_PACK_HPP
