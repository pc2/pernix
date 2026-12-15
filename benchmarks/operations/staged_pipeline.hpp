#ifndef PERNIX_BENCHMARKS_OPERATIONS_STAGED_PIPELINE_HPP
#define PERNIX_BENCHMARKS_OPERATIONS_STAGED_PIPELINE_HPP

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
#include "pipeline_support.hpp"
#include "stage_support.hpp"

namespace pernix::benchmarks {
template <typename FloatT>
const pipeline_support::StagedPipelineFunctions<FloatT>* select_staged_functions(const BenchmarkCase& benchmark_case) noexcept {
    using StageBackend = pernix::internal::dispatch_registry::StageBackend;
    if (benchmark_case.stage_backend == nullptr)
        return pipeline_support::select_staged_pipeline<FloatT>(benchmark_case.bit_width, benchmark_case.block_bytes);
    if (benchmark_case.stage_backend->backend == StageBackend::X86Bmi2)
        return pipeline_support::select_staged_pipeline<FloatT, backend::BMI2, backend::BMI2>(benchmark_case.bit_width,
                                                                                              benchmark_case.block_bytes);
    if (benchmark_case.stage_backend->backend == StageBackend::X86Avx512F) {
        const auto packing_backend = benchmark_case.stage_backend_secondary == nullptr
                                         ? StageBackend::Scalar
                                         : benchmark_case.stage_backend_secondary->backend;
        if (packing_backend == StageBackend::Scalar)
            return pipeline_support::select_staged_pipeline<FloatT, backend::Scalar, backend::Scalar,
                                                              backend::AVX512F, backend::AVX512F>(benchmark_case.bit_width,
                                                                                                   benchmark_case.block_bytes);
        if (packing_backend == StageBackend::X86Bmi2)
            return pipeline_support::select_staged_pipeline<FloatT, backend::BMI2, backend::BMI2,
                                                              backend::AVX512F, backend::AVX512F>(benchmark_case.bit_width,
                                                                                                   benchmark_case.block_bytes);
        if (packing_backend == StageBackend::X86Avx2)
            return pipeline_support::select_staged_pipeline<FloatT, backend::AVX2, backend::AVX2,
                                                              backend::AVX512F, backend::AVX512F>(benchmark_case.bit_width,
                                                                                                   benchmark_case.block_bytes);
        if (packing_backend == StageBackend::X86Avx512VBMI)
            return pipeline_support::select_staged_pipeline<FloatT, backend::AVX512VBMI, backend::AVX512VBMI,
                                                              backend::AVX512F, backend::AVX512F>(benchmark_case.bit_width,
                                                                                                   benchmark_case.block_bytes);
        return nullptr;
    }
    if (benchmark_case.stage_backend->backend == StageBackend::X86Avx2) {
        if (benchmark_case.stage_backend_secondary == nullptr ||
            benchmark_case.stage_backend_secondary->backend == StageBackend::Scalar) {
            return pipeline_support::select_staged_pipeline<FloatT, backend::Scalar, backend::Scalar,
                                                              backend::AVX2, backend::AVX2>(benchmark_case.bit_width,
                                                                                             benchmark_case.block_bytes);
        }
        if (benchmark_case.stage_backend_secondary->backend == StageBackend::X86Bmi2) {
            return pipeline_support::select_staged_pipeline<FloatT, backend::BMI2, backend::BMI2,
                                                              backend::AVX2, backend::AVX2>(benchmark_case.bit_width,
                                                                                             benchmark_case.block_bytes);
        }
        if (benchmark_case.stage_backend_secondary->backend == StageBackend::X86Avx2) {
            return pipeline_support::select_staged_pipeline<FloatT, backend::AVX2, backend::AVX2, backend::AVX2, backend::AVX2>(
                benchmark_case.bit_width, benchmark_case.block_bytes);
        }
        if (benchmark_case.stage_backend_secondary->backend == StageBackend::X86Avx512VBMI) {
            return pipeline_support::select_staged_pipeline<FloatT, backend::AVX512VBMI, backend::AVX512VBMI,
                                                              backend::AVX2, backend::AVX2>(benchmark_case.bit_width,
                                                                                             benchmark_case.block_bytes);
        }
    }
    if (benchmark_case.stage_backend->backend == StageBackend::X86Avx512VBMI) {
        return pipeline_support::select_staged_pipeline<FloatT, backend::AVX512VBMI, backend::AVX512VBMI,
                                                          backend::Scalar, backend::Scalar>(benchmark_case.bit_width,
                                                                                             benchmark_case.block_bytes);
    }
    if (benchmark_case.stage_backend->backend == StageBackend::Arm64Neon) {
        const auto packing_backend = benchmark_case.stage_backend_secondary == nullptr
                                         ? StageBackend::Scalar
                                         : benchmark_case.stage_backend_secondary->backend;
        if (packing_backend == StageBackend::Scalar)
            return pipeline_support::select_staged_pipeline<FloatT, backend::Scalar, backend::Scalar,
                                                              backend::NEON, backend::NEON>(benchmark_case.bit_width,
                                                                                              benchmark_case.block_bytes);
        if (packing_backend == StageBackend::Arm64Neon)
            return pipeline_support::select_staged_pipeline<FloatT, backend::NEON, backend::NEON,
                                                              backend::NEON, backend::NEON>(benchmark_case.bit_width,
                                                                                              benchmark_case.block_bytes);
        if (packing_backend == StageBackend::Arm64Sve)
            return pipeline_support::select_staged_pipeline<FloatT, backend::SVE, backend::SVE,
                                                              backend::NEON, backend::NEON>(benchmark_case.bit_width,
                                                                                              benchmark_case.block_bytes);
        if (packing_backend == StageBackend::Arm64Sve2)
            return pipeline_support::select_staged_pipeline<FloatT, backend::SVE2, backend::SVE2,
                                                              backend::NEON, backend::NEON>(benchmark_case.bit_width,
                                                                                             benchmark_case.block_bytes);
        return nullptr;
    }
    if (benchmark_case.stage_backend->backend == StageBackend::Arm64Sve) {
        const auto packing_backend = benchmark_case.stage_backend_secondary == nullptr
                                         ? StageBackend::Scalar
                                         : benchmark_case.stage_backend_secondary->backend;
        if (packing_backend == StageBackend::Scalar)
            return pipeline_support::select_staged_pipeline<FloatT, backend::Scalar, backend::Scalar,
                                                              backend::SVE, backend::SVE>(benchmark_case.bit_width,
                                                                                           benchmark_case.block_bytes);
        if (packing_backend == StageBackend::Arm64Neon)
            return pipeline_support::select_staged_pipeline<FloatT, backend::NEON, backend::NEON,
                                                              backend::SVE, backend::SVE>(benchmark_case.bit_width,
                                                                                           benchmark_case.block_bytes);
        if (packing_backend == StageBackend::Arm64Sve)
            return pipeline_support::select_staged_pipeline<FloatT, backend::SVE, backend::SVE,
                                                              backend::SVE, backend::SVE>(benchmark_case.bit_width,
                                                                                           benchmark_case.block_bytes);
        if (packing_backend == StageBackend::Arm64Sve2)
            return pipeline_support::select_staged_pipeline<FloatT, backend::SVE2, backend::SVE2,
                                                              backend::SVE, backend::SVE>(benchmark_case.bit_width,
                                                                                           benchmark_case.block_bytes);
        return nullptr;
    }
    if (benchmark_case.stage_backend_secondary != nullptr &&
        benchmark_case.stage_backend_secondary->backend == StageBackend::Arm64Sve2) {
        const auto numeric_backend = benchmark_case.stage_backend->backend;
        if (numeric_backend == StageBackend::Scalar)
            return pipeline_support::select_staged_pipeline<FloatT, backend::SVE2, backend::SVE2,
                                                              backend::Scalar, backend::Scalar>(benchmark_case.bit_width,
                                                                                                 benchmark_case.block_bytes);
        if (numeric_backend == StageBackend::Arm64Neon)
            return pipeline_support::select_staged_pipeline<FloatT, backend::SVE2, backend::SVE2,
                                                              backend::NEON, backend::NEON>(benchmark_case.bit_width,
                                                                                             benchmark_case.block_bytes);
        if (numeric_backend == StageBackend::Arm64Sve)
            return pipeline_support::select_staged_pipeline<FloatT, backend::SVE2, backend::SVE2,
                                                              backend::SVE, backend::SVE>(benchmark_case.bit_width,
                                                                                           benchmark_case.block_bytes);
    }
    if (benchmark_case.stage_backend->backend == StageBackend::Scalar &&
        benchmark_case.stage_backend_secondary != nullptr &&
        benchmark_case.stage_backend_secondary->backend == StageBackend::Arm64Neon) {
        return pipeline_support::select_staged_pipeline<FloatT, backend::NEON, backend::NEON,
                                                          backend::Scalar, backend::Scalar>(benchmark_case.bit_width,
                                                                                            benchmark_case.block_bytes);
    }
    if (benchmark_case.stage_backend->backend == StageBackend::Scalar &&
        benchmark_case.stage_backend_secondary != nullptr &&
        benchmark_case.stage_backend_secondary->backend == StageBackend::Arm64Sve) {
        return pipeline_support::select_staged_pipeline<FloatT, backend::SVE, backend::SVE,
                                                          backend::Scalar, backend::Scalar>(benchmark_case.bit_width,
                                                                                            benchmark_case.block_bytes);
    }
    return nullptr;
}

template <typename FloatT>
void run_staged_compress(benchmark::State& state, const BenchmarkCase& benchmark_case) {
    static_assert(std::is_same_v<FloatT, float> || std::is_same_v<FloatT, double>);
    const auto workload = case_workload<FloatT>(benchmark_case);
    if (!workload || benchmark_case.backend == nullptr) {
        state.SkipWithError("invalid staged compression benchmark workload");
        return;
    }

    AlignedBuffer<FloatT> input(static_cast<std::size_t>(workload->values));
    AlignedBuffer<u8> output(static_cast<std::size_t>(workload->compressed_bytes));
    if (!validation::fill_float_dataset<FloatT>(input.span(), benchmark_case.bit_width, benchmark_case.seed, benchmark_case.distribution)) {
        state.SkipWithError("staged compression dataset generation failed");
        return;
    }

    const FloatT inverse_scale = static_cast<FloatT>(validation::signed_maximum(benchmark_case.bit_width));
    const auto* functions = select_staged_functions<FloatT>(benchmark_case);
    if (functions == nullptr) {
        state.SkipWithError("staged compression selector returned no functions");
        return;
    }
    const auto single = benchmark_case.measurement_mode == MeasurementMode::Api ? functions->compress_api : functions->compress_kernel;
    const auto batch = benchmark_case.measurement_mode == MeasurementMode::Api ? functions->compress_batch_api
                                                                               : functions->compress_batch_kernel;

    AlignedBuffer<u8> guarded_output(static_cast<std::size_t>(benchmark_case.block_bytes) + 32U);
    std::fill(guarded_output.span().begin(), guarded_output.span().end(), u8{0xa5});
    std::vector<u8> expected(benchmark_case.block_bytes, 0);
    const auto first_input  = std::span<const FloatT>(input.data(), static_cast<std::size_t>(workload->values_per_block));
    const auto first_output = std::span<u8>(guarded_output.data(), benchmark_case.block_bytes);
    if (single(first_input, inverse_scale, first_output) != PERNIX_STATUS_OK ||
        !std::all_of(guarded_output.span().begin() + benchmark_case.block_bytes, guarded_output.span().end(),
                     [](const u8 byte) { return byte == 0xa5; }) ||
        !validation::compress_oracle<FloatT>(first_input, benchmark_case.bit_width, benchmark_case.block_bytes, inverse_scale, expected) ||
        !std::equal(first_output.begin(), first_output.end(), expected.begin())) {
        state.SkipWithError("staged compression preflight disagrees with the independent bit-level oracle or crossed its output boundary");
        return;
    }

    const auto invoke_batch = [&](const std::uint64_t first, const std::uint64_t count) -> int {
        const auto input_offset  = static_cast<std::size_t>(first * workload->values_per_block);
        const auto input_count   = static_cast<std::size_t>(count * workload->values_per_block);
        const auto output_offset = static_cast<std::size_t>(first * benchmark_case.block_bytes);
        const auto output_count  = static_cast<std::size_t>(count * benchmark_case.block_bytes);
        return batch(std::span<const FloatT>(input.data() + input_offset, input_count), inverse_scale,
                     std::span<u8>(output.data() + output_offset, output_count), static_cast<u32>(count));
    };
    const auto invoke_single = [&] {
        return single(std::span<const FloatT>(input.data(), static_cast<std::size_t>(workload->values_per_block)), inverse_scale,
                      std::span<u8>(output.data(), benchmark_case.block_bytes));
    };
    auto invoke_parallel_api = [&](auto policy, execution::Report* report) -> int {
        if constexpr (std::is_same_v<decltype(policy), execution::OpenMP>)
            return functions->compress_parallel_api(input.span(), inverse_scale, output.span(), workload->blocks, policy, report);
        else return functions->compress_sequential_api(input.span(), inverse_scale, output.span(), workload->blocks, policy, report);
    };
    stage_support::execute(state, benchmark_case, *workload, invoke_single, invoke_batch, invoke_parallel_api, output.data());
}

template <typename FloatT>
void run_staged_decompress(benchmark::State& state, const BenchmarkCase& benchmark_case) {
    static_assert(std::is_same_v<FloatT, float> || std::is_same_v<FloatT, double>);
    const auto workload = case_workload<FloatT>(benchmark_case);
    if (!workload || benchmark_case.backend == nullptr) {
        state.SkipWithError("invalid staged decompression benchmark workload");
        return;
    }

    AlignedBuffer<u8> input(static_cast<std::size_t>(workload->compressed_bytes));
    AlignedBuffer<FloatT> output(static_cast<std::size_t>(workload->values));
    if (!validation::fill_packed_dataset(input.span(), benchmark_case.bit_width, benchmark_case.block_bytes, workload->blocks,
                                         benchmark_case.seed, benchmark_case.distribution)) {
        state.SkipWithError("staged decompression dataset generation failed");
        return;
    }

    const bool sign_values = benchmark_case.sign_mode == validation::SignMode::Signed;
    const FloatT scale     = FloatT{1} / static_cast<FloatT>(validation::signed_maximum(benchmark_case.bit_width));
    const auto* functions = select_staged_functions<FloatT>(benchmark_case);
    if (functions == nullptr) {
        state.SkipWithError("staged decompression selector returned no functions");
        return;
    }
    const auto single = benchmark_case.measurement_mode == MeasurementMode::Api ? functions->decompress_api : functions->decompress_kernel;
    const auto batch  = benchmark_case.measurement_mode == MeasurementMode::Api ? functions->decompress_batch_api
                                                                                : functions->decompress_batch_kernel;

    std::vector<FloatT> expected(static_cast<std::size_t>(workload->values_per_block));
    std::vector<FloatT> actual(static_cast<std::size_t>(workload->values_per_block));
    const auto first_input  = std::span<const u8>(input.data(), benchmark_case.block_bytes);
    const auto first_output = std::span<FloatT>(actual.data(), actual.size());
    if (single(first_input, scale, first_output, sign_values) != PERNIX_STATUS_OK ||
        !validation::dequantize_oracle<FloatT>(first_input, benchmark_case.bit_width, benchmark_case.block_bytes, 1, scale, sign_values,
                                               expected) ||
        actual != expected) {
        state.SkipWithError("staged decompression preflight disagrees with the independent bit-level oracle");
        return;
    }

    const auto invoke_batch = [&](const std::uint64_t first, const std::uint64_t count) -> int {
        const auto input_offset  = static_cast<std::size_t>(first * benchmark_case.block_bytes);
        const auto input_count   = static_cast<std::size_t>(count * benchmark_case.block_bytes);
        const auto output_offset = static_cast<std::size_t>(first * workload->values_per_block);
        const auto value_count   = static_cast<std::size_t>(count * workload->values_per_block);
        return batch(std::span<const u8>(input.data() + input_offset, input_count), scale,
                     std::span<FloatT>(output.data() + output_offset, value_count), static_cast<u32>(count), sign_values);
    };
    const auto invoke_single = [&] {
        return single(std::span<const u8>(input.data(), benchmark_case.block_bytes), scale,
                      std::span<FloatT>(output.data(), static_cast<std::size_t>(workload->values_per_block)), sign_values);
    };
    auto invoke_parallel_api = [&](auto policy, execution::Report* report) -> int {
        if constexpr (std::is_same_v<decltype(policy), execution::OpenMP>)
            return functions->decompress_parallel_api(input.span(), scale, output.span(), workload->blocks, sign_values, policy, report);
        else return functions->decompress_sequential_api(input.span(), scale, output.span(), workload->blocks, sign_values, policy, report);
    };
    stage_support::execute(state, benchmark_case, *workload, invoke_single, invoke_batch, invoke_parallel_api, output.data());
}
}  // namespace pernix::benchmarks

#endif  // PERNIX_BENCHMARKS_OPERATIONS_STAGED_PIPELINE_HPP
