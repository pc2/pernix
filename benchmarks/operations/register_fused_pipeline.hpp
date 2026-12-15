#ifndef PERNIX_BENCHMARKS_OPERATIONS_REGISTER_FUSED_PIPELINE_HPP
#define PERNIX_BENCHMARKS_OPERATIONS_REGISTER_FUSED_PIPELINE_HPP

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
#include "pipeline_support.hpp"
#include "stage_support.hpp"

namespace pernix::benchmarks {
template <typename FloatT>
void run_register_fused_compress(benchmark::State& state, const BenchmarkCase& benchmark_case) {
    static_assert(std::is_same_v<FloatT, float> || std::is_same_v<FloatT, double>);
    const auto workload = case_workload<FloatT>(benchmark_case);
    if (!workload || benchmark_case.fusion_backend == nullptr) {
        state.SkipWithError("invalid register-fused compression benchmark workload");
        return;
    }
    const auto& descriptor = *benchmark_case.fusion_backend;
    if (!pernix::internal::dispatch_registry::fusion_backend_available(descriptor.backend)) {
        state.SkipWithError("register-fused compression backend is unavailable at runtime");
        return;
    }

    AlignedBuffer<FloatT> input(static_cast<std::size_t>(workload->values));
    AlignedBuffer<u8> output(static_cast<std::size_t>(workload->compressed_bytes));
    if (!validation::fill_float_dataset<FloatT>(input.span(), benchmark_case.bit_width, benchmark_case.seed, benchmark_case.distribution)) {
        state.SkipWithError("register-fused compression dataset generation failed");
        return;
    }
    const FloatT inverse_scale = static_cast<FloatT>(validation::signed_maximum(benchmark_case.bit_width));
    const auto single_kernel   = [&](const FloatT* source, u8* destination, const u32 blocks) {
        if constexpr (std::is_same_v<FloatT, float>)
            return descriptor.compress_f32(benchmark_case.bit_width, benchmark_case.block_bytes, source, inverse_scale, destination,
                                             blocks);
        else
            return descriptor.compress_f64(benchmark_case.bit_width, benchmark_case.block_bytes, source, inverse_scale, destination,
                                             blocks);
    };
    PipelineReport preflight_report{};
    AlignedBuffer<u8> guarded_output(static_cast<std::size_t>(benchmark_case.block_bytes) + 32U);
    std::fill(guarded_output.span().begin(), guarded_output.span().end(), u8{0xa5});
    std::vector<u8> expected(benchmark_case.block_bytes, 0);
    const auto first_input  = std::span<const FloatT>(input.data(), static_cast<std::size_t>(workload->values_per_block));
    const auto first_output = std::span<u8>(guarded_output.data(), benchmark_case.block_bytes);
    const auto preflight_status =
        benchmark_case.measurement_mode == MeasurementMode::Api
            ? pernix::detail::run_fused_compress<FloatT>(descriptor.backend, benchmark_case.bit_width, benchmark_case.block_bytes,
                                                         first_input, inverse_scale, first_output, 1, execution::Sequential{},
                                                         &preflight_report)
            : single_kernel(first_input.data(), first_output.data(), 1);
    if (preflight_status != PERNIX_STATUS_OK ||
        (benchmark_case.measurement_mode == MeasurementMode::Api && (preflight_report.actual != pernix::PipelineStrategy::Fused ||
                                                                     preflight_report.fallback != pernix::PipelineFallbackReason::None)) ||
        !std::all_of(guarded_output.span().begin() + benchmark_case.block_bytes, guarded_output.span().end(),
                     [](const u8 byte) { return byte == u8{0xa5}; }) ||
        !validation::compress_oracle<FloatT>(first_input, benchmark_case.bit_width, benchmark_case.block_bytes, inverse_scale, expected) ||
        !std::equal(first_output.begin(), first_output.end(), expected.begin())) {
        state.SkipWithError("register-fused compression preflight disagrees with the independent oracle or crossed its output boundary");
        return;
    }

    PipelineReport last_pipeline_report{pernix::PipelineStrategy::Fused, pernix::PipelineStrategy::Fused,
                                        pernix::PipelineFallbackReason::None, preflight_report.execution};
    const auto invoke_batch = [&](const std::uint64_t first, const std::uint64_t count) -> int {
        const auto value_offset = static_cast<std::size_t>(first * workload->values_per_block);
        const auto byte_offset  = static_cast<std::size_t>(first * benchmark_case.block_bytes);
        const auto values       = static_cast<std::size_t>(count * workload->values_per_block);
        const auto bytes        = static_cast<std::size_t>(count * benchmark_case.block_bytes);
        if (benchmark_case.measurement_mode == MeasurementMode::Kernel)
            return single_kernel(input.data() + value_offset, output.data() + byte_offset, static_cast<u32>(count));
        return pernix::detail::run_fused_compress<FloatT>(
            descriptor.backend, benchmark_case.bit_width, benchmark_case.block_bytes,
            std::span<const FloatT>(input.data() + value_offset, values), inverse_scale,
            std::span<u8>(output.data() + byte_offset, bytes), static_cast<u32>(count), execution::Sequential{},
            &last_pipeline_report);
    };
    const auto invoke_single = [&] {
        return invoke_batch(0, 1);
    };
    auto invoke_parallel_api = [&](auto policy, execution::Report* report) -> int {
        const auto status =
            pernix::detail::run_fused_compress<FloatT>(descriptor.backend, benchmark_case.bit_width, benchmark_case.block_bytes,
                                                       input.span(), inverse_scale, output.span(), workload->blocks, policy,
                                                       &last_pipeline_report);
        if (report != nullptr)
            *report = last_pipeline_report.execution;
        return status;
    };
    stage_support::execute(state, benchmark_case, *workload, invoke_single, invoke_batch, invoke_parallel_api, output.data());
    state.counters["pipeline_requested_strategy"] = static_cast<unsigned>(pernix::PipelineStrategy::Fused);
    state.counters["pipeline_actual_strategy"]    = static_cast<unsigned>(last_pipeline_report.actual);
    state.counters["pipeline_fallback_reason"]    = static_cast<unsigned>(last_pipeline_report.fallback);
}

template <typename FloatT>
void run_register_fused_decompress(benchmark::State& state, const BenchmarkCase& benchmark_case) {
    static_assert(std::is_same_v<FloatT, float> || std::is_same_v<FloatT, double>);
    const auto workload = case_workload<FloatT>(benchmark_case);
    if (!workload || benchmark_case.fusion_backend == nullptr) {
        state.SkipWithError("invalid register-fused decompression benchmark workload");
        return;
    }
    const auto& descriptor = *benchmark_case.fusion_backend;
    if (!pernix::internal::dispatch_registry::fusion_backend_available(descriptor.backend)) {
        state.SkipWithError("register-fused decompression backend is unavailable at runtime");
        return;
    }

    AlignedBuffer<u8> input(static_cast<std::size_t>(workload->compressed_bytes));
    AlignedBuffer<FloatT> output(static_cast<std::size_t>(workload->values));
    if (!validation::fill_packed_dataset(input.span(), benchmark_case.bit_width, benchmark_case.block_bytes, workload->blocks,
                                         benchmark_case.seed, benchmark_case.distribution)) {
        state.SkipWithError("register-fused decompression dataset generation failed");
        return;
    }
    const bool sign_values   = benchmark_case.sign_mode == validation::SignMode::Signed;
    const FloatT scale       = FloatT{1} / static_cast<FloatT>(validation::signed_maximum(benchmark_case.bit_width));
    const auto single_kernel = [&](const u8* source, FloatT* destination, const u32 blocks) {
        if constexpr (std::is_same_v<FloatT, float>)
            return descriptor.decompress_f32(benchmark_case.bit_width, benchmark_case.block_bytes, source, scale, destination, blocks,
                                             sign_values);
        else
            return descriptor.decompress_f64(benchmark_case.bit_width, benchmark_case.block_bytes, source, scale, destination, blocks,
                                             sign_values);
    };

    std::vector<FloatT> expected(static_cast<std::size_t>(workload->values_per_block));
    std::vector<FloatT> actual(static_cast<std::size_t>(workload->values_per_block));
    const auto first_input  = std::span<const u8>(input.data(), benchmark_case.block_bytes);
    const auto first_output = std::span<FloatT>(actual.data(), actual.size());
    PipelineReport preflight_report{};
    const auto preflight_status =
        benchmark_case.measurement_mode == MeasurementMode::Api
            ? pernix::detail::run_fused_decompress<FloatT>(descriptor.backend, benchmark_case.bit_width,
                                                           benchmark_case.block_bytes, first_input, scale, first_output, 1,
                                                           sign_values, execution::Sequential{}, &preflight_report)
            : single_kernel(first_input.data(), first_output.data(), 1);
    if (preflight_status != PERNIX_STATUS_OK ||
        (benchmark_case.measurement_mode == MeasurementMode::Api && (preflight_report.actual != pernix::PipelineStrategy::Fused ||
                                                                     preflight_report.fallback != pernix::PipelineFallbackReason::None)) ||
        !validation::dequantize_oracle<FloatT>(first_input, benchmark_case.bit_width, benchmark_case.block_bytes, 1, scale, sign_values,
                                               expected) ||
        actual != expected) {
        state.SkipWithError("register-fused decompression preflight disagrees with the independent oracle");
        return;
    }

    PipelineReport last_pipeline_report{pernix::PipelineStrategy::Fused, pernix::PipelineStrategy::Fused,
                                        pernix::PipelineFallbackReason::None, preflight_report.execution};
    const auto invoke_batch = [&](const std::uint64_t first, const std::uint64_t count) -> int {
        const auto byte_offset  = static_cast<std::size_t>(first * benchmark_case.block_bytes);
        const auto value_offset = static_cast<std::size_t>(first * workload->values_per_block);
        const auto bytes        = static_cast<std::size_t>(count * benchmark_case.block_bytes);
        const auto values       = static_cast<std::size_t>(count * workload->values_per_block);
        if (benchmark_case.measurement_mode == MeasurementMode::Kernel)
            return single_kernel(input.data() + byte_offset, output.data() + value_offset, static_cast<u32>(count));
        return pernix::detail::run_fused_decompress<FloatT>(
            descriptor.backend, benchmark_case.bit_width, benchmark_case.block_bytes,
            std::span<const u8>(input.data() + byte_offset, bytes), scale,
            std::span<FloatT>(output.data() + value_offset, values), static_cast<u32>(count), sign_values,
            execution::Sequential{}, &last_pipeline_report);
    };
    const auto invoke_single = [&] {
        return invoke_batch(0, 1);
    };
    auto invoke_parallel_api = [&](auto policy, execution::Report* report) -> int {
        const auto status =
            pernix::detail::run_fused_decompress<FloatT>(descriptor.backend, benchmark_case.bit_width, benchmark_case.block_bytes,
                                                         input.span(), scale, output.span(), workload->blocks, sign_values, policy,
                                                         &last_pipeline_report);
        if (report != nullptr)
            *report = last_pipeline_report.execution;
        return status;
    };
    stage_support::execute(state, benchmark_case, *workload, invoke_single, invoke_batch, invoke_parallel_api, output.data());
    state.counters["pipeline_requested_strategy"] = static_cast<unsigned>(pernix::PipelineStrategy::Fused);
    state.counters["pipeline_actual_strategy"]    = static_cast<unsigned>(last_pipeline_report.actual);
    state.counters["pipeline_fallback_reason"]    = static_cast<unsigned>(last_pipeline_report.fallback);
}
}  // namespace pernix::benchmarks

#endif  // PERNIX_BENCHMARKS_OPERATIONS_REGISTER_FUSED_PIPELINE_HPP
