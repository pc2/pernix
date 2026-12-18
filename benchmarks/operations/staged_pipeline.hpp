#ifndef PERNIX_BENCHMARKS_OPERATIONS_STAGED_PIPELINE_HPP
#define PERNIX_BENCHMARKS_OPERATIONS_STAGED_PIPELINE_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <vector>

#include <benchmark/benchmark.h>
#include <pernix/pernix.hpp>
#include <validation/datasets.hpp>
#include <validation/oracle.hpp>

#include "../common/benchmark_case.hpp"
#include "../common/buffers.hpp"
#include "stage_support.hpp"

namespace pernix::benchmarks {
namespace staged_benchmark_detail {

inline pernix::StageBackend numerical_backend(const BenchmarkCase& benchmark_case) noexcept {
    return benchmark_case.stage_backend == nullptr ? pernix::StageBackend::Scalar
                                                    : benchmark_case.stage_backend->backend;
}

inline pernix::StageBackend integer_backend(const BenchmarkCase& benchmark_case) noexcept {
    return benchmark_case.stage_backend_secondary == nullptr ? pernix::StageBackend::Scalar
                                                              : benchmark_case.stage_backend_secondary->backend;
}

inline pernix_status resolve(const BenchmarkCase& benchmark_case, pernix::RuntimePipelineDispatcher& dispatcher,
                             pernix::detail::RuntimeStageFunctions& stages) noexcept {
    pernix::RuntimePipelineRequest request{};
    request.bit_width = benchmark_case.bit_width;
    request.block_bytes = benchmark_case.block_bytes;
    request.numerical_backend = numerical_backend(benchmark_case);
    request.integer_backend = integer_backend(benchmark_case);
    request.strategy = pernix::PipelineStrategy::Staged;

    const auto pipeline_status = pernix::RuntimePipelineDispatcher::create(request, dispatcher);
    if (pipeline_status != PERNIX_STATUS_OK) return pipeline_status;
    return pernix::detail::resolve_runtime_stage_functions(request.numerical_backend, request.integer_backend,
                                                            request.bit_width, request.block_bytes, &stages);
}

template <typename FloatT>
int compress_kernel_range(const pernix::detail::RuntimeStageFunctions& stages, const std::span<const FloatT> input,
                          const FloatT inverse_scale, const std::span<::u8> output,
                          const std::size_t values_per_block, const std::uint32_t block_bytes,
                          const std::uint64_t first_block, const std::uint64_t block_count) noexcept {
    alignas(64) std::array<pernix::detail::SignedQuantizedValue, 1024U * 8U> quantized{};
    for (std::uint64_t block = first_block; block < first_block + block_count; ++block) {
        const auto value_offset = static_cast<std::size_t>(block) * values_per_block;
        const auto byte_offset = static_cast<std::size_t>(block) * block_bytes;
        const auto values = input.subspan(value_offset, values_per_block);
        const auto packed = output.subspan(byte_offset, block_bytes);
        const std::span<pernix::detail::SignedQuantizedValue> quantized_values(quantized.data(), values_per_block);
        if constexpr (std::is_same_v<FloatT, float>) stages.quantize_f32(values, inverse_scale, quantized_values);
        else stages.quantize_f64(values, inverse_scale, quantized_values);
        stages.pack(quantized_values, packed, 1, block_bytes);
    }
    return PERNIX_STATUS_OK;
}

inline pernix::detail::SignedQuantizedValue sign_extend(const pernix::detail::RawPackedValue value,
                                                         const std::uint8_t bits) noexcept {
    if (bits == 1) return static_cast<pernix::detail::SignedQuantizedValue>(value & 1U);
    const std::uint32_t mask = bits == 32 ? 0xFFFFFFFFU : (std::uint32_t{1} << bits) - 1U;
    const std::uint32_t masked = value & mask;
    const std::uint32_t sign_bit = std::uint32_t{1} << (bits - 1U);
    const std::int64_t extended = (masked & sign_bit) != 0
                                      ? static_cast<std::int64_t>(masked) - (std::int64_t{1} << bits)
                                      : static_cast<std::int64_t>(masked);
    return static_cast<pernix::detail::SignedQuantizedValue>(extended);
}

template <typename FloatT>
int decompress_kernel_range(const pernix::detail::RuntimeStageFunctions& stages, const std::span<const ::u8> input,
                            const FloatT scale, const std::span<FloatT> output, const std::size_t values_per_block,
                            const std::uint8_t bit_width, const std::uint32_t block_bytes, const bool signed_values,
                            const std::uint64_t first_block, const std::uint64_t block_count) noexcept {
    alignas(64) std::array<pernix::detail::RawPackedValue, 1024U * 8U> raw{};
    alignas(64) std::array<pernix::detail::SignedQuantizedValue, 1024U * 8U> signed_data{};
    for (std::uint64_t block = first_block; block < first_block + block_count; ++block) {
        const auto byte_offset = static_cast<std::size_t>(block) * block_bytes;
        const auto value_offset = static_cast<std::size_t>(block) * values_per_block;
        const auto packed = input.subspan(byte_offset, block_bytes);
        const auto values = output.subspan(value_offset, values_per_block);
        const std::span<pernix::detail::RawPackedValue> raw_values(raw.data(), values_per_block);
        stages.unpack(packed, raw_values, 1, block_bytes);
        if (signed_values) {
            for (std::size_t index = 0; index < values_per_block; ++index)
                signed_data[index] = sign_extend(raw[index], bit_width);
            const std::span<const pernix::detail::SignedQuantizedValue> signed_values_view(signed_data.data(), values_per_block);
            if constexpr (std::is_same_v<FloatT, float>) stages.dequantize_signed_f32(signed_values_view, scale, values);
            else stages.dequantize_signed_f64(signed_values_view, scale, values);
        } else if constexpr (std::is_same_v<FloatT, float>) {
            stages.dequantize_raw_f32(raw_values, scale, values);
        } else {
            stages.dequantize_raw_f64(raw_values, scale, values);
        }
    }
    return PERNIX_STATUS_OK;
}

template <typename FloatT, typename Policy>
int compress_runtime_api(const pernix::RuntimePipelineDispatcher& dispatcher, const std::span<const FloatT> input,
                         const FloatT inverse_scale, const std::span<::u8> output, const std::uint32_t blocks,
                         const Policy policy, pernix::RuntimePipelineReport* report) {
    return dispatcher.compress_blocks(input, inverse_scale, output, blocks, policy, report);
}

template <typename FloatT, typename Policy>
int decompress_runtime_api(const pernix::RuntimePipelineDispatcher& dispatcher, const std::span<const ::u8> input,
                           const FloatT scale, const std::span<FloatT> output, const std::uint32_t blocks,
                           const bool signed_values, const Policy policy, pernix::RuntimePipelineReport* report) {
    return dispatcher.decompress_blocks(input, scale, output, blocks, signed_values, policy, report);
}

}  // namespace staged_benchmark_detail

template <typename FloatT>
void run_staged_compress(benchmark::State& state, const BenchmarkCase& benchmark_case) {
    static_assert(std::is_same_v<FloatT, float> || std::is_same_v<FloatT, double>);
    const auto workload = case_workload<FloatT>(benchmark_case);
    if (!workload) {
        state.SkipWithError("invalid staged compression benchmark workload");
        return;
    }

    AlignedBuffer<FloatT> input(static_cast<std::size_t>(workload->values));
    AlignedBuffer<::u8> output(static_cast<std::size_t>(workload->compressed_bytes));
    if (!validation::fill_float_dataset<FloatT>(input.span(), benchmark_case.bit_width, benchmark_case.seed,
                                                 benchmark_case.distribution)) {
        state.SkipWithError("staged compression dataset generation failed");
        return;
    }

    pernix::RuntimePipelineDispatcher dispatcher;
    pernix::detail::RuntimeStageFunctions stages{};
    if (staged_benchmark_detail::resolve(benchmark_case, dispatcher, stages) != PERNIX_STATUS_OK) {
        state.SkipWithError("staged compression selector could not resolve the advertised stage pair");
        return;
    }

    const FloatT inverse_scale = static_cast<FloatT>(validation::signed_maximum(benchmark_case.bit_width));
    AlignedBuffer<::u8> guarded_output(static_cast<std::size_t>(benchmark_case.block_bytes) + 32U);
    std::fill(guarded_output.span().begin(), guarded_output.span().end(), ::u8{0xa5});
    std::vector<::u8> expected(benchmark_case.block_bytes, 0);
    const auto first_input = std::span<const FloatT>(input.data(), static_cast<std::size_t>(workload->values_per_block));
    const auto first_output = std::span<::u8>(guarded_output.data(), benchmark_case.block_bytes);
    pernix::RuntimePipelineReport last_pipeline_report{};
    const bool api_mode = benchmark_case.measurement_mode == MeasurementMode::Api;
    const int preflight_status = api_mode
        ? dispatcher.compress_blocks(first_input, inverse_scale, first_output, 1, &last_pipeline_report)
        : staged_benchmark_detail::compress_kernel_range(stages, first_input, inverse_scale, first_output,
                                                          static_cast<std::size_t>(workload->values_per_block),
                                                          benchmark_case.block_bytes, 0, 1);
    if (preflight_status != PERNIX_STATUS_OK ||
        !std::all_of(guarded_output.span().begin() + benchmark_case.block_bytes, guarded_output.span().end(),
                     [](const ::u8 byte) { return byte == 0xa5; }) ||
        !validation::compress_oracle<FloatT>(first_input, benchmark_case.bit_width, benchmark_case.block_bytes,
                                              inverse_scale, expected) ||
        !std::equal(first_output.begin(), first_output.end(), expected.begin())) {
        state.SkipWithError("staged compression preflight disagrees with the independent bit-level oracle or crossed its output boundary");
        return;
    }

    const auto invoke_batch = [&](const std::uint64_t first, const std::uint64_t count) -> int {
        const auto input_offset = static_cast<std::size_t>(first * workload->values_per_block);
        const auto input_count = static_cast<std::size_t>(count * workload->values_per_block);
        const auto output_offset = static_cast<std::size_t>(first * benchmark_case.block_bytes);
        const auto output_count = static_cast<std::size_t>(count * benchmark_case.block_bytes);
        const auto source = std::span<const FloatT>(input.data() + input_offset, input_count);
        const auto destination = std::span<::u8>(output.data() + output_offset, output_count);
        if (api_mode) return dispatcher.compress_blocks(source, inverse_scale, destination, static_cast<std::uint32_t>(count),
                                                         &last_pipeline_report);
        return staged_benchmark_detail::compress_kernel_range(stages, source, inverse_scale, destination,
                                                               static_cast<std::size_t>(workload->values_per_block),
                                                               benchmark_case.block_bytes, 0, count);
    };
    const auto invoke_single = [&]() -> int {
        if (api_mode) return dispatcher.compress_blocks(first_input, inverse_scale,
                                                         std::span<::u8>(output.data(), benchmark_case.block_bytes),
                                                         1, &last_pipeline_report);
        return staged_benchmark_detail::compress_kernel_range(stages, first_input, inverse_scale,
                                                               std::span<::u8>(output.data(), benchmark_case.block_bytes),
                                                               static_cast<std::size_t>(workload->values_per_block),
                                                               benchmark_case.block_bytes, 0, 1);
    };
    const auto invoke_parallel_api = [&](auto policy, execution::Report* report) -> int {
        pernix::RuntimePipelineReport pipeline_report{};
        const auto status = staged_benchmark_detail::compress_runtime_api<FloatT, decltype(policy)>(
            dispatcher, std::span<const FloatT>(input.data(), input.size()), inverse_scale,
                                                                           output.span(), workload->blocks, policy,
                                                                           &pipeline_report);
        last_pipeline_report = pipeline_report;
        if (report != nullptr) *report = pipeline_report.execution;
        return status;
    };
    stage_support::execute(state, benchmark_case, *workload, invoke_single, invoke_batch, invoke_parallel_api, output.data());
    state.counters["actual_numerical_stage_backend"] = static_cast<unsigned>(stages.numerical_backend);
    state.counters["actual_integer_stage_backend"] = static_cast<unsigned>(stages.integer_backend);
}

template <typename FloatT>
void run_staged_decompress(benchmark::State& state, const BenchmarkCase& benchmark_case) {
    static_assert(std::is_same_v<FloatT, float> || std::is_same_v<FloatT, double>);
    const auto workload = case_workload<FloatT>(benchmark_case);
    if (!workload) {
        state.SkipWithError("invalid staged decompression benchmark workload");
        return;
    }

    AlignedBuffer<::u8> input(static_cast<std::size_t>(workload->compressed_bytes));
    AlignedBuffer<FloatT> output(static_cast<std::size_t>(workload->values));
    if (!validation::fill_packed_dataset(input.span(), benchmark_case.bit_width, benchmark_case.block_bytes,
                                         workload->blocks, benchmark_case.seed, benchmark_case.distribution)) {
        state.SkipWithError("staged decompression dataset generation failed");
        return;
    }

    pernix::RuntimePipelineDispatcher dispatcher;
    pernix::detail::RuntimeStageFunctions stages{};
    if (staged_benchmark_detail::resolve(benchmark_case, dispatcher, stages) != PERNIX_STATUS_OK) {
        state.SkipWithError("staged decompression selector could not resolve the advertised stage pair");
        return;
    }

    const bool signed_values = benchmark_case.sign_mode == validation::SignMode::Signed;
    const FloatT scale = FloatT{1} / static_cast<FloatT>(validation::signed_maximum(benchmark_case.bit_width));
    std::vector<FloatT> expected(static_cast<std::size_t>(workload->values_per_block));
    std::vector<FloatT> actual(static_cast<std::size_t>(workload->values_per_block));
    const auto first_input = std::span<const ::u8>(input.data(), benchmark_case.block_bytes);
    const auto first_output = std::span<FloatT>(actual.data(), actual.size());
    pernix::RuntimePipelineReport last_pipeline_report{};
    const bool api_mode = benchmark_case.measurement_mode == MeasurementMode::Api;
    const int preflight_status = api_mode
        ? dispatcher.decompress_blocks(first_input, scale, first_output, 1, signed_values, &last_pipeline_report)
        : staged_benchmark_detail::decompress_kernel_range(stages, first_input, scale, first_output,
                                                            static_cast<std::size_t>(workload->values_per_block),
                                                            benchmark_case.bit_width, benchmark_case.block_bytes,
                                                            signed_values, 0, 1);
    if (preflight_status != PERNIX_STATUS_OK ||
        !validation::dequantize_oracle<FloatT>(first_input, benchmark_case.bit_width, benchmark_case.block_bytes,
                                                1, scale, signed_values, expected) || actual != expected) {
        state.SkipWithError("staged decompression preflight disagrees with the independent numerical oracle");
        return;
    }

    const auto invoke_batch = [&](const std::uint64_t first, const std::uint64_t count) -> int {
        const auto input_offset = static_cast<std::size_t>(first * benchmark_case.block_bytes);
        const auto input_count = static_cast<std::size_t>(count * benchmark_case.block_bytes);
        const auto output_offset = static_cast<std::size_t>(first * workload->values_per_block);
        const auto value_count = static_cast<std::size_t>(count * workload->values_per_block);
        const auto source = std::span<const ::u8>(input.data() + input_offset, input_count);
        const auto destination = std::span<FloatT>(output.data() + output_offset, value_count);
        if (api_mode) return dispatcher.decompress_blocks(source, scale, destination, static_cast<std::uint32_t>(count),
                                                            signed_values, &last_pipeline_report);
        return staged_benchmark_detail::decompress_kernel_range(stages, source, scale, destination,
                                                                 static_cast<std::size_t>(workload->values_per_block),
                                                                 benchmark_case.bit_width, benchmark_case.block_bytes,
                                                                 signed_values, 0, count);
    };
    const auto invoke_single = [&]() -> int {
        if (api_mode) return dispatcher.decompress_blocks(first_input, scale,
                                                           std::span<FloatT>(output.data(),
                                                                             static_cast<std::size_t>(workload->values_per_block)),
                                                           1, signed_values, &last_pipeline_report);
        return staged_benchmark_detail::decompress_kernel_range(
            stages, first_input, scale,
            std::span<FloatT>(output.data(), static_cast<std::size_t>(workload->values_per_block)),
            static_cast<std::size_t>(workload->values_per_block), benchmark_case.bit_width,
            benchmark_case.block_bytes, signed_values, 0, 1);
    };
    const auto invoke_parallel_api = [&](auto policy, execution::Report* report) -> int {
        pernix::RuntimePipelineReport pipeline_report{};
        const auto status = staged_benchmark_detail::decompress_runtime_api<FloatT, decltype(policy)>(
            dispatcher, std::span<const ::u8>(input.data(), input.size()), scale, output.span(), workload->blocks,
            signed_values, policy, &pipeline_report);
        last_pipeline_report = pipeline_report;
        if (report != nullptr) *report = pipeline_report.execution;
        return status;
    };
    stage_support::execute(state, benchmark_case, *workload, invoke_single, invoke_batch, invoke_parallel_api, output.data());
    state.counters["actual_numerical_stage_backend"] = static_cast<unsigned>(stages.numerical_backend);
    state.counters["actual_integer_stage_backend"] = static_cast<unsigned>(stages.integer_backend);
}
}  // namespace pernix::benchmarks

#endif  // PERNIX_BENCHMARKS_OPERATIONS_STAGED_PIPELINE_HPP
