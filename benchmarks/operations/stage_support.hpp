#ifndef PERNIX_BENCHMARKS_OPERATIONS_STAGE_SUPPORT_HPP
#define PERNIX_BENCHMARKS_OPERATIONS_STAGE_SUPPORT_HPP

#include <pernix/pernix.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>

#include <benchmark/benchmark.h>
#include <validation/metrics.hpp>

#include "../common/benchmark_case.hpp"
#include "../common/metrics.hpp"

namespace pernix::benchmarks::stage_support {
template <typename FloatT>
using QuantizeFunction = pernix_status (*)(std::span<const FloatT>, FloatT, std::span<detail::SignedQuantizedValue>);
template <typename FloatT>
using QuantizeParallelFunction = pernix_status (*)(std::span<const FloatT>, FloatT, std::span<detail::SignedQuantizedValue>,
                                                   execution::OpenMP, execution::Report*);
template <typename FloatT>
using QuantizeSequentialFunction = pernix_status (*)(std::span<const FloatT>, FloatT, std::span<detail::SignedQuantizedValue>,
                                                     execution::Sequential, execution::Report*);

template <typename FloatT>
using DequantizeSignedFunction = pernix_status (*)(std::span<const detail::SignedQuantizedValue>, FloatT, std::span<FloatT>);

template <typename FloatT>
using DequantizeUnsignedFunction = pernix_status (*)(std::span<const detail::RawPackedValue>, FloatT, std::span<FloatT>);
template <typename FloatT, typename IntegerT>
using DequantizeParallelFunction = pernix_status (*)(std::span<const IntegerT>, FloatT, std::span<FloatT>, execution::OpenMP,
                                                     execution::Report*);
template <typename FloatT, typename IntegerT>
using DequantizeSequentialFunction = pernix_status (*)(std::span<const IntegerT>, FloatT, std::span<FloatT>, execution::Sequential,
                                                       execution::Report*);

template <typename IntegerT>
using PackFunction = pernix_status (*)(std::span<const IntegerT>, std::span<u8>);

template <typename IntegerT>
using PackBatchFunction = pernix_status (*)(std::span<const IntegerT>, std::span<u8>, u32);
template <typename IntegerT>
using PackParallelFunction = pernix_status (*)(std::span<const IntegerT>, std::span<u8>, u32, execution::OpenMP, execution::Report*);
template <typename IntegerT>
using PackSequentialFunction = pernix_status (*)(std::span<const IntegerT>, std::span<u8>, u32, execution::Sequential, execution::Report*);

using UnpackFunction      = pernix_status (*)(std::span<const u8>, std::span<detail::RawPackedValue>);
using UnpackBatchFunction = pernix_status (*)(std::span<const u8>, std::span<detail::RawPackedValue>, u32);
using UnpackParallelFunction = pernix_status (*)(std::span<const u8>, std::span<detail::RawPackedValue>, u32,
                                                 execution::OpenMP, execution::Report*);
using UnpackSequentialFunction = pernix_status (*)(std::span<const u8>, std::span<detail::RawPackedValue>, u32,
                                                   execution::Sequential, execution::Report*);

template <typename FloatT>
struct UnaryFloatStage {
    QuantizeFunction<FloatT> kernel;
    QuantizeFunction<FloatT> api;
    QuantizeParallelFunction<FloatT> parallel_api;
    QuantizeSequentialFunction<FloatT> sequential_api;
};

template <typename FloatT>
struct DequantizeStages {
    DequantizeSignedFunction<FloatT> signed_kernel;
    DequantizeSignedFunction<FloatT> signed_api;
    DequantizeUnsignedFunction<FloatT> unsigned_kernel;
    DequantizeUnsignedFunction<FloatT> unsigned_api;
    DequantizeParallelFunction<FloatT, detail::SignedQuantizedValue> signed_parallel_api;
    DequantizeParallelFunction<FloatT, detail::RawPackedValue> unsigned_parallel_api;
    DequantizeSequentialFunction<FloatT, detail::SignedQuantizedValue> signed_sequential_api;
    DequantizeSequentialFunction<FloatT, detail::RawPackedValue> unsigned_sequential_api;
};

template <typename IntegerT>
struct PackStages {
    PackFunction<IntegerT> single_kernel;
    PackFunction<IntegerT> single_api;
    PackBatchFunction<IntegerT> batch_kernel;
    PackBatchFunction<IntegerT> batch_api;
    PackParallelFunction<IntegerT> parallel_api;
    PackSequentialFunction<IntegerT> sequential_api;
};

struct UnpackStages {
    UnpackFunction single_kernel;
    UnpackFunction single_api;
    UnpackBatchFunction batch_kernel;
    UnpackBatchFunction batch_api;
    UnpackParallelFunction parallel_api;
    UnpackSequentialFunction sequential_api;
};

template <unsigned Bits, typename FloatT, typename BackendTag = backend::Scalar>
pernix_status quantize_kernel(const std::span<const FloatT> input, const FloatT inverse_scale,
                              const std::span<detail::SignedQuantizedValue> output) {
    detail::backend_implementation<BackendTag>::template quantize_unchecked<Bits>(input, inverse_scale, output);
    return PERNIX_STATUS_OK;
}

template <unsigned Bits, typename FloatT, typename BackendTag = backend::Scalar>
pernix_status quantize_api(const std::span<const FloatT> input, const FloatT inverse_scale,
                           const std::span<detail::SignedQuantizedValue> output) {
    return Quantizer<BackendTag, Bits, FloatT>::quantize(input, inverse_scale, output);
}

template <unsigned Bits, typename FloatT, typename Policy, typename BackendTag = backend::Scalar>
pernix_status quantize_parallel_api(const std::span<const FloatT> input, const FloatT inverse_scale,
                                   const std::span<detail::SignedQuantizedValue> output, const Policy policy,
                                   execution::Report* report) {
    return Quantizer<BackendTag, Bits, FloatT>::quantize(input, inverse_scale, output, policy, report);
}

template <unsigned Bits, typename FloatT, typename BackendTag = backend::Scalar>
pernix_status dequantize_signed_kernel(const std::span<const detail::SignedQuantizedValue> input, const FloatT scale,
                                      const std::span<FloatT> output) {
    detail::backend_implementation<BackendTag>::template dequantize_unchecked<Bits>(input, scale, output);
    return PERNIX_STATUS_OK;
}

template <unsigned Bits, typename FloatT, typename BackendTag = backend::Scalar>
pernix_status dequantize_signed_api(const std::span<const detail::SignedQuantizedValue> input, const FloatT scale,
                                   const std::span<FloatT> output) {
    return Dequantizer<BackendTag, Bits, FloatT>::template dequantize<detail::SignedQuantizedValue>(input, scale, output);
}

template <unsigned Bits, typename FloatT, typename BackendTag = backend::Scalar>
pernix_status dequantize_unsigned_kernel(const std::span<const detail::RawPackedValue> input, const FloatT scale,
                                        const std::span<FloatT> output) {
    detail::backend_implementation<BackendTag>::template dequantize_unchecked<Bits>(input, scale, output);
    return PERNIX_STATUS_OK;
}

template <unsigned Bits, typename FloatT, typename BackendTag = backend::Scalar>
pernix_status dequantize_unsigned_api(const std::span<const detail::RawPackedValue> input, const FloatT scale,
                                     const std::span<FloatT> output) {
    return Dequantizer<BackendTag, Bits, FloatT>::template dequantize<detail::RawPackedValue>(input, scale, output);
}

template <unsigned Bits, typename FloatT, typename IntegerT, typename Policy, typename BackendTag = backend::Scalar>
pernix_status dequantize_parallel_api(const std::span<const IntegerT> input, const FloatT scale, const std::span<FloatT> output,
                                     const Policy policy, execution::Report* report) {
    return Dequantizer<BackendTag, Bits, FloatT>::template dequantize<IntegerT>(input, scale, output, policy, report);
}

template <typename BackendTag, unsigned Bits, usize BlockBytes, typename IntegerT>
pernix_status pack_kernel(const std::span<const IntegerT> input, const std::span<u8> output) {
    detail::backend_implementation<BackendTag>::template pack_unchecked<Bits, BlockBytes>(input, output);
    return PERNIX_STATUS_OK;
}

template <typename BackendTag, unsigned Bits, usize BlockBytes, typename IntegerT>
pernix_status pack_api(const std::span<const IntegerT> input, const std::span<u8> output) {
    return Packer<BackendTag, Bits, BlockBytes, IntegerT>::pack(input, output);
}

template <typename BackendTag, unsigned Bits, usize BlockBytes, typename IntegerT>
pernix_status pack_blocks_kernel(const std::span<const IntegerT> input, const std::span<u8> output, const u32 blocks) {
    detail::backend_implementation<BackendTag>::template pack_blocks_unchecked<Bits, BlockBytes>(input, output, blocks);
    return PERNIX_STATUS_OK;
}

template <typename BackendTag, unsigned Bits, usize BlockBytes, typename IntegerT>
pernix_status pack_blocks_api(const std::span<const IntegerT> input, const std::span<u8> output, const u32 blocks) {
    return Packer<BackendTag, Bits, BlockBytes, IntegerT>::pack_blocks(input, output, blocks);
}

template <typename BackendTag, unsigned Bits, usize BlockBytes, typename IntegerT, typename Policy>
pernix_status pack_parallel_api(const std::span<const IntegerT> input, const std::span<u8> output, const u32 blocks,
                                const Policy policy, execution::Report* report) {
    return Packer<BackendTag, Bits, BlockBytes, IntegerT>::pack_blocks(input, output, blocks, policy, report);
}

template <typename BackendTag, unsigned Bits, usize BlockBytes>
pernix_status unpack_kernel(const std::span<const u8> input, const std::span<detail::RawPackedValue> output) {
    detail::backend_implementation<BackendTag>::template unpack_unchecked<Bits, BlockBytes>(input, output);
    return PERNIX_STATUS_OK;
}

template <typename BackendTag, unsigned Bits, usize BlockBytes>
pernix_status unpack_api(const std::span<const u8> input, const std::span<detail::RawPackedValue> output) {
    return Unpacker<BackendTag, Bits, BlockBytes>::unpack(input, output);
}

template <typename BackendTag, unsigned Bits, usize BlockBytes>
pernix_status unpack_blocks_kernel(const std::span<const u8> input, const std::span<detail::RawPackedValue> output, const u32 blocks) {
    detail::backend_implementation<BackendTag>::template unpack_blocks_unchecked<Bits, BlockBytes>(input, output, blocks);
    return PERNIX_STATUS_OK;
}

template <typename BackendTag, unsigned Bits, usize BlockBytes>
pernix_status unpack_blocks_api(const std::span<const u8> input, const std::span<detail::RawPackedValue> output, const u32 blocks) {
    return Unpacker<BackendTag, Bits, BlockBytes>::unpack_blocks(input, output, blocks);
}

template <typename BackendTag, unsigned Bits, usize BlockBytes, typename Policy>
pernix_status unpack_parallel_api(const std::span<const u8> input, const std::span<detail::RawPackedValue> output, const u32 blocks,
                                  const Policy policy, execution::Report* report) {
    return Unpacker<BackendTag, Bits, BlockBytes>::unpack_blocks(input, output, blocks, policy, report);
}

template <typename FloatT, typename BackendTag = backend::Scalar, std::size_t... Indices>
constexpr auto make_quantize_table(std::index_sequence<Indices...>) {
    return std::array<UnaryFloatStage<FloatT>, sizeof...(Indices)>{
        UnaryFloatStage<FloatT>{&quantize_kernel<static_cast<unsigned>(Indices + pernix::detail::min_bit_width), FloatT, BackendTag>,
                                &quantize_api<static_cast<unsigned>(Indices + pernix::detail::min_bit_width), FloatT, BackendTag>,
                                &quantize_parallel_api<static_cast<unsigned>(Indices + pernix::detail::min_bit_width), FloatT, execution::OpenMP, BackendTag>,
                                &quantize_parallel_api<static_cast<unsigned>(Indices + pernix::detail::min_bit_width), FloatT, execution::Sequential, BackendTag>}...};
}

template <typename FloatT, typename BackendTag = backend::Scalar>
const UnaryFloatStage<FloatT>* select_quantize(const u8 bit_width) noexcept {
    static constexpr auto table = make_quantize_table<FloatT, BackendTag>(
        std::make_index_sequence<pernix::detail::supported_bit_width_count>{});
    return bit_width >= 1 && bit_width <= table.size() ? &table[bit_width - 1U] : nullptr;
}

template <typename FloatT, typename BackendTag = backend::Scalar, std::size_t... Indices>
constexpr auto make_dequantize_table(std::index_sequence<Indices...>) {
    return std::array<DequantizeStages<FloatT>, sizeof...(Indices)>{
        DequantizeStages<FloatT>{&dequantize_signed_kernel<static_cast<unsigned>(Indices + pernix::detail::min_bit_width), FloatT, BackendTag>,
                                 &dequantize_signed_api<static_cast<unsigned>(Indices + pernix::detail::min_bit_width), FloatT, BackendTag>,
                                 &dequantize_unsigned_kernel<static_cast<unsigned>(Indices + pernix::detail::min_bit_width), FloatT, BackendTag>,
                                 &dequantize_unsigned_api<static_cast<unsigned>(Indices + pernix::detail::min_bit_width), FloatT, BackendTag>,
                                 &dequantize_parallel_api<static_cast<unsigned>(Indices + pernix::detail::min_bit_width), FloatT, detail::SignedQuantizedValue, execution::OpenMP, BackendTag>,
                                 &dequantize_parallel_api<static_cast<unsigned>(Indices + pernix::detail::min_bit_width), FloatT, detail::RawPackedValue, execution::OpenMP, BackendTag>,
                                 &dequantize_parallel_api<static_cast<unsigned>(Indices + pernix::detail::min_bit_width), FloatT, detail::SignedQuantizedValue, execution::Sequential, BackendTag>,
                                 &dequantize_parallel_api<static_cast<unsigned>(Indices + pernix::detail::min_bit_width), FloatT, detail::RawPackedValue, execution::Sequential, BackendTag>}...};
}

template <typename FloatT, typename BackendTag = backend::Scalar>
const DequantizeStages<FloatT>* select_dequantize(const u8 bit_width) noexcept {
    static constexpr auto table = make_dequantize_table<FloatT, BackendTag>(
        std::make_index_sequence<pernix::detail::supported_bit_width_count>{});
    return bit_width >= 1 && bit_width <= table.size() ? &table[bit_width - 1U] : nullptr;
}

template <typename BackendTag, typename IntegerT, usize BlockBytes, std::size_t... Indices>
constexpr auto make_pack_table(std::index_sequence<Indices...>) {
    return std::array<PackStages<IntegerT>, sizeof...(Indices)>{
        PackStages<IntegerT>{&pack_kernel<BackendTag, static_cast<unsigned>(Indices + pernix::detail::min_bit_width), BlockBytes, IntegerT>,
                             &pack_api<BackendTag, static_cast<unsigned>(Indices + pernix::detail::min_bit_width), BlockBytes, IntegerT>,
                             &pack_blocks_kernel<BackendTag, static_cast<unsigned>(Indices + pernix::detail::min_bit_width), BlockBytes, IntegerT>,
                             &pack_blocks_api<BackendTag, static_cast<unsigned>(Indices + pernix::detail::min_bit_width), BlockBytes, IntegerT>,
                             &pack_parallel_api<BackendTag, static_cast<unsigned>(Indices + pernix::detail::min_bit_width), BlockBytes, IntegerT,
                                                execution::OpenMP>,
                             &pack_parallel_api<BackendTag, static_cast<unsigned>(Indices + pernix::detail::min_bit_width), BlockBytes, IntegerT,
                                                execution::Sequential>}...};
}

template <typename BackendTag, typename IntegerT, usize BlockBytes>
const PackStages<IntegerT>* select_pack_width(const u8 bit_width) noexcept {
    static constexpr auto table = make_pack_table<BackendTag, IntegerT, BlockBytes>(
        std::make_index_sequence<pernix::detail::supported_bit_width_count>{});
    return bit_width >= 1 && bit_width <= table.size() ? &table[bit_width - 1U] : nullptr;
}

template <typename BackendTag, usize BlockBytes, std::size_t... Indices>
constexpr auto make_unpack_table(std::index_sequence<Indices...>) {
    return std::array<UnpackStages, sizeof...(Indices)>{
        UnpackStages{&unpack_kernel<BackendTag, static_cast<unsigned>(Indices + pernix::detail::min_bit_width), BlockBytes>,
                     &unpack_api<BackendTag, static_cast<unsigned>(Indices + pernix::detail::min_bit_width), BlockBytes>,
                     &unpack_blocks_kernel<BackendTag, static_cast<unsigned>(Indices + pernix::detail::min_bit_width), BlockBytes>,
                     &unpack_blocks_api<BackendTag, static_cast<unsigned>(Indices + pernix::detail::min_bit_width), BlockBytes>,
                     &unpack_parallel_api<BackendTag, static_cast<unsigned>(Indices + pernix::detail::min_bit_width), BlockBytes, execution::OpenMP>,
                     &unpack_parallel_api<BackendTag, static_cast<unsigned>(Indices + pernix::detail::min_bit_width), BlockBytes, execution::Sequential>}...};
}

template <typename BackendTag, usize BlockBytes>
const UnpackStages* select_unpack_width(const u8 bit_width) noexcept {
    static constexpr auto table = make_unpack_table<BackendTag, BlockBytes>(
        std::make_index_sequence<pernix::detail::supported_bit_width_count>{});
    return bit_width >= 1 && bit_width <= table.size() ? &table[bit_width - 1U] : nullptr;
}

template <typename BackendTag, typename IntegerT>
const PackStages<IntegerT>* select_pack(const u8 bit_width, const u32 block_bytes) noexcept {
    const std::size_t index = pernix::detail::block_size_index(block_bytes);
    if (index >= pernix::detail::supported_block_size_count) return nullptr;
    static constexpr auto selectors = pernix::detail::make_compile_time_table<pernix::detail::supported_block_size_count>(
        []<std::size_t Index> {
            return &select_pack_width<BackendTag, IntegerT, pernix::detail::block_size_from_index(Index)>;
        });
    return selectors[index](bit_width);
}

template <typename BackendTag>
inline const UnpackStages* select_unpack(const u8 bit_width, const u32 block_bytes) noexcept {
    const std::size_t index = pernix::detail::block_size_index(block_bytes);
    if (index >= pernix::detail::supported_block_size_count) return nullptr;
    static constexpr auto selectors = pernix::detail::make_compile_time_table<pernix::detail::supported_block_size_count>(
        []<std::size_t Index> {
            return &select_unpack_width<BackendTag, pernix::detail::block_size_from_index(Index)>;
        });
    return selectors[index](bit_width);
}

template <typename SingleCall, typename RangeCall, typename ParallelApiCall>
void execute(benchmark::State& state, const BenchmarkCase& benchmark_case, const validation::Workload& workload,
             SingleCall&& single_call, RangeCall&& range_call, ParallelApiCall&& parallel_api_call, const void* output) {
    execution::Report report;
    const execution::OpenMP policy{.threads = benchmark_case.requested_threads,
                                    .min_bytes_per_thread = benchmark_case.min_bytes_per_thread,
                                    .force_parallel = benchmark_case.force_parallel};
    auto invoke = [&]() -> int {
        if (benchmark_case.execution_policy == validation::ExecutionPolicy::OpenMp) {
            if (benchmark_case.measurement_mode == MeasurementMode::Api) return parallel_api_call(policy, &report);
            return execution::execute_ranges(policy, workload.blocks, static_cast<std::size_t>(workload.logical_bytes / workload.blocks),
                                             [&](const execution::Range range) {
                return range_call(range.first, range.count);
            }, &report);
        }
        if (benchmark_case.explicit_sequential) {
            if (benchmark_case.measurement_mode == MeasurementMode::Api)
                return parallel_api_call(execution::Sequential{}, &report);
            return execution::execute_ranges(execution::Sequential{}, workload.blocks, 1, [&](const execution::Range range) {
                return range_call(range.first, range.count);
            }, &report);
        }
        report = {};
        return benchmark_case.size.single_block ? single_call() : range_call(0, workload.blocks);
    };
    const int warmup_status = invoke();
    if (warmup_status != 0) {
        state.SkipWithError("stage operation warm-up failed");
        return;
    }

    for (auto _ : state) {
        static_cast<void>(_);
        const int status = invoke();
        if (status != 0) {
            state.SkipWithError("stage operation returned a non-success status");
            break;
        }
        benchmark::DoNotOptimize(output);
        benchmark::ClobberMemory();
    }
    add_counters(state, workload,
                 benchmark_case.execution_policy == validation::ExecutionPolicy::OpenMp ? benchmark_case.requested_threads : 1,
                 report.actual_threads, benchmark_case.operation);
    state.counters["effective_openmp"] = report.effective == execution::EffectivePolicy::OpenMPExecution ? 1 : 0;
    state.counters["requested_openmp"] = benchmark_case.execution_policy == validation::ExecutionPolicy::OpenMp ? 1 : 0;
    state.counters["forced_openmp"] = benchmark_case.execution_policy == validation::ExecutionPolicy::OpenMp && policy.force_parallel ? 1 : 0;
    state.counters["fallback_reason"] = static_cast<unsigned>(report.fallback);
    state.counters["min_bytes_per_thread"] = static_cast<double>(policy.min_bytes_per_thread);
}
}  // namespace pernix::benchmarks::stage_support

#endif  // PERNIX_BENCHMARKS_OPERATIONS_STAGE_SUPPORT_HPP
