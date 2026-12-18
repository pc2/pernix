#ifndef PERNIX_BENCHMARKS_COMMON_METRICS_HPP
#define PERNIX_BENCHMARKS_COMMON_METRICS_HPP

#include <cstdint>

#include <benchmark/benchmark.h>
#include <validation/metrics.hpp>

namespace pernix::benchmarks {
inline void add_counters(benchmark::State& state, const validation::Workload& workload, const unsigned requested_threads,
                         const unsigned actual_threads, const validation::Operation operation) {
    using Counter             = benchmark::Counter;
    const double values       = static_cast<double>(workload.values);
    const double blocks       = static_cast<double>(workload.blocks);
    constexpr double gibibyte = 1073741824.0;
    state.SetItemsProcessed(static_cast<std::int64_t>(workload.values) * state.iterations());

    state.counters["values_per_second"] = Counter(values, Counter::kIsIterationInvariantRate);
    const bool chunked_stage = operation == validation::Operation::Quantize || operation == validation::Operation::Dequantize;
    state.counters[chunked_stage ? "chunks_per_second" : "blocks_per_second"] =
        Counter(blocks, Counter::kIsIterationInvariantRate);
    state.counters["ns_per_value"] = Counter(values / 1.0e9, Counter::kIsIterationInvariantRate | Counter::kInvert);
    if (!chunked_stage) {
        state.counters["ns_per_block"] = Counter(blocks / 1.0e9, Counter::kIsIterationInvariantRate | Counter::kInvert);
    }
    state.counters["logical_GiB_per_second"] =
        Counter(static_cast<double>(workload.logical_bytes) / gibibyte, Counter::kIsIterationInvariantRate);
    state.counters["uncompressed_GiB_per_second"] =
        Counter(static_cast<double>(workload.logical_bytes) / gibibyte, Counter::kIsIterationInvariantRate);
    state.counters["compressed_GiB_per_second"] =
        Counter(static_cast<double>(workload.compressed_bytes) / gibibyte, Counter::kIsIterationInvariantRate);
    state.counters["input_GiB_per_second"] =
        Counter(static_cast<double>(workload.input_bytes) / gibibyte, Counter::kIsIterationInvariantRate);
    state.counters["output_GiB_per_second"] =
        Counter(static_cast<double>(workload.output_bytes) / gibibyte, Counter::kIsIterationInvariantRate);
    if (!chunked_stage) {
        state.counters["actual_compression_ratio"] = Counter(workload.compressed_bytes == 0
                                                           ? 0.0
                                                           : static_cast<double>(workload.logical_bytes) /
                                                                 static_cast<double>(workload.compressed_bytes));
        // Retained as a compatibility alias for existing result parsers.
        state.counters["compression_ratio"] = state.counters["actual_compression_ratio"];
    }
    state.counters["values_per_iteration"]        = Counter(values);
    state.counters["blocks_per_iteration"]        = Counter(blocks);
    state.counters["logical_bytes_per_iteration"] = Counter(static_cast<double>(workload.logical_bytes));
    state.counters["uncompressed_bytes_per_iteration"] = Counter(static_cast<double>(workload.logical_bytes));
    state.counters["compressed_bytes_per_iteration"] = Counter(static_cast<double>(workload.compressed_bytes));
    state.counters["input_bytes_per_iteration"]   = Counter(static_cast<double>(workload.input_bytes));
    state.counters["output_bytes_per_iteration"]  = Counter(static_cast<double>(workload.output_bytes));
    state.counters["buffer_footprint_bytes"]      = Counter(static_cast<double>(workload.buffer_footprint_bytes));
    state.counters["requested_threads"]           = Counter(requested_threads);
    state.counters["actual_threads"]              = Counter(actual_threads);
}
}  // namespace pernix::benchmarks

#endif  // PERNIX_BENCHMARKS_COMMON_METRICS_HPP
