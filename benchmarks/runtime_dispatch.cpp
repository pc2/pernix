#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <benchmark/benchmark.h>
#include <pernix/pernix.hpp>
#include <validation/registry.hpp>

#include "common/benchmark_case.hpp"
#include "common/config.hpp"
#include "operations/runtime_pipeline.hpp"

namespace pernix::benchmarks {
namespace {
struct RegisteredCounter {
    std::size_t registered = 0;
};

std::string resolved_backend_pair(const pernix::RuntimePipelineDispatcher& dispatcher) {
    if (dispatcher.strategy() == pernix::PipelineStrategy::Fused) return std::string(dispatcher.implementation_name());
    const auto* numerical = pernix::internal::dispatch_registry::find_stage_backend(dispatcher.numerical_backend());
    const auto* integer = pernix::internal::dispatch_registry::find_stage_backend(dispatcher.integer_backend());
    if (numerical == nullptr || integer == nullptr) return "unknown-stage-pair";
    return std::string(numerical->name) + "+" + std::string(integer->name) + "/generic-staged";
}
}  // namespace

std::size_t register_runtime_dispatch_benchmarks(const Options& options) {
    if (options.bit_widths.empty() || options.block_sizes.empty() || options.sizes.empty()) return 0;
    const auto* scalar = validation::find_backend(pernix::Backend::Fallback);
    if (scalar == nullptr) return 0;

    const auto contains = [](const auto& values, const auto selected) {
        return std::find(values.begin(), values.end(), selected) != values.end();
    };
    const auto bits = static_cast<std::uint8_t>(contains(options.bit_widths, std::uint8_t{12}) ? 12U : options.bit_widths.front());
    const auto block_bytes = static_cast<std::uint32_t>(contains(options.block_sizes, std::uint32_t{128}) ? 128U : options.block_sizes.front());
    using StageBackend = pernix::internal::dispatch_registry::StageBackend;
    const auto* avx2 = pernix::internal::dispatch_registry::find_stage_backend(StageBackend::X86Avx2);
    const auto* bmi2 = pernix::internal::dispatch_registry::find_stage_backend(StageBackend::X86Bmi2);

    std::vector<std::pair<RuntimeSelection, PipelineStrategy>> selections{
        {RuntimeSelection::Automatic, PipelineStrategy::Staged}};
    if (avx2 != nullptr && bmi2 != nullptr) {
        selections.emplace_back(RuntimeSelection::Explicit, PipelineStrategy::Staged);
        selections.emplace_back(RuntimeSelection::Explicit, PipelineStrategy::RegisterFused);
    }

    RegisteredCounter registered;
    for (const auto [selection, strategy] : selections) {
        BenchmarkCase probe{scalar, validation::Operation::Compress, validation::ValueType::Float32,
                            validation::SignMode::NotApplicable, validation::ExecutionPolicy::Sequential,
                            MeasurementMode::Api, options.distribution, bits, block_bytes, options.sizes.front(),
                            options.seed, 1};
        probe.runtime_selection = selection;
        probe.pipeline_strategy = strategy;
        if (selection == RuntimeSelection::Explicit) {
            probe.stage_backend = avx2;
            probe.stage_backend_secondary = bmi2;
        }
        const auto request = runtime_pipeline_request(probe);
        pernix::RuntimePipelineDispatcher resolved;
        if (pernix::RuntimePipelineDispatcher::create(request, resolved) != PERNIX_STATUS_OK) continue;

        const auto actual_name = resolved_backend_pair(resolved);
        const std::string resolution_name = "cpu/runtime-dispatch/resolve/" +
            std::string(selection == RuntimeSelection::Automatic ? "automatic" : "explicit") + "/" +
            actual_name + "/bits:" + std::to_string(bits) + "/block:" +
            std::to_string(block_bytes);
        register_runtime_resolution_benchmark(registered, resolution_name, request);

        const auto operations = std::array{
            std::pair{validation::Operation::Compress, validation::SignMode::NotApplicable},
            std::pair{validation::Operation::Decompress, validation::SignMode::Signed},
            std::pair{validation::Operation::Decompress, validation::SignMode::Unsigned}};
        for (const auto [operation, sign_mode] : operations) {
            for (const auto size : options.sizes) {
                BenchmarkCase benchmark_case{scalar, operation, validation::ValueType::Float32, sign_mode,
                                             validation::ExecutionPolicy::Sequential, MeasurementMode::Api,
                                             options.distribution, bits, block_bytes, size, options.seed, 1};
                benchmark_case.runtime_selection = selection;
                benchmark_case.pipeline_strategy = strategy;
                benchmark_case.stage_backend = selection == RuntimeSelection::Explicit ? avx2 : nullptr;
                benchmark_case.stage_backend_secondary = selection == RuntimeSelection::Explicit ? bmi2 : nullptr;
                pernix::RuntimePipelineDispatcher preflight;
                if (pernix::RuntimePipelineDispatcher::create(runtime_pipeline_request(benchmark_case), preflight) != PERNIX_STATUS_OK)
                    continue;
                const auto name = benchmark_name(benchmark_case) + "/actual:" + resolved_backend_pair(preflight);
                auto* item = benchmark::RegisterBenchmark(name.c_str(), [benchmark_case](benchmark::State& state) {
                    run_runtime_pipeline<float>(state, benchmark_case);
                });
                item->UseRealTime()->Unit(benchmark::kNanosecond);
                ++registered.registered;
            }
        }
    }
    return registered.registered;
}
}  // namespace pernix::benchmarks
