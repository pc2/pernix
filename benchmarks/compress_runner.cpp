#include "common/runners.hpp"

namespace pernix::benchmarks {
void run_compress_f32(benchmark::State& state, const BenchmarkCase& benchmark_case) {
    switch (benchmark_case.pipeline_strategy) {
        case PipelineStrategy::RegisterFused: run_compress_fused_f32(state, benchmark_case); return;
        case PipelineStrategy::Staged: run_compress_staged_f32(state, benchmark_case); return;
        case PipelineStrategy::Fused: run_compress_direct_f32(state, benchmark_case); return;
    }
    state.SkipWithError("unknown compression pipeline strategy");
}
void run_compress_f64(benchmark::State& state, const BenchmarkCase& benchmark_case) {
    switch (benchmark_case.pipeline_strategy) {
        case PipelineStrategy::RegisterFused: run_compress_fused_f64(state, benchmark_case); return;
        case PipelineStrategy::Staged: run_compress_staged_f64(state, benchmark_case); return;
        case PipelineStrategy::Fused: run_compress_direct_f64(state, benchmark_case); return;
    }
    state.SkipWithError("unknown compression pipeline strategy");
}
}  // namespace pernix::benchmarks
