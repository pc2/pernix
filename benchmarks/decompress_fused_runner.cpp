#include "common/runners.hpp"

#include "operations/register_fused_pipeline.hpp"

namespace pernix::benchmarks {
void run_decompress_fused_f32(benchmark::State& state, const BenchmarkCase& benchmark_case) {
    run_register_fused_decompress<float>(state, benchmark_case);
}
void run_decompress_fused_f64(benchmark::State& state, const BenchmarkCase& benchmark_case) {
    run_register_fused_decompress<double>(state, benchmark_case);
}
}  // namespace pernix::benchmarks
