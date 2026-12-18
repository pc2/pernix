#include "common/runners.hpp"

#include "operations/register_fused_pipeline.hpp"

namespace pernix::benchmarks {
void run_compress_fused_f32(benchmark::State& state, const BenchmarkCase& benchmark_case) {
    run_register_fused_compress<float>(state, benchmark_case);
}
void run_compress_fused_f64(benchmark::State& state, const BenchmarkCase& benchmark_case) {
    run_register_fused_compress<double>(state, benchmark_case);
}
}  // namespace pernix::benchmarks
