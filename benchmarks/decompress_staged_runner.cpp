#include "common/runners.hpp"

#include "operations/staged_pipeline.hpp"

namespace pernix::benchmarks {
void run_decompress_staged_f32(benchmark::State& state, const BenchmarkCase& benchmark_case) {
    run_staged_decompress<float>(state, benchmark_case);
}
void run_decompress_staged_f64(benchmark::State& state, const BenchmarkCase& benchmark_case) {
    run_staged_decompress<double>(state, benchmark_case);
}
}  // namespace pernix::benchmarks
