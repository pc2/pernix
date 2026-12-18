#include "common/runners.hpp"

#include "operations/staged_pipeline.hpp"

namespace pernix::benchmarks {
void run_compress_staged_f32(benchmark::State& state, const BenchmarkCase& benchmark_case) {
    run_staged_compress<float>(state, benchmark_case);
}
void run_compress_staged_f64(benchmark::State& state, const BenchmarkCase& benchmark_case) {
    run_staged_compress<double>(state, benchmark_case);
}
}  // namespace pernix::benchmarks
