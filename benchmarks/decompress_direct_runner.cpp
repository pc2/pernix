#include "common/runners.hpp"

#include "operations/decompress.hpp"

namespace pernix::benchmarks {
void run_decompress_direct_f32(benchmark::State& state, const BenchmarkCase& benchmark_case) {
    run_decompress<float>(state, benchmark_case);
}
void run_decompress_direct_f64(benchmark::State& state, const BenchmarkCase& benchmark_case) {
    run_decompress<double>(state, benchmark_case);
}
}  // namespace pernix::benchmarks
