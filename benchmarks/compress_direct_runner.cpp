#include "common/runners.hpp"

#include "operations/compress.hpp"

namespace pernix::benchmarks {
void run_compress_direct_f32(benchmark::State& state, const BenchmarkCase& benchmark_case) {
    run_compress<float>(state, benchmark_case);
}
void run_compress_direct_f64(benchmark::State& state, const BenchmarkCase& benchmark_case) {
    run_compress<double>(state, benchmark_case);
}
}  // namespace pernix::benchmarks
