#include "common/runners.hpp"

#include "operations/unpack.hpp"

namespace pernix::benchmarks {
void run_unpack_case(benchmark::State& state, const BenchmarkCase& benchmark_case) {
    run_unpack(state, benchmark_case);
}
}  // namespace pernix::benchmarks
