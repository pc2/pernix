#include "common/runners.hpp"

#include "operations/pack.hpp"

namespace pernix::benchmarks {
void run_pack_signed(benchmark::State& state, const BenchmarkCase& benchmark_case) {
    run_pack<detail::SignedQuantizedValue>(state, benchmark_case);
}
}  // namespace pernix::benchmarks
