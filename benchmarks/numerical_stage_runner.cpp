#include "common/runners.hpp"

#include "operations/dequantize.hpp"
#include "operations/quantize.hpp"

namespace pernix::benchmarks {
void run_quantize_f32(benchmark::State& state, const BenchmarkCase& benchmark_case) {
    run_quantize<float>(state, benchmark_case);
}
void run_quantize_f64(benchmark::State& state, const BenchmarkCase& benchmark_case) {
    run_quantize<double>(state, benchmark_case);
}
void run_dequantize_f32(benchmark::State& state, const BenchmarkCase& benchmark_case) {
    if (benchmark_case.sign_mode == validation::SignMode::Signed) {
        run_dequantize<float, detail::SignedQuantizedValue>(state, benchmark_case);
    } else {
        run_dequantize<float, detail::RawPackedValue>(state, benchmark_case);
    }
}
void run_dequantize_f64(benchmark::State& state, const BenchmarkCase& benchmark_case) {
    if (benchmark_case.sign_mode == validation::SignMode::Signed) {
        run_dequantize<double, detail::SignedQuantizedValue>(state, benchmark_case);
    } else {
        run_dequantize<double, detail::RawPackedValue>(state, benchmark_case);
    }
}
}  // namespace pernix::benchmarks
