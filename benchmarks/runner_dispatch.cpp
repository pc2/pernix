#include "common/runners.hpp"

#include <validation/operations.hpp>

namespace pernix::benchmarks {
void run_benchmark_case(benchmark::State& state, const BenchmarkCase& benchmark_case) {
    const bool is_f64 = benchmark_case.value_type == validation::ValueType::Float64;
    switch (benchmark_case.operation) {
        case validation::Operation::Compress:
            if (is_f64) run_compress_f64(state, benchmark_case);
            else run_compress_f32(state, benchmark_case);
            return;
        case validation::Operation::Decompress:
            if (is_f64) run_decompress_f64(state, benchmark_case);
            else run_decompress_f32(state, benchmark_case);
            return;
        case validation::Operation::Quantize:
            if (is_f64) run_quantize_f64(state, benchmark_case);
            else run_quantize_f32(state, benchmark_case);
            return;
        case validation::Operation::Dequantize:
            if (is_f64) run_dequantize_f64(state, benchmark_case);
            else run_dequantize_f32(state, benchmark_case);
            return;
        case validation::Operation::Pack:
            if (benchmark_case.value_type == validation::ValueType::Signed32) run_pack_signed(state, benchmark_case);
            else run_pack_raw(state, benchmark_case);
            return;
        case validation::Operation::Unpack:
            run_unpack_case(state, benchmark_case);
            return;
    }
    state.SkipWithError("unknown benchmark operation");
}
}  // namespace pernix::benchmarks
