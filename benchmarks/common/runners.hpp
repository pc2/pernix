#ifndef PERNIX_BENCHMARKS_COMMON_RUNNERS_HPP
#define PERNIX_BENCHMARKS_COMMON_RUNNERS_HPP

#include <benchmark/benchmark.h>

#include "benchmark_case.hpp"

namespace pernix::benchmarks {

// Keep registration code independent of the operation-specific benchmark
// templates. Each operation family is instantiated in its own translation
// unit so the registry does not force the compiler to optimize every runner
// together.
void run_compress_f32(benchmark::State&, const BenchmarkCase&);
void run_compress_f64(benchmark::State&, const BenchmarkCase&);
void run_compress_direct_f32(benchmark::State&, const BenchmarkCase&);
void run_compress_direct_f64(benchmark::State&, const BenchmarkCase&);
void run_compress_staged_f32(benchmark::State&, const BenchmarkCase&);
void run_compress_staged_f64(benchmark::State&, const BenchmarkCase&);
void run_compress_fused_f32(benchmark::State&, const BenchmarkCase&);
void run_compress_fused_f64(benchmark::State&, const BenchmarkCase&);
void run_decompress_f32(benchmark::State&, const BenchmarkCase&);
void run_decompress_f64(benchmark::State&, const BenchmarkCase&);
void run_decompress_direct_f32(benchmark::State&, const BenchmarkCase&);
void run_decompress_direct_f64(benchmark::State&, const BenchmarkCase&);
void run_decompress_staged_f32(benchmark::State&, const BenchmarkCase&);
void run_decompress_staged_f64(benchmark::State&, const BenchmarkCase&);
void run_decompress_fused_f32(benchmark::State&, const BenchmarkCase&);
void run_decompress_fused_f64(benchmark::State&, const BenchmarkCase&);
void run_quantize_f32(benchmark::State&, const BenchmarkCase&);
void run_quantize_f64(benchmark::State&, const BenchmarkCase&);
void run_dequantize_f32(benchmark::State&, const BenchmarkCase&);
void run_dequantize_f64(benchmark::State&, const BenchmarkCase&);
void run_pack_signed(benchmark::State&, const BenchmarkCase&);
void run_pack_raw(benchmark::State&, const BenchmarkCase&);
void run_unpack_case(benchmark::State&, const BenchmarkCase&);

void run_benchmark_case(benchmark::State&, const BenchmarkCase&);

}  // namespace pernix::benchmarks

#endif  // PERNIX_BENCHMARKS_COMMON_RUNNERS_HPP
