# Test and benchmark audit

Baseline: `612b12ad33b58b9e5b2a1acdda040baa0d4ef84e`. Test and benchmark code are part of the cleanup scope. The native baseline passed all 14 Meson test targets; details and environment limitations are in [01-baseline.md](01-baseline.md).

## Tests and validation

- The tracked test tree has 39 files and 12,224 physical lines. GoogleTest source scan found 230 `TEST`, `TEST_F` or `TEST_P` body declarations and 25 parameter instantiation declarations. Runtime listing yielded 1,029 main executable cases, 338 header-only cases, 6 header execution cases and 7 header OpenMP cases; suites overlap in coverage and are reported separately.
- `tests/codec_matrix_tests.cpp` already parameterizes width/block/backend cases (`CodecMatrixTest`, `kCodecCases`, `INSTANTIATE_TEST_SUITE_P`). This is a useful pattern, but separate suites exercise API layers, tails, exceptional inputs, architectures and execution policies. Parameterize only equivalent contracts and preserve the test union.
- Validation has independent oracle, registry, datasets/contracts and workload layers. `validation/oracle.hpp` must not share the production codec implementation. Compare dataset fixtures and expected-value calculations for overlap before consolidating.
- Architecture tests are build-conditional. SVE vector lengths, NEON/SVE/SVE2 and CUDA need the established QEMU/native/GPU paths; absence from the host build does not mean coverage is redundant.
- `TEST-001` tracks repeated backend/width/block setup and fixture construction as candidates for parameterized helpers. Acceptance requires a before/after case inventory and unchanged test outcomes.

## Benchmarks

- The benchmark tree has 51 files and 7,829 lines. There are 18 `RegisterBenchmark` call sites; the number of registered cases depends on JSON configuration and runtime availability. The registry combines legacy codecs, stage combinations, fused and staged pipelines, CPU policies and CUDA transfer/device paths.
- CPU configs include smoke, representative and full matrix; CUDA configs cover smoke, transfer and host-to-host cases. `benchmarks/common/registration.hpp::register_stage_benchmarks` is about 425 body lines; `benchmarks/cuda_bench.cpp::register_cuda_benchmarks` is about 280. Related compression/decompression runners are structurally similar but must measure the same work as before.
- Candidate `BENCH-001` is to share registration/filtering/setup helpers, not merge semantically different timed operations. Preserve benchmark names, parameters, warm-up, correctness preflight, counters, bytes processed and transfer accounting.
- Google Benchmark was unavailable in the baseline environment, so no numeric performance baseline was collected. The measured native build disabled benchmark targets. Benchmark comparison is a required later-goal gate.

## Build, CI and platform configuration

CI has 14 named jobs covering x86 GCC/Clang, ARM64 native/cross/QEMU, ISA-only and fallback builds, sanitizers, shared/static libraries, Fortran, benchmark smoke and CUDA compile-only. `scripts/run-avx512vbmi-sde-tests.sh` is not wired into the workflow; record an explicit manual/CI policy rather than dropping it. `cross/`, containers and Slurm configurations are part of developer reproducibility and should remain separate where compiler, scheduler or architecture settings differ.

Build/CI consolidation must preserve Meson options, test registration, installed consumer coverage, per-ISA flags and runtime feature safety. A benchmark smoke run validates setup and correctness only; it is not a throughput threshold. QEMU/SDE are not native performance measurements.
