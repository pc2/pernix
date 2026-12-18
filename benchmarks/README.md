# PERNIX benchmark framework

This in-tree framework uses Google Benchmark for timing, filtering, repetition, reporting, and JSON output. It reuses the
production backend descriptor registry and the same internal validation, operation, dataset, and oracle headers used by
GoogleTest. The benchmark executable is `benchmarks/pernix-bench` in a Meson build directory.

## Operations and backend registration

The framework benchmarks all six scalar operations: `compress`, `decompress`, `quantize`, `dequantize`, `pack`, and
`unpack`. Compression/decompression have fused and staged scalar cases. Isolated scalar stage cases call the same typed
interfaces exposed to C++ users; kernel cases call unchecked stage kernels after setup and correctness preflight.

The development-time registry reads `kBackendDescriptors` for retained legacy complete codecs,
`kStageBackendDescriptors` for independent stages, and the same modern fused descriptors used by production dispatch.
Shared capability fields cover compiled state, CPU requirements, widths, block sizes, batch support, thread safety, and
numerical contract; category descriptors retain operation-specific capabilities and callbacks. The BMI2 stage requires
BMI2 only; the retained BMI2 legacy complete codec uses AVX2 numerical kernels and requires AVX2 plus BMI2. The modern
AVX2/BMI2 fused pipeline also requires both AVX2 and BMI2. The fused registry metadata includes
compiled implementations, CPU feature requirements, operation and type capabilities, widths, block sizes, signed and
unsigned decompression support, native batches, and thread safety. Registration checks runtime CPU/OS state before
calling a kernel selector. Unsupported combinations are filtered with a reason; the registry summary and diagnostics
also identify compiled backends that are unsafe on the current host. The benchmark does not compile the whole executable
for AVX2, BMI2, or AVX-512.

Current callable operations are:

| Operation | Implementations | Types | Sign modes | Batch support |
|---|---|---|---|---|
| Compression | Scalar fused and staged; retained legacy x86 codecs; register-fused AVX2/AVX2, AVX2/BMI2, AVX-512F/VBMI, NEON/NEON, SVE/SVE, and SVE/SVE2 when safe and available | f32, f64 | Not applicable | Yes |
| Decompression | Scalar fused and staged; retained legacy x86 and ARM codecs; register-fused AVX2/AVX2, BMI2/AVX2, VBMI/AVX-512F, NEON/NEON, SVE/SVE, and SVE2/SVE when safe and available | f32, f64 | Signed, unsigned | Yes |
| Quantization | Scalar and independent AVX2, AVX-512F, ARM NEON, and baseline SVE stages | f32, f64 | Not applicable | Whole span |
| Dequantization | Scalar and independent AVX2, AVX-512F, ARM NEON, and baseline SVE stages | f32, f64 | Signed i32, unsigned u32 | Whole span |
| Packing | Scalar and independent BMI2, AVX2, AVX-512VBMI, ARM NEON, and baseline SVE stages | Signed i32, raw u32 | Not applicable | One or multiple blocks |
| Unpacking | Scalar and independent BMI2, AVX2, AVX-512VBMI, ARM NEON, and baseline SVE stages | Raw u32 | Not applicable | One or multiple blocks |
| Mixed staged codec | Scalar, x86 stages, NEON, and baseline SVE stage combinations | f32, f64 | Signed, unsigned decode | Yes |

The scalar benchmark matrix covers widths 1–32, float32 and float64, signed and unsigned decode, and block sizes 64,
128, 256, 512, and 1024 bytes. Quantize/dequantize operate on a fixed 64-byte value group, so their names omit block
size. Modern fused CPU pipelines cover widths 1–32 and all five block sizes. Retained legacy codec width/layout limits
are enforced separately. `Backend::Auto` selects the canonical Scalar complete codec because the legacy numerical
contracts have not all been proven equivalent on exceptional inputs. The independent BMI2 and AVX2 integer stages support widths 1–32 and all five
block sizes. AVX-512F stages support float quantization and signed or full-range unsigned dequantization at widths 1–32.
The independent AVX-512VBMI packing stage supports signed i32 and raw u32 input plus raw u32 unpacking at widths 1–32
and all five block sizes. It is compiled separately with AVX-512F, AVX-512BW, and AVX-512VBMI; it does not require
AVX-512DQ, AVX-512VL, AVX2, or BMI2. The retained legacy AVX2 complete codec has partial-store boundary restrictions;
those configurations are filtered by the same per-width capability masks used by production dispatch. Modern register-
fused AVX2 pipelines use the separately validated modern packing implementation.
The independent ARM NEON stages use baseline AArch64 Advanced SIMD, while the separate independent baseline SVE stages
require SVE but not SVE2. Both backends support all four stages, widths 1–32, all five block sizes, float32 and float64
conversion, and signed or full-range unsigned integer data. The SVE implementation uses scalable predicates and runtime
lane counts, and each kernel observes its executing thread's vector length. Cross builds force the Google
test and benchmark Meson subprojects, keeping target libraries isolated from host x86 dependencies.

Legacy fused compression/decompression keeps the existing benchmark names. Generic staged cases add `/pipeline:staged`,
and the new register-composed pipelines add `/pipeline:register-fused`, for example
`cpu/x86-avx2+x86-avx2/compress/kernel/f32/pipeline:register-fused/bits:12/block:64/size:single/sequential/real_time`.
Staged `api` cases use `RuntimePipelineDispatcher` with the exact selected numerical and integer stage pair; legacy fused
`api` cases go through `pernix::Dispatcher`; register-fused `api` cases use the checked fusion dispatch shared by
`pernix::Pipeline`. Staged kernel cases resolve the same production stage callbacks once, then time per-block callback
composition with bounded stack scratch, without timing public request validation or runtime resolution. Direct and
fused kernel cases call the selected implementation after oracle preflight. Use identical data, block size, sign mode,
and workload size when comparing strategies. The `single` workload reports per-block latency; a multi-block workload
includes contiguous batch processing.

The register-fused backend descriptors represent six stage pairs: AVX2 quantization/packing and
unpacking/dequantization, AVX2 quantization with BMI2 packing and BMI2 unpacking with AVX2 dequantization, AVX-512F
numerical stages with AVX-512VBMI packing/unpacking, NEON numerical and integer stages, baseline SVE numerical and
integer stages, and baseline SVE numerical stages with SVE2 integer stages. Their names and the `/pipeline:register-fused` suffix
identify the implementation actually timed. The AVX-512F/VBMI candidate requires F, BW, and VBMI for the independent
pipeline; its availability is reported separately from the legacy AVX-512 codec, which retains its historical DQ/VL
requirements. Runtime-unavailable fusion is omitted from timing on hosts without the required CPU and OS state.
The register-fused pair descriptors cover all 32 widths and all five block sizes; legacy fused codec width/layout limits
remain separate. `/pipeline:staged` API variants use the production runtime pipeline dispatcher and execution-policy
executor. Their kernel variants compose the production stage callbacks directly. `/pipeline:register-fused` variants
use the checked fused pipeline entry point and production execution-policy executor.

Independent stage names use `cpu/x86-bmi2/...`, `cpu/x86-avx2/...`, `cpu/x86-avx512f/...`,
`cpu/x86-avx512vbmi/...`, `cpu/arm64-neon/...`, `cpu/arm64-sve/...`, and `cpu/arm64-sve2/...`. AVX2,
AVX-512VBMI, NEON, SVE, and SVE2 packing
benchmarks cover signed `i32` and raw `u32`; unpacking returns
raw `u32`. Mixed staged codec names include combinations such as
`cpu/x86-avx2+x86-avx2/...`, `cpu/scalar+x86-avx2/...`, `cpu/x86-avx2+scalar/...`, and
`cpu/x86-avx512f+x86-bmi2/...`, `cpu/x86-avx512f+x86-avx512vbmi/...`, and
`cpu/scalar+x86-avx512vbmi/...`. For decompression, the numeric stage follows the unpack stage in the name, such as
`cpu/x86-avx2+x86-avx512f/...`. These forms share the existing workload sizes, oracle preflight, API/kernel modes, and
sequential/OpenMP policies.

NEON mixed pipelines use `cpu/arm64-neon+scalar/...`, `cpu/scalar+arm64-neon/...`, and
`cpu/arm64-neon+arm64-neon/...`. SVE configurations include `cpu/arm64-sve+scalar/...`, `cpu/scalar+arm64-sve/...`,
`cpu/arm64-sve+arm64-sve/...`, `cpu/arm64-sve+arm64-neon/...`, and `cpu/arm64-neon+arm64-sve/...`. SVE benchmark
JSON context includes the runtime vector length observed on the main thread and, when OpenMP is enabled, the lengths
observed on worker threads. A worker length is diagnostic metadata and is never reused to size another thread's vectors.
SVE2 integer benchmarks use the independent SVE2 pack/unpack stages and compose them with Scalar, NEON, or SVE numeric
stages. Example pipeline names include `cpu/scalar+arm64-sve2/...`, `cpu/arm64-neon+arm64-sve2/...`,
`cpu/arm64-sve+arm64-sve2/...`, and the corresponding unpack-first decompression names. SVE2 has no duplicate
quantize/dequantize benchmark entries. The JSON context reports SVE2 runtime vector lengths separately, including
worker-thread lengths when OpenMP is enabled.
Under QEMU, restrict benchmark preflight to a few widths, a single block size, and `single` workloads; emulated timings
do not represent native ARM performance.

`RuntimePipelineDispatcher` is the production runtime selector for independently selected stage pairs. It resolves a
pair once per dispatcher, supports explicit staged composition and registered fused pairs, and reports actual backend
identities and strategy. Its automatic defaults choose Scalar stages and staged execution because this host does not
provide sufficient evidence for a portable fastest-backend ranking. `FusedPipelineDispatcher` is the production runtime
selector for complete modern fused pairs. Its automatic mode chooses
the first compiled and runtime-safe canonical entry in registry order as a deterministic default; this is not a measured
performance ranking. The benchmark framework registers the exact implementation descriptors from that same registry.
Dispatch overhead comparisons should use matching width, block size, type, sign mode, workload, and execution policy.

The focused runtime dispatch group adds warm resolution measurements under `cpu/runtime-dispatch/resolve/...` and
checked API measurements under `cpu/runtime-auto/...` or `cpu/runtime-explicit/...`. It compares automatic Scalar staged
selection with explicit AVX2/BMI2 staged and fused selection when those implementations are compiled and usable. The
group uses one representative width (12 when included by the filter, otherwise the first requested width), one block
layout (128 bytes when included, otherwise the first requested layout), float32, and the configured workload sizes.
Resolution is timed separately; operation cases create the dispatcher before timing and reuse it for the batch. JSON
counters report the actual numerical backend, integer backend, and strategy. The registration preflights the selected
implementation against the independent oracle; an unavailable explicit pair is omitted rather than relabeled. The
first process call is not a cold-start measurement because benchmark registration has already initialized immutable
CPU feature discovery.

### Adding a new implementation

1. Implement the operation's C++20 span contract or a thin adapter using the existing typed `Quantizer`, `Dequantizer`,
   `Packer`, `Unpacker`, `Compressor`, `Decompressor`, or `Dispatcher` path. Keep allocations, validation fixtures, and
   correctness checks outside the timed function.
2. Extend the existing central descriptor metadata with the operations, types, widths, block sizes, sign modes, batch
   support, thread-safety, and runtime CPU requirements that the implementation actually supports.
3. Register its descriptor through the existing registry mechanism and provide selectors for callable kernels.
4. Add an adapter in `benchmarks/operations/` using `stage_support.hpp` for shared stage selectors and execution. Use
   the same `validation::Operation`, datasets, oracle, and workload calculation as the tests. Register staged codec
   variants only for backends that expose independent stages.
5. Add or extend a GoogleTest correctness case. The generic registry tests and benchmark registration then discover the
   implementation automatically; existing generic operation bodies do not need a backend-specific rewrite.

Do not advertise a kernel as AVX2, BMI2, or another ISA implementation if it calls a scalar substitute. Do not mark a
backend thread-safe unless its codec state and kernels support concurrent independent calls.

The independent BMI2 and AVX2 stages share the typed public stage API and benchmark registration path. Their
implementations are isolated in x86-64 targets compiled with their own ISA flags, and their capability descriptors
require only the features each stage uses. The AVX2 integer target does not require BMI2, and the shared selectors
register both backends without separate benchmark loops. All four AVX2 stages compose through the existing pipeline
policies.

## Build and run

Benchmarks are disabled by default. A library-only setup does not require Google Benchmark or download its wrap. When
enabled, Meson first checks for a system installation and has a WrapDB fallback pinned to Google Benchmark 1.8.4-5.

```bash
# Sequential release build
meson setup build-bench --buildtype=release -Dbenchmarks=enabled -Dopenmp=disabled
meson compile -C build-bench

# Native GCC / Clang experiment smoke runs
CC=gcc CXX=g++ meson setup build-gcc --buildtype=release -Dcuda=disabled -Dbenchmarks=enabled -Dopenmp=disabled
meson compile -C build-gcc
CC=clang CXX=clang++ meson setup build-clang --buildtype=release -Dcuda=disabled -Dbenchmarks=enabled -Dopenmp=disabled
meson compile -C build-clang

# OpenMP production and benchmark build
meson setup build-bench-openmp --buildtype=release -Dbenchmarks=enabled -Dopenmp=enabled
meson compile -C build-bench-openmp

# Independent BMI2 packing stages without AVX2 codec kernels
meson setup build-bmi2-stages --buildtype=release -Dbenchmarks=enabled -Dx86_avx2=disabled -Dx86_bmi2=enabled
meson compile -C build-bmi2-stages

# Independent AVX2 stages without BMI2
meson setup build-avx2-stages --buildtype=release -Dbenchmarks=enabled -Dx86_avx2=enabled -Dx86_bmi2=disabled
meson compile -C build-avx2-stages

# Independent AVX-512F numeric stages without AVX2 or BMI2
meson setup build-avx512f-stages --buildtype=release -Dbenchmarks=enabled \
  -Dx86_avx2=disabled -Dx86_bmi2=disabled -Dx86_avx512f=enabled
meson compile -C build-avx512f-stages

# Independent AVX-512VBMI packing stages without AVX2 or BMI2
meson setup build-avx512vbmi-stages --buildtype=release -Dbenchmarks=enabled \
  -Dx86_avx2=disabled -Dx86_bmi2=disabled -Dx86_avx512f=disabled -Dx86_avx512_vbmi=enabled
meson compile -C build-avx512vbmi-stages

# Profiling-friendly build
meson setup build-profile --buildtype=debugoptimized -Dbenchmarks=enabled -Dprofiling=true
meson compile -C build-profile
```

`-Dopenmp=auto` enables production execution when the C++ compiler and runtime are available. `-Dopenmp=disabled` does
not require OpenMP headers or libraries and registers sequential cases only. Production OpenMP is available even when
benchmarks are disabled.

List all default smoke cases and run a short smoke measurement:

```bash
build-bench/benchmarks/pernix-bench --pernix-suite=smoke --benchmark_list_tests=true
build-bench/benchmarks/pernix-bench --pernix-suite=smoke --benchmark_min_time=0.01s
meson test -C build-bench --benchmark
```

Run the standard suite, which covers widths 1–32 (unsupported production widths are filtered), 64-byte blocks,
representative workloads, f32/f64, sequential cases, and a process-affinity-filtered OpenMP sweep when enabled:

```bash
build-bench-openmp/benchmarks/pernix-bench --pernix-suite=standard --benchmark_min_time=1s --benchmark_repetitions=5
```

The `full` suite explicitly expands all supported block sizes, workload sizes, types, modes, and available execution
policies. It can register a large matrix; narrow it with custom options or Google Benchmark filters before running it.
To run the exhaustive matrix with a short per-case minimum and one repetition:

```bash
build-bench-openmp/benchmarks/pernix-bench --pernix-suite=full --benchmark_min_time=0.001s --benchmark_repetitions=1
```

The `scaling` suite fixes its total workload while sweeping sequential and OpenMP thread counts. The `latency` suite
measures one block per iteration and contains no OpenMP cases.

Available PERNIX options all use `--pernix-name=value` syntax:

| Option | Values |
|---|---|
| `--pernix-suite` | `smoke`, `standard`, `full`, `scaling`, `latency` |
| `--pernix-bits` | Comma-separated widths from 1 through 32 |
| `--pernix-blocks` | Comma-separated values from 64, 128, 256, 512, 1024 |
| `--pernix-sizes` | `single` and/or positive logical input sizes in bytes |
| `--pernix-threads` | Positive comma-separated OpenMP thread counts; requires an OpenMP build |
| `--pernix-openmp-single` | `true` registers OpenMP cases for `single` workloads; default `false` |
| `--pernix-sequential-policy` | `direct` (default) or `explicit` (names add `/policy:explicit`) |
| `--pernix-openmp-mode` | `forced` (default, historical names) or `auto` (names add `/mode:auto`) |
| `--pernix-min-bytes-per-thread` | Threshold for automatic execution; default `16384` logical bytes |
| `--pernix-distribution` | `uniform`, `normal`, `constant`, `zero`, `increasing`, `decreasing`, `correlated`, `quantization-boundary`, `saturation-boundary`, `exceptional` |
| `--pernix-seed` | Unsigned decimal or hexadecimal seed |
| `--pernix-cuda-device` | Nonnegative ordinal among visible CUDA devices; default `0` |

Google Benchmark options remain available, including `--benchmark_filter`, `--benchmark_list_tests`,
`--benchmark_min_time`, `--benchmark_min_warmup_time`, `--benchmark_repetitions`,
`--benchmark_report_aggregates_only`, `--benchmark_out`, and `--benchmark_out_format`. Time values use units, such as
`0.1s`, for `--benchmark_min_time`; Google Benchmark 1.8.4 expects seconds with an `s` suffix (or an iteration count
such as `100x`). `--benchmark_min_warmup_time` takes a floating-point number of seconds without a suffix, such as
`0.1`. PERNIX-specific flags are stripped before the native argument parser runs; unknown or malformed PERNIX flags fail
before any benchmark is registered.

Each case has a stable name such as:

```text
cpu/scalar/compress/kernel/f32/bits:12/block:64/size:67108864/sequential/real_time
cpu/x86-avx2/decompress/api/f64/signed/bits:12/block:64/size:67108864/openmp/threads:8/real_time
cpu/scalar/compress/kernel/f32/pipeline:staged/bits:12/block:64/size:single/sequential/real_time
```

Google Benchmark appends `/real_time` to cases using wall-clock timing. The names omit dimensions that do not affect an
operation: compression has no sign dimension, and floating-point compression is separate from the independent integer
packing and unpacking stage benchmarks. Anchored example filters:

```bash
build-bench/benchmarks/pernix-bench \
  --pernix-suite=standard \
  --benchmark_filter='^cpu/scalar/compress/kernel/f32/bits:12/block:64/size:262144/sequential/real_time$'

build-bench/benchmarks/pernix-bench \
  --pernix-suite=standard \
  --benchmark_filter='^cpu/scalar/decompress/api/f32/unsigned/bits:12/block:64/size:262144/sequential/real_time$'

build-bench-openmp/benchmarks/pernix-bench --pernix-suite=scaling --pernix-threads=1,2,4,8 \
  --benchmark_filter='.*openmp.*' --benchmark_min_time=1s
```

Independent BMI2 and AVX2 stage and mixed-pipeline filters use the registered stage names:

```bash
build-bench/benchmarks/pernix-bench --pernix-suite=full \
  --benchmark_filter='^cpu/x86-bmi2/pack/kernel/i32/bits:12/block:64/size:262144/sequential/real_time$'

build-bench/benchmarks/pernix-bench --pernix-suite=full \
  --benchmark_filter='^cpu/x86-bmi2/unpack/kernel/u32/bits:12/block:64/size:262144/sequential/real_time$'

build-avx2-stages/benchmarks/pernix-bench --pernix-suite=full \
  --benchmark_filter='^cpu/x86-avx2/pack/kernel/i32/bits:12/block:64/size:262144/sequential/real_time$'

build-avx2-stages/benchmarks/pernix-bench --pernix-suite=full \
  --benchmark_filter='^cpu/x86-avx2/pack/kernel/u32/bits:12/block:64/size:262144/sequential/real_time$'

build-avx2-stages/benchmarks/pernix-bench --pernix-suite=full \
  --benchmark_filter='^cpu/x86-avx2/unpack/kernel/u32/bits:12/block:64/size:262144/sequential/real_time$'

build-bench/benchmarks/pernix-bench --pernix-suite=full \
  --benchmark_filter='^cpu/scalar\+x86-bmi2/compress/kernel/f32/pipeline:staged/bits:12/block:64/size:262144/sequential/real_time$'

build-avx2-stages/benchmarks/pernix-bench --pernix-suite=full \
  --benchmark_filter='^cpu/x86-avx2\+x86-avx2/compress/kernel/f32/pipeline:staged/bits:12/block:64/size:262144/sequential/real_time$'

build-avx2-stages/benchmarks/pernix-bench --pernix-suite=full \
  --benchmark_filter='^cpu/x86-avx2\+scalar/compress/kernel/f32/pipeline:staged/bits:12/block:64/size:262144/sequential/real_time$'

build-avx2-stages/benchmarks/pernix-bench --pernix-suite=full \
  --benchmark_filter='^cpu/scalar\+x86-avx2/decompress/kernel/f32/signed/pipeline:staged/bits:12/block:64/size:262144/sequential/real_time$'

# AVX-512VBMI independent packing and unpacking
build-avx512vbmi-stages/benchmarks/pernix-bench --pernix-suite=full \
  --benchmark_filter='^cpu/x86-avx512vbmi/pack/kernel/i32/bits:24/block:64/size:262144/sequential/real_time$'
build-avx512vbmi-stages/benchmarks/pernix-bench --pernix-suite=full \
  --benchmark_filter='^cpu/x86-avx512vbmi/unpack/kernel/u32/bits:24/block:64/size:262144/sequential/real_time$'

# AVX-512F quantization and signed/unsigned dequantization
build-avx512f-stages/benchmarks/pernix-bench --pernix-suite=full \
  --benchmark_filter='^cpu/x86-avx512f/quantize/kernel/f32/bits:12/size:262144/sequential/real_time$'
build-avx512f-stages/benchmarks/pernix-bench --pernix-suite=full \
  --benchmark_filter='^cpu/x86-avx512f/dequantize/kernel/f32/(signed|unsigned)/bits:12/size:262144/sequential/real_time$'

# AVX-512F quantization with Scalar, BMI2, AVX2, or AVX-512VBMI packing
build-avx512f-stages/benchmarks/pernix-bench --pernix-suite=full \
  --benchmark_filter='^cpu/x86-avx512f\+scalar/compress/kernel/f32/pipeline:staged/bits:12/block:64/size:262144/sequential/real_time$'
build-avx512f-stages/benchmarks/pernix-bench --pernix-suite=full \
  --benchmark_filter='^cpu/x86-avx512f\+x86-bmi2/compress/kernel/f32/pipeline:staged/bits:12/block:64/size:262144/sequential/real_time$'
build-avx512f-stages/benchmarks/pernix-bench --pernix-suite=full \
  --benchmark_filter='^cpu/x86-avx512f\+x86-avx2/compress/kernel/f32/pipeline:staged/bits:12/block:64/size:262144/sequential/real_time$'
build-avx512f-stages/benchmarks/pernix-bench --pernix-suite=full \
  --benchmark_filter='^cpu/x86-avx512f\+x86-avx512vbmi/compress/kernel/f32/pipeline:staged/bits:12/block:64/size:262144/sequential/real_time$'

# AVX2 unpacking with AVX-512F dequantization
build-avx512f-stages/benchmarks/pernix-bench --pernix-suite=full \
  --benchmark_filter='^cpu/x86-avx2\+x86-avx512f/decompress/kernel/f32/signed/pipeline:staged/bits:12/block:64/size:262144/sequential/real_time$'
```

## Workloads, timing, and metrics

Datasets use a fixed SplitMix64 generator rather than standard-library random distributions, so a seed is reproducible
across library implementations. Dataset generation, aligned buffer allocation, scale computation, dispatcher creation,
correctness preflight, and OpenMP runtime warm-up happen before Google Benchmark enters its timed loop. The measured
compression/decompression call includes public API validation/dispatch only in `api` mode. Kernel mode selects the
backend function pointer once and measures the native single-block function or native multi-block function. API mode
calls the policy-aware production API; kernel mode uses the same production range executor around selected native
kernels. OpenMP uses contiguous ranges and does not use Google Benchmark's thread runner. Counters report the requested
and actual team size from timed calls, effective execution, forced mode, threshold, and fallback reason.

Nominal workload sizes are logical uncompressed payload sizes, rounded up to whole codec blocks. Quantize/dequantize use
fixed 64-byte value groups for workload accounting and omit block latency and compression ratio. Every JSON result
includes actual values, blocks, logical/input/output bytes, combined input/output buffer footprint, and the exact
format-level compression ratio `logical_bytes / compressed_bytes`. Core counters include values/s, blocks/s, ns/value,
ns/block, logical GiB/s, input GiB/s, and output GiB/s; GiB uses 2^30 bytes. These are payload accounting rates, not
claims about physical DRAM bandwidth. The console reporter attaches Google Benchmark's inverse-rate `s` display suffix
to the `ns_per_value` and `ns_per_block` counters; JSON stores the numeric nanosecond values directly under those
counter names.

Compression uses `inverse_scale = signed_maximum(bits)` for deterministic normalized input. Decompression uses its
reciprocal as the forward scale. Signed and unsigned decompression are measured independently. Each benchmark case
checks a representative block against the independent bit-level validation oracle before timing and reports an error
instead of recording a successful case if a kernel status or correctness check fails.

## Benchmark compile scalability

The registration registry no longer includes every templated operation runner. It stores a compact `BenchmarkCase` and
dispatches to operation-specific runner translation units. Compression, decompression, their staged and fused forms,
numerical stages, signed and raw packing, and unpacking are compiled separately. This preserves the registered workload
and backend matrix while limiting the optimization and template-instantiation working set of each compiler process.
Staged kernel composition uses the runtime-resolved production stage callbacks to avoid recreating the full Cartesian
product of backend templates in the benchmark executable. The API and kernel timing boundaries above are intentionally
distinct; measurements from older source revisions that used typed staged benchmark adapters should be compared only
after matching the implementation and timing boundary, not by benchmark name alone.

Default output uses Google Benchmark's console reporter. JSON context records PERNIX version, source commit and dirty
state at Meson configuration time, compiler/build options, Google Benchmark version, compiled backends, target and
runtime architecture, CPU model/features, current main-thread affinity, OpenMP runtime processor count, core/cache/NUMA/memory
details when available, OpenMP state, seed, distribution, and Slurm variables. With `OMP_PROC_BIND`, the initial thread
may be bound to one place; the benchmark uses `omp_get_num_procs()` to validate worker requests and records the thread
mask separately. Unavailable host data is recorded as `unavailable`. Keep results outside the source
tree; the reproducibility runner defaults to `$HOME/.cache/pernix/experiments/<experiment-id>/<run-id>/`.

```bash
build-bench/benchmarks/pernix-bench --pernix-suite=standard \
  --benchmark_repetitions=5 --benchmark_min_time=1s \
  --benchmark_out=/tmp/pernix-results.json --benchmark_out_format=json
```

## Profiling

Use the same anchored filter and workload for timing and profiling. Linux `perf` permission and event support depend on
the host:

```bash
perf stat -e cycles,instructions,branches,branch-misses,cache-references,cache-misses \
  build-profile/benchmarks/pernix-bench \
  --pernix-suite=standard \
  --benchmark_filter='^cpu/scalar/compress/kernel/f32/bits:12/block:64/size:262144/sequential/real_time$' \
  --benchmark_min_time=3s

perf stat -e cycles,instructions,branches,branch-misses \
  build-profile/benchmarks/pernix-bench \
  --pernix-suite=full \
  --benchmark_filter='^cpu/x86-bmi2/pack/kernel/i32/bits:12/block:64/size:262144/sequential/real_time$' \
  --benchmark_min_time=3s

perf stat -e cycles,instructions,branches,branch-misses \
  build-profile/benchmarks/pernix-bench \
  --pernix-suite=full \
  --benchmark_filter='^cpu/x86-avx2/pack/kernel/i32/bits:12/block:64/size:262144/sequential/real_time$' \
  --benchmark_min_time=3s

perf record -g --call-graph dwarf -- \
  build-profile/benchmarks/pernix-bench \
  --pernix-suite=standard \
  --benchmark_filter='^cpu/x86-avx2/decompress/kernel/f32/signed/bits:12/block:64/size:262144/sequential/real_time$' \
  --benchmark_min_time=3s
perf report
perf annotate
```

Inspect the linked library and backend archive with `nm -C` and `objdump -Cd`. For instruction throughput modeling,
extract the assembly for one selected kernel and feed it to a locally installed `llvm-mca` with the matching target
CPU. `likwid-perfctr` can be used when installed and permitted, for example with `-g MEM`; neither LIKWID nor
LLVM-MCA is a runtime dependency of the benchmark executable. These tools were not available in the Codex VM used for
the initial validation.

## Slurm and historical benchmark infrastructure

See [slurm/README.md](slurm/README.md) for the generic batch script. It accepts a Slurm CPU allocation, environment
configuration, regex filters, output root, and execution policy. The script captures unique per-job JSON/log paths and
propagates `srun`'s exit status. It does not submit jobs itself. For Otus and Noctua 2, supply currently supported
account, partition, compiler, module, and time-limit settings from the sites' own documentation; the generic script
contains no cluster-specific names or credentials.

The separate [historical benchmark repository](https://github.com/pc2/pernix-benchmark) remains useful for reproducing
past research results. Its Google Benchmark/CMake runner, machine JSON, and site scripts are replaced here by the Meson
executable, Google Benchmark context, and generic Slurm helper. Its Python/uv setup is unnecessary for current PERNIX
measurements. CP2K comparative cases, CUDA PCIe end-to-end workloads, automated LLVM-MCA orchestration, and the
LIKWID memory benchmark are deferred; available profiling tools are documented above. Historical links are preserved
and no separate repository dependency has been added. The legacy repository documents an MIT framework license and a
separate GPL boundary for CP2K-derived targets; this work does not copy its implementation.

## Validation and known limits

GoogleTest consumes the same backend descriptors, capability checks, width list, deterministic data, work estimates,
and independent oracle as benchmark registration. Framework tests cover all widths represented by the contracts,
invalid configurations, naming, overflow, deterministic generation, partitions, codec oracle equivalence, and (in
OpenMP builds) parallel output equivalence for one-block and remainder batches. CI builds GCC/OpenMP, Clang/sequential,
and fallback-only variants; it validates all six operation listings, widths 1, 9, 24, 25, 31, and 32, JSON
metadata/counters, and selected sequential/OpenMP smoke cases without performance thresholds.

The framework has optional CUDA device, transfer, staged/fused, allocation, and host-facing pipeline benchmarks. It does
not implement cache eviction, NUMA first-touch control, or hardware-counter collection. The initial benchmark VM is
virtualized and is suitable for functional validation and preliminary comparisons only. Slurm execution on Otus or
Noctua 2 and physical HPC baselines must be run separately.

PEXT/PDEP performance depends on the CPU implementation. Published `uops.info` measurements report about 19 cycles of
throughput for 64-bit register PEXT and PDEP on AMD Zen 2, compared with about one instruction per cycle and three-cycle
register latency on Zen 4; its Skylake-X entries also report three-cycle latency and one-per-cycle throughput. These are
instruction measurements, not end-to-end codec results. The local Xeon results are not an AMD baseline, so benchmark on
the target CPU and do not infer a vendor-wide dispatch rule from the BMI2 feature bit alone. See the
[PEXT](https://uops.info/html-instr/PEXT_R64_R64_R64.html),
[PDEP](https://uops.info/html-instr/PDEP_R64_R64_R64.html), and
[Agner Fog instruction tables](https://www.agner.org/optimize/instruction_tables.pdf).

## Reproducible experiment runner

Use the versioned experiment specifications in `benchmarks/configs/` with the in-tree runner. It reuses
`pernix-bench`; no separate benchmark binary is added. Every run keeps the original Google Benchmark JSON, command,
stdout/stderr, normalized v1 envelope, configuration hash, source state, machine/build metadata, and the declared
timing boundary outside the checkout by default, under `$HOME/.cache/pernix/experiments/`.

```bash
meson setup build-bench --buildtype=release -Dbenchmarks=enabled -Dopenmp=enabled
meson compile -C build-bench
python3 benchmarks/tools/run_experiment.py --config benchmarks/configs/cpu-smoke.json
```

The runner invokes an argument vector without a shell, checks the experiment configuration, preserves the raw JSON,
and rejects failed, skipped, duplicate, non-finite, non-positive, or unit-ambiguous timing records. Existing benchmark
preflight checks remain responsible for oracle correctness before timed execution. `expected_context` and
`required_case_patterns` can assert that the actual build/device/case selection matches the intended experiment. A
configuration's filter and case patterns identify the implementation actually timed; names are not rewritten to
match a requested backend after fallback.

For the validated P4000 environment, build and run inside the existing rootless CUDA 12.9.2 development image. The
image used for the Goal 07a smoke run had immutable ID
`sha256:461081f5c57665db7e3215471546dbb5cfc8fb7f3dbe6cbd66121961304bb30a`, derived from the
`nvidia/cuda:12.9.2-devel-ubuntu24.04` toolkit base. Keep the result directory on the host cache mount:

```bash
mkdir -p "$HOME/.cache/pernix/experiments" "$HOME/.cache/pernix/build/cuda-smoke"
docker run --rm --gpus all \
  -e PERNIX_CONTAINER_IMAGE=sha256:461081f5c57665db7e3215471546dbb5cfc8fb7f3dbe6cbd66121961304bb30a \
  -v "$PWD:/workspace" \
  -v "$HOME/.cache/pernix:/pernix-cache" \
  -w /workspace --entrypoint bash pernix-cuda-dev:12.9.2 -c '
    nvidia-smi -L &&
    meson setup /pernix-cache/build/cuda-smoke /workspace --buildtype=release \
      -Dcuda=enabled -Dpernix_cuda_architectures=61 -Dbenchmarks=enabled -Dtests=enabled \
      -Dopenmp=disabled -Dinstall=false &&
    meson compile -C /pernix-cache/build/cuda-smoke -j 1 &&
    python3 benchmarks/tools/run_experiment.py \
      --config benchmarks/configs/cuda-smoke.json \
      --exe /pernix-cache/build/cuda-smoke/benchmarks/pernix-bench \
      --output-dir /pernix-cache/experiments
  '
```

Use the base image and the same CUDA 12.9 toolchain for `sm_89` compilation on a compatible build host; native
execution must be performed on the matching GPU. Do not treat compile-only results as native measurements. The generic
experiment runner also works with a site-provided image and records its identity through `PERNIX_CONTAINER_IMAGE`.

The versioned configuration schema is `schema/experiment-v1.schema.json`. The runner performs dependency-free
structural and result validation using the same required fields; JSON Schema validation can also be run with an
external validator, but no validation package is needed to run experiments. Normalized result files use
`schema/results-v1.schema.json` and retain the complete original Google Benchmark result object under
`benchmark_results`.

### Standard dimensions and timing boundaries

The CPU benchmark registration accepts explicit bit widths, compressed block byte sizes, nominal uncompressed input
sizes, deterministic dataset/seed, and execution policy/thread counts through `--pernix-*` options. All 32 widths and
all layouts (64, 128, 256, 512, and 1024 bytes) are selectable. Nominal byte sizes are rounded up to whole independent
codec blocks; result names and counters report actual codec blocks and bytes. `full-matrix-cpu.json` records a full
dimension specification, while `cpu-smoke.json` is intentionally short. Use a reserved machine before selecting the
full matrix.

The benchmark names identify operation, backend, value type, sign interpretation where applicable, stage/pipeline,
memory path, size, CPU policy, and OpenMP thread count. Dataset families are uniform deterministic values,
approximate-normal values, constant, zero, increasing, decreasing, correlated/smooth, quantization-boundary,
saturation-boundary, and exceptional floating-point values. All are seeded; the seed and distribution are emitted in
Google Benchmark context. Exceptional input includes signed zero, NaN, infinities, a subnormal, a half-step neighbor,
and saturation values. Correctness preflight must pass before any measured sample is accepted.

`cuda-smoke.json` selects visible CUDA device ordinal 0 by default; `cuda-host-to-host-smoke.json` exercises complete
pageable host-to-host compression and decompression with reusable resources. Change `--pernix-cuda-device` for another visible
ordinal or use `CUDA_VISIBLE_DEVICES` to control visibility. Explicit custom dimensions make the CUDA registration use
the selected widths, block layouts, and nominal sizes. Without custom dimensions, the established CUDA catalog is
retained for compatibility. `cuda-transfer-smoke.json` selects 4, 32, and 256 KiB transfer microbenchmarks; explicit
`sizes` options restrict transfer buffer allocations during registration, while the default transfer catalog remains
4 KiB through 256 MiB. CUDA names distinguish device-only event timing, host submission, completed operation,
transfer-inclusive and host-to-host cases, pageable
versus pinned memory, cold allocation, warm reusable resources, staged/fused strategy, chunk count, and stream count.
The fixed transfer-size catalog currently covers 4 KiB through 256 MiB. GPU metadata in the normalized envelope is
supplemented by `nvidia-smi` when available; missing fields are recorded as unavailable.

The timing boundary is mandatory in each experiment configuration:

| Boundary | Includes | Excludes |
|---|---|---|
| `cpu_host_resident` | CPU operation and requested CPU dispatch/policy | Data generation and oracle work |
| `gpu_device_resident` | Every selected device kernel, timed with CUDA events on its stream | Host/device transfer and allocation |
| `transfer_only` | The named copy or staging action | Codec kernel execution unless the name says transfer-inclusive |
| `gpu_host_to_host` | Submission, transfers, kernels, required waits, and host staging copies | Cold context/resource construction unless selected |
| `cold_start` | Explicitly named context/allocation construction plus operation | Repeated warm-resource behavior |
| `warm_reusable` | Operation using already-created reusable resources | Initial allocation/context construction |

Do not compare results across different timing boundaries. `real_time` is elapsed time per benchmark iteration in the
Google Benchmark row's declared unit. `uncompressed_GiB_per_second` is logical uncompressed codec payload divided by
iteration time; `compressed_GiB_per_second` uses the actual serialized bytes. `values_per_second` counts codec values.
`actual_compression_ratio` is logical uncompressed bytes divided by compressed bytes. `input_GiB_per_second` and
`output_GiB_per_second` describe the actual direction for that operation. `ns_per_value` and `ns_per_block` are inverse
rates. Cycles/value is omitted unless a benchmark explicitly supplies measured hardware cycles. The existing
`logical_GiB_per_second` and `compression_ratio` counters remain aliases for compatibility.

### Metadata, statistics, and compatible comparisons

The executable records source revision/dirty state, compiler and flags, Meson/Google Benchmark versions, build type,
compiled/runtime backends, OS/kernel, CPU model/architecture/features, affinity, core/cache/NUMA/memory metadata,
OpenMP environment and actual worker counts, SVE vector lengths, seed/distribution, and Slurm allocation fields.
The runner adds UTC timestamps, compiler/build tools, visible NVIDIA device properties and clocks/temperature when
`nvidia-smi` supports them, container image identity from `PERNIX_CONTAINER_IMAGE`, full run configuration, and raw
command. Values the environment cannot provide are marked `unavailable`; they are not inferred from advertised
hardware specifications.

For planned scientific runs, use at least 5 independent repetitions and a declared minimum per-repetition measurement
duration appropriate to the workload (normally at least 1 second for stable throughput cases). Preserve every raw
observation. `analyze_results.py` reports mean, sample standard deviation, median, quartiles/IQR, coefficient of
variation, outlier flags, and a deterministic bootstrap 95% confidence interval for the median when there are at least
five observations. Outliers remain in all summaries; they are flagged, never silently removed. A 5% coefficient of
variation is the default instability warning threshold and is not a pass/fail limit.

```bash
python3 benchmarks/tools/analyze_results.py \
  "$HOME"/.cache/pernix/experiments/*/*/results-v1.json \
  --json "$HOME"/.cache/pernix/analysis/summary-v1.json \
  --csv "$HOME"/.cache/pernix/analysis/summary.csv
python3 benchmarks/tools/plot_results.py \
  "$HOME"/.cache/pernix/analysis/summary-v1.json \
  --output "$HOME"/.cache/pernix/analysis/figure.svg
```

Speedup is emitted only for runs that explicitly declare the same comparison group/key and timing boundary with one
baseline and one candidate, and matching `operation`, `bits`, `block_bytes`, `value_type`, `sign_mode`, `dataset`,
`seed`, `rounding`, and `workload_bytes` compatibility fields. This allows staged/fused or backend names to differ
without allowing incompatible workloads to be divided. Parallel scaling/efficiency requires an explicit scaling group
and worker count. Smoke data is for plumbing validation only; it is not scientific evidence or a final conclusion.
Native CPU, native GPU, QEMU, Intel SDE, and compile-only results must be labeled separately. QEMU/SDE timing must never
be represented as native throughput.

### Slurm preparation

`slurm/benchmark.sbatch` takes partition/account/GPU requests through the site's normal `sbatch` arguments and does not
encode unverified PC² settings. `PERNIX_CONFIG` selects a checked-in experiment specification. Optional
`PERNIX_ENV_INIT_SCRIPT` and `PERNIX_MODULES` let the operator load site-specific software without committing site
configuration. Set `PERNIX_RESULT_ROOT` to a suitable external filesystem. The default is the user's cache directory.
No cluster jobs are submitted by this workflow.

```bash
sbatch --partition="$PARTITION" --account="$ACCOUNT" \
  --cpus-per-task=4 --gres=gpu:1 \
  --export=ALL,PERNIX_CONFIG=benchmarks/configs/cuda-smoke.json \
  benchmarks/slurm/benchmark.sbatch
```

The script requires an actual Slurm allocation and affinity; it does not guess partitions, accounts, modules, or GPU
types. Check local allocations and site policies before submitting any job.

### Repository report and history maintenance

Implementation and development reports belong in an external archive, not in the repository. The Goal 07a cleanup
archived the tracked root `*_REPORT.txt` files under the operator's `$HOME/.cache/pernix/reports/modernization/` archive
and removes them from the current development tree. User-facing instructions and API documentation remain in the
README files. Generated benchmark JSON, logs, sanitizer output, profiler captures, PTX, CUBIN, SASS, and build products
belong outside Git.

Do not create further `modernization/*` milestone tags. Existing version and release tags must be retained. At the
start of Goal 07a, local modernization tags covered goal-01 through goal-06c; remote modernization tags covered goal-01
through goal-06b. During Goal 07a, the existing signed goal-06c tag was published alongside the accepted integration
branch. No new milestone tag was created. Inventory live refs again before any future cleanup; the pre-Goal 07a tag
inventory is preserved in the external validation report.

The eventual removal of historical report blobs and modernization milestone tags is intentionally deferred. Only
after a separate explicit acceptance: create and verify a fresh all-refs bundle; inventory every affected branch, tag,
PR, and remote; make a fresh mirror clone; run a history rewrite there with the approved path and tag exclusions;
verify all named reports are absent from every retained commit, preserve `main`, `cuda`, meaningful integration/feature
branches and all version/release tags, run `git fsck --full`, and compare preserved source trees and signed release refs.
Review the candidate rewritten refs and archive hash before any coordinated remote update. Do not rewrite or force-push
published history as part of Goal 07a. The complete historical report-path inventory and tag-tip manifest are kept in
the external `BENCHMARK_REPRODUCIBILITY_REPORT.txt`.
