# Header-only runtime benchmark

`pernix-header-only-bench` measures the real header-only scalar implementation through `RuntimePipelineDispatcher` and its resolved scalar stage callbacks. The Meson target depends on Google Benchmark only; it does not depend on or link `pernix_dep`. The source has a compile-time guard against the compiled-library macros.

Every case runs an independent correctness preflight before timing. Quantized values, packed bytes, unpacked integers, dequantized values, and complete pipeline output are checked against `validation/oracle.hpp`. The deterministic input sequence is identified as `deterministic-mod37-v1` in output metadata. Benchmark JSON records the PERNIX source revision and dirty state, compiler and version, configured release flags, language level, benchmark version, backend, and execution mode.

## Build

Use a release build with only the header-only scalar diagnostic target:

```bash
meson setup build-header-only --buildtype=release \
  -Dbenchmarks=enabled -Dtests=disabled -Dopenmp=disabled \
  -Dcuda=disabled -Dx86_64=disabled -Darm64=disabled \
  -Dfortran=disabled -Dexamples=false
meson compile -C build-header-only pernix-header-only-bench
```

Confirm that the executable has no compiled PERNIX dependency:

```bash
ldd build-header-only/benchmarks/tools/header_only/pernix-header-only-bench
ninja -C build-header-only -t commands | grep pernix-header-only-bench
```

The link line should contain Google Benchmark but no `libpernix` or other PERNIX library.

## Run a single build

The default `initial` matrix reproduces the Goal 02 workload shape: f32, widths 1/12/32, all five block sizes, and 32 blocks per request. It includes callback resolution, quantize, signed dequantize, pack, unpack, complete compress and signed decompress. Quantize, pack and unpack use the original all-zero stage fixtures; complete compression uses the original deterministic quarter-step sequence, and decompression consumes the corresponding packed compression output.

```bash
taskset -c 2 build-header-only/benchmarks/tools/header_only/pernix-header-only-bench \
  --pernix-matrix=initial --benchmark_min_time=0.1s --benchmark_repetitions=1 \
  --benchmark_out=/tmp/pernix-header-only.json --benchmark_out_format=json
```

`--pernix-matrix=extended` adds f32/f64, widths 1/2/8/12/16/24/31/32, one/32/512-block requests, signed and unsigned dequantization/decompression, and quantization/compression runs under all four standard rounding modes at a stress scale. Use Google Benchmark's `--benchmark_filter` to select families or workload sizes; the full matrix is intentionally broad.

## Paired comparisons

`compare.py` launches each binary in a fresh process, randomizes order within pairs, pins processes when `--cpu` is supplied, retains every raw Google Benchmark JSON file, and writes a machine-readable `summary.json`. The summary reports per-case latency and throughput distributions, paired relative latency changes, bootstrap 95% confidence intervals for mean and median paired changes, and child process context-switch/page-fault data.

Use the same executable for baseline-versus-baseline noise, then compare independently built baseline and candidate executables:

```bash
python3 benchmarks/tools/header_only/compare.py \
  /tmp/build-baseline/benchmarks/tools/header_only/pernix-header-only-bench \
  /tmp/build-baseline/benchmarks/tools/header_only/pernix-header-only-bench \
  --pairs=10 --cpu=2 --matrix=initial --min-time=0.05s \
  --output-dir=/tmp/header-noise

python3 benchmarks/tools/header_only/compare.py \
  /tmp/build-baseline/benchmarks/tools/header_only/pernix-header-only-bench \
  /tmp/build-candidate/benchmarks/tools/header_only/pernix-header-only-bench \
  --pairs=10 --cpu=2 --matrix=initial --min-time=0.05s \
  --output-dir=/tmp/header-baseline-candidate
```

For commit-level isolation, create detached worktrees at the Goal 02 start, geometry, callback, and test commits. Apply the exact benchmark-tool overlay from the commit that introduces this tool to each worktree, then configure a separate Meson build directory in each. For example, after the tool is committed as `<tool-commit>`:

```bash
git worktree add --detach /tmp/pernix-g02-start 0d6e17fff25925fb903c5ff8e98818380dd9d385
git worktree add --detach /tmp/pernix-g02-geometry a10c866afd2539c065b0ae98e99645fb65ef9a0e
git worktree add --detach /tmp/pernix-g02-callback 6fa4b99c53e6a655f56451e61000b82c60c1ab50
git worktree add --detach /tmp/pernix-g02-tests b88013b10d61766abb8054b4ce9dd55f40fdb24a
git diff --binary 0d6e17fff25925fb903c5ff8e98818380dd9d385 <tool-commit> -- \
  benchmarks/meson.build benchmarks/tools/header_only > /tmp/pernix-header-tool.patch
for tree in /tmp/pernix-g02-start /tmp/pernix-g02-geometry \
            /tmp/pernix-g02-callback /tmp/pernix-g02-tests; do
  git -C "$tree" apply /tmp/pernix-header-tool.patch
done
```

Configure and build the target separately in every worktree with the release command above. The generated benchmark context identifies the checked-out PERNIX commit; the dirty flag is expected because the same benchmark overlay is applied to historical revisions. Keep build trees and result JSON outside Git.

Use randomized process pairs or another documented paired order, collect at least ten independent pairs, and retain baseline-versus-baseline noise. Do not compare two revisions in one executable for the primary acceptance result. `perf stat` can be used as an optional diagnostic when the host permits hardware counters; the benchmark does not require it.

## Measurement limits

Pinning and repeated independent processes reduce scheduling noise but do not make a VM equivalent to native hardware. Record CPU, virtualization, affinity, compiler, flags, source revision, benchmark version, and run order with results. Investigate workload-level differences and confidence intervals rather than accepting an overall average alone. Do not use emulator or SDE timing as native performance evidence.
