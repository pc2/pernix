# Baseline and reproducibility

## Repository baseline

| Item | Recorded value |
|---|---|
| Repository | `pc2/pernix` |
| Target branch | `dev/modernization` |
| Audited commit | `612b12ad33b58b9e5b2a1acdda040baa0d4ef84e` |
| Commit date / subject | 2026-12-25 / `refactor: remove fallback stdpar backend and related code` |
| Origin branch | Confirmed with `git ls-remote`; same SHA as the audited commit |
| Initial local changes | Untracked `.serena/` cache; preserved and excluded |
| Audit code changes | Documentation and `tools/cleanup/audit_inventory.py` only |

The initial SSH fetch failed because the system SSH configuration file `/etc/ssh/ssh_config.d/20-systemd-ssh-proxy.conf` had invalid ownership. A plain HTTPS URL was rewritten to SSH by the user-level Git config. Fetching with `GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_SYSTEM=/dev/null` bypassed that URL rewrite and successfully fetched the public HTTPS branch. GitHub returned the same SHA as local `HEAD` and the cached `origin/dev/modernization` reference. No branch movement or source checkout was needed.

The audit report is tied to the exact Git tree above, not to the subsequent documentation commit. File counts exclude `.serena/`, temporary `/tmp/pernix-audit-release`, and untracked audit deliverables.

## Inventory metrics

Measured counts are separated from lexical estimates. The complete file-by-file inventory and direct include edges are in [02-file-index.md](02-file-index.md).

| Metric | Baseline value | Method / qualification |
|---|---:|---|
| Git-tracked files | 279 | `git ls-tree -r` at the baseline commit |
| Tracked file bytes | 2,800,745 | Exact bytes of the baseline tree |
| Total physical lines | 54,477 | Exact decoded source and non-source files |
| C++ headers under `include/pernix/` | 76 files, 19,047 lines | Exact path and physical-line count |
| `src/` implementation | 63 files, 9,438 lines | Exact path and physical-line count |
| Tests | 39 files, 12,224 lines | Includes C/C++ test code and support headers |
| Benchmarks | 51 files, 7,829 lines | Includes runners, configs, schemas, tools, and README |
| Validation | 11 files, 1,265 lines | Includes oracle, contracts, registry, workloads, and Meson file |
| Bindings | 6 files, 229 lines | Fortran and binding build files |
| Examples | 11 files, 809 lines | C, C++, Fortran, and Meson |
| Source-bearing files | 242 | C, C++, CUDA, Fortran, Python, and shell suffixes; excludes build/config-only files |
| Lexer SLOC estimate | 43,640 | Pygments 2.19.2, nonblank code-token lines outside comments; not AST statement count |
| C / C++ / CUDA / Fortran SLOC | 498 / 40,779 / 998 / 212 | Lexer estimate by source language |
| Python / shell SLOC | 712 / 441 | Lexer estimate by source language |
| Types / aliases / templates / functions | 266 / 568 / 1,100 / 3,653 | Textual declaration candidates; may double-count overloads, aliases, and macro-generated declarations |

The textual counts provide scale, not a complete compiler symbol count. Serena's C++ language server was used on dispatch, pipeline, public API, CUDA, and benchmark hotspots for actual symbol names and body ranges. Template and conditional-compilation instantiation totals vary by build configuration and are not represented as one exact repository-wide number.

### Largest files and functions

Largest measured files by physical lines include:

| File | Lines |
|---|---:|
| `include/pernix/dispatch/select_impl.h` | 2,256 |
| `README.md` | 1,490 |
| `include/pernix/pipeline.hpp` | 1,403 |
| `benchmarks/cuda_bench.cpp` | 1,382 |
| `benchmarks/common/registration.hpp` | 1,271 |
| `src/cuda/operations.cu` | 1,081 |
| `include/pernix/cuda/host_pipeline.hpp` | 926 |
| `.github/workflows/ci.yml` | 796 |

Language-server body ranges identify these large functions or generated selection functions:

| Function | File | Body lines |
|---|---|---:|
| `select_fallback_decompress_blocks_f64` | `include/pernix/dispatch/select_impl.h` | 495 |
| `select_fallback_decompress_block_f64` | `include/pernix/dispatch/select_impl.h` | 483 |
| `select_fallback_decompress_blocks_f32` | `include/pernix/dispatch/select_impl.h` | 471 |
| `register_stage_benchmarks` | `benchmarks/common/registration.hpp` | 425 |
| `register_cuda_benchmarks` | `benchmarks/cuda_bench.cpp` | 280 |
| `register_benchmarks` | `benchmarks/common/registration.hpp` | 256 |

The selector bodies are macro-expanded specialization matrices. Their apparent size is a maintenance and compilation concern, but any replacement must keep dispatch outside processing loops and preserve the generated ISA-specific functions.

## Toolchain and host

| Tool / capability | Version or state |
|---|---|
| Git | 2.53.0 |
| GCC / G++ | 15.2.0 |
| Clang / Clang++ | 21.1.8 |
| Meson | 1.10.1 |
| Ninja | 1.13.2 |
| Python | 3.14.4 |
| Pygments | 2.19.2 |
| GoogleTest | 1.17.0 |
| OpenMP | 4.5 |
| GFortran | 15.2.0 |
| `clang-tidy` | LLVM 21.1.8 |
| `clang-scan-deps` | LLVM 21.1.8 |
| QEMU AArch64 | 10.2.1 |
| AArch64 GCC cross compiler | 15.2.0 |
| Intel SDE | 10.13.1 external |
| `ctags`, `cloc`, `scc`, `jscpd` | Unavailable |
| Host | x86-64, Intel Xeon W-2133, 8 vCPU, KVM |
| Native CPU flags | AVX2, BMI2, AVX-512F/BW and related state; no AVX-512VBMI flag |
| NVIDIA compiler / driver | `nvcc` unavailable; `nvidia-smi` cannot communicate with a driver |
| Google Benchmark | `benchmark.pc` unavailable; Meson benchmark target not built |
| Native ARM64 | Unavailable; cross-GCC and QEMU are available |

`clangd` is not on the shell PATH. Serena's project C++ language server supplied structure-level symbol data. A Meson-generated `compile_commands.json` was available for the native GCC release configuration. The native build provides compiler evidence for that configuration; it does not substitute for the ARM64, VBMI, or CUDA configurations in CI.

## Supported build and execution configurations

The required language level is C++20. No standard upgrade is part of this audit. Project Meson options are `tests`, `benchmarks`, `openmp`, `examples`, `install`, `test_block_size`, `fortran`, `cuda`, `pernix_cuda_architectures`, `pernix_cuda_line_info`, `x86_64`, `x86_avx2`, `x86_bmi2`, `x86_avx512f`, `x86_avx512_vbmi`, `arm64`, `arm64_neon`, `arm64_sve`, `arm64_sve2`, and `profiling`. Meson built-in configurations also include build type, default library type, sanitizer, coverage, LTO, optimization and warning level. `test_block_size` supports 64, 128, 256, 512, and 1024 bytes.

The 14 named CI jobs cover:

- GCC and Clang x86-64 release builds, with shared/static library jobs and installed C++ consumers.
- Native ARM64 release, AArch64 GCC and Clang cross builds under QEMU, NEON, SVE, SVE2, SVE vector-length matrices, and scalar-only/SVE-only/SVE2-only variants.
- BMI2-only, AVX2-only, AVX-512F-only, AVX-512VBMI-only, AVX-512F plus VBMI, and scalar fallback configurations.
- Debug and sanitizer builds, Fortran binding, benchmark smoke runs, and CUDA 12.9 compile-only builds for `sm_61` and `sm_89`.

Declared CPU stage backends are Scalar, BMI2, AVX2, AVX-512F, AVX-512VBMI, NEON, SVE, and SVE2. The legacy complete-codec registry has six conditional descriptors (Scalar, AVX2, BMI2, AVX-512VBMI, NEON, and SVE2). Six CPU fused backend pairs are registered. CUDA describes four device stages and staged/fused pipeline capabilities. Runtime feature checks include CPU/OS state, SVE vector length, CUDA device properties, build availability, and caller-selected execution domains.

At the source-family level, four dispatch paths were identified: legacy typed kernel selectors, runtime independent-stage callback resolution, fused-pipeline selection, and CUDA host/device execution selection. Three CPU descriptor collections cover legacy codecs, stages and fusion; CUDA has two static capability arrays (four device-stage entries and two pipeline entries). No production registry is dynamically mutated. Google Benchmark has 18 `RegisterBenchmark` call sites and is a development-time runtime registrar, not a production registry. The lookup audit classifies 13 production lookup families; exact instantiated callback-array counts depend on backend, scalar type and build options, so they are not reported as one fixed total.

Runtime execution policies include sequential and OpenMP. Pipeline strategy can be staged, fused, or automatic. CPU/CUDA domain and memory-domain selection is explicit and can permit or reject transfers and offload. Backend availability and vector length are not compile-time facts across all supported hosts.

## Test, validation, and performance baseline

The native release baseline was configured and built outside the repository:

```sh
CC=gcc CXX=g++ meson setup /tmp/pernix-audit-release . \
  --buildtype=release -Dtests=enabled -Dexamples=true \
  -Dbenchmarks=disabled -Dinstall=false -Dcuda=disabled -Dfortran=auto
meson compile -C /tmp/pernix-audit-release -j 4
meson test -C /tmp/pernix-audit-release --print-errorlogs
```

The final clean Ninja compilation took **575.02 seconds real**, **1,978.35 seconds user**, and **26.16 seconds system** at four jobs. It compiled 59 commands and produced 59 object files. Meson built 26 targets: 10 static libraries, 2 shared libraries, and 14 executables. This was a build scalability measurement, not a benchmark throughput run.

Meson reported **14 test targets passed, 0 failed**. The principal GoogleTest executable listed 1,029 case instances; the header-only, header execution, and header OpenMP executables listed 338, 6, and 7 respectively. These counts overlap in purpose and are reported separately. Source scanning found 230 `TEST`/`TEST_F`/`TEST_P` body declarations and 25 parameter instantiation declarations.

Measured release artifacts from that configuration:

| Artifact / measure | Size |
|---|---:|
| `src/libpernix.so.0.1.0` file | 5,598,616 bytes |
| Core shared library text / data / bss | 4,806,759 / 50,120 / 520 bytes |
| Fortran binding shared library | 16,024 bytes |
| All 59 object files | 104,717,616 bytes |
| Test object files (32) | 96,173,248 bytes |
| Production source object files (19) | 8,515,584 bytes |
| Whole temporary build directory | 177,082,149 bytes |

There was one warning: `tests/arm64_sve2_stage_tests.cpp:39` defines `make_raw_value` unused in this x86 configuration because the SVE2-specific test path is not active. No warning was treated as a correctness failure.

Existing validation procedures include the complete Meson test suite, CPU capability-safe backend requirements, independent bit and numerical oracles, guard-page tail checks, SDE VBMI script, QEMU NEON/SVE/SVE2 test runs, SVE vector-length matrix script, CUDA compile-only CI and optional runtime tests, installed consumer checks, and benchmark correctness preflight. See `.github/workflows/ci.yml` and `scripts/` for exact procedures.

Reference performance inputs are `benchmarks/configs/cpu-smoke.json`, `representative-cpu.json`, `full-matrix-cpu.json`, and the CUDA smoke configs. The benchmark code defines 18 `RegisterBenchmark` call sites and expands them using runtime configuration. No numeric throughput baseline was collected: Google Benchmark is not installed, and the benchmark target was explicitly disabled in the measured build. CI benchmark smokes use correctness preflight and short runs without performance thresholds. QEMU and Intel SDE results are not native performance measurements.

## Exclusions and audit limits

- `subprojects/gtest.wrap` and `subprojects/google-benchmark.wrap` are project-owned dependency declarations and remain counted. Their third-party source is externally maintained and absent from the tracked tree, so it is excluded from duplicate counts.
- Generated build directories, compiler caches, temporary AST output, binaries, object files, and the untracked `.serena/` directory are excluded.
- No reliable clone detector (`jscpd`) or source SLOC utility (`cloc`/`scc`) was installed. Exact and normalized clones are scripted; semantic clones are explicitly marked as reviewed candidates with differences.
- Exhaustive native performance data is unavailable. ARM64, AVX-512VBMI-on-native-hardware, and CUDA GPU throughput remain unmeasured in this environment.
- Cross-configuration CI source was audited, but this baseline validation run executed only the native x86-64 configuration.
