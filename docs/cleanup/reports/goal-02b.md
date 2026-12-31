# Cleanup Goal 02b

## Starting commit

Goal 02b started from `d4486d8b6286e897cff705fe12b158591a21d0e` on `dev/modernization`. At the start of the investigation, `origin/dev/modernization` was `c295503d6002e59fd4da2acb81b4174bdc910a4e`; the branch was two commits ahead. The original Goal 02 implementation is `aafb9a3066b55f68e73e70f0f494bb352b2cc339`, and its comparison baseline is `0d6e17fff25925fb903c5ff8e98818380dd9d385`.

The reusable benchmark and comparison driver were committed in `93715e148e99b9aa74a280b0545305849bd7c401` and `71d4c9f38c4690d39a49d106e54e6b592d7b31f3`; the benchmark was wired into Meson in `c295503d6002e59fd4da2acb81b4174bdc910a4e`. The final investigated source candidate is `dac129e63c535e6e76c549c03384429b96b395a0`. The existing `.serena/` onboarding directory was preserved and is not part of the tracked changes.

## Original performance regression

The Goal 02 same-process header-only benchmark reported +32.91% median quantize latency and +6.91% complete compression latency over 15 f32 width/block cases. Packing, unpacking and dequantization were within +0.35%. Since same-process comparison can alter symbol visibility, inlining and code placement, I rebuilt separate baseline and candidate executables and compared fresh processes.

The independently built Clang comparison reproduced a large signal. In the 105-case initial matrix with ten randomized process pairs, Goal 02 versus its start had family median changes of +33.06% for quantize, +14.59% for compression and +15.66% for decompression. GCC showed no corresponding quantize or compression median regression (−0.03% and −0.03%, respectively), but did show +24.42% decompression latency. The compiler-dependent result made the earlier callback-body comparison insufficient to explain the issue.

## Reproduction methodology

The benchmark at [`benchmarks/tools/header_only`](../../../benchmarks/tools/header_only/README.md) calls the real header-only `RuntimePipelineDispatcher` and resolved scalar callbacks. It does not link PERNIX. It runs correctness preflight against `validation/oracle.hpp` before timing and uses deterministic input. JSON metadata records the source revision, compiler, flags, C++ level and Google Benchmark version. The comparison driver launches independent processes, randomizes paired order, optionally pins a CPU, and reports paired distributions and bootstrap 95% confidence intervals.

Environment: x86-64 Intel Xeon W-2133, 8 exposed CPUs, KVM virtual machine; GCC 15.2.0, Clang 21.1.8, Meson 1.10.1, Ninja 1.13.2 and Google Benchmark 1.8.4. Release flags were the repository defaults (`-O3`, C++20, no extra alignment flags). Runs were pinned to CPU 2, randomized with seed `20261230`, and had no intentional concurrent build load. The initial matrix was f32, widths 1/12/32, all five block sizes, 32 blocks/request, sequential scalar/header-only. It includes callback resolution, quantize, signed dequantize, pack, unpack, compress and signed decompress: 105 benchmark cases.

Representative exact commands (all result files stayed under `/tmp`):

```bash
CC=clang CXX=clang++ meson setup /tmp/pernix-goal02b-exact-clang \
  --buildtype=release -Dbenchmarks=enabled -Dtests=disabled \
  -Dopenmp=disabled -Dcuda=disabled -Dx86_64=disabled -Darm64=disabled \
  -Dfortran=disabled -Dexamples=false
meson compile -C /tmp/pernix-goal02b-exact-clang pernix-header-only-bench

CC=gcc CXX=g++ meson setup /tmp/pernix-goal02b-exact-gcc \
  --buildtype=release -Dbenchmarks=enabled -Dtests=disabled \
  -Dopenmp=disabled -Dcuda=disabled -Dx86_64=disabled -Darm64=disabled \
  -Dfortran=disabled -Dexamples=false
meson compile -C /tmp/pernix-goal02b-exact-gcc pernix-header-only-bench

python3 benchmarks/tools/header_only/compare.py \
  /tmp/pernix-goal02b-baseline-clang/benchmarks/tools/header_only/pernix-header-only-bench \
  /tmp/pernix-goal02b-exact-clang/benchmarks/tools/header_only/pernix-header-only-bench \
  --pairs=10 --cpu=2 --matrix=initial --min-time=0.05s \
  --output-dir=/tmp/pernix-goal02b-matched-clang-unlikely-full
```

The final focused Clang run used 20 independent pairs, `--min-time=0.1s`, and this filter:

```text
HeaderOnly/(Dequantize/f32/signed/bits:12/block:64|Dequantize/f32/signed/bits:32/block:64|Decompress/f32/signed/bits:32/block:512|Quantize/f32/bits:12/block:512).*
```

Baseline-versus-baseline noise used the same compiler, binary and filter with the same pair count and seed. The full extended matrix was also exercised for correctness through the real dispatcher and stage callbacks: 2,048 cases each with GCC and Clang, no preflight errors. Extended-matrix timing was not used for acceptance.

## Baseline measurement noise

Ten-pair full-matrix baseline-versus-baseline results were close to zero in the Clang run. Per-family paired median changes ranged from −0.22% to +0.49%; paired standard deviations ranged from 0.29 to 1.83 percentage points, except the small callback-resolution microbenchmark (8.76 points). GCC family median noise ranged from −1.30% to −0.08%, with paired standard deviations of 1.34–2.15 points for codec operations and 8.76 points for resolution. The noisy resolution figure is a very small boundary operation.

For the focused 20-pair Clang baseline-versus-baseline run, paired medians were −1.35% for decompression, −0.47% for the two dequantize cases and −2.40% for quantize. Their mean-change 95% intervals were [−1.87%, +0.54%], [−3.11%, −0.13%] and [−7.89%, +1.36%], respectively. Individual short stages varied substantially; the benchmark reports per-case latency mean, standard deviation, coefficient of variation, minimum, maximum, percentiles and paired changes so this spread is visible rather than hidden in one aggregate.

## Commit-level regression isolation

Each historical revision was built separately with the same benchmark overlay and independent build directory. The revisions were `0d6e17fff25925fb903c5ff8e98818380dd9d385` (start), `a10c866afd2539c065b0ae98e99645fb65ef9a0e` (geometry), `6fa4b99c53e6a655f56451e61000b82c60c1ab50` (callback), `b88013b10d61766abb8054b4ce9dd55f40fdb24a` (contract tests) and `aafb9a3066b55f68e73e70f0f494bb352b2cc339` (Goal 02 final). Focused Clang runs used ten randomized process pairs over widths 12/32 and block sizes 64/512:

| Revision | Quantize family median | Compress family median | Decompress family median | Interpretation |
|---|---:|---:|---:|---|
| Goal 02 start `0d6e17f` | reference | reference | reference | Control |
| Geometry `a10c866` | +31.66% | +20.69% | +4.93% | Large signal already present |
| Callback generation `6fa4b99` | +33.76% | +18.59% | +1.64% | No material new quantize signal |
| Contract tests `b88013b` | +32.94% | +18.59% | +2.21% | Similar to callback revision |
| Goal 02 final `aafb9a3` | +33.06% | +14.59% | +15.66%* | Full initial matrix result |

`*` The final-revision decompression value is from the full initial matrix; the other commit-isolation values are from the focused matrix. Do not compare those decompression values as if they were the same workload set.

The main quantize/compress regression is present in the geometry commit. The callback-table consolidation did not introduce the large quantize change. This preserves CT-001 as the canonical geometry implementation and shifts the performance investigation toward code generation and placement in the header-only dispatch path.

## Benchmark construction analysis

The benchmark now exists in the repository as a standalone Google Benchmark target and can be rebuilt in a header-only-only configuration. `ldd` and the generated link command showed Google Benchmark but no compiled PERNIX library. The source guard rejects compiled-library macros. Correctness preflight and deterministic stage fixtures are shared with the actual public header-only implementation; the benchmark does not carry a second codec implementation.

The earlier same-process result was not used as acceptance evidence. The driver now compares independent executables. Linking two revisions of the same header-only implementation into one process would require renaming or isolation of inline/template symbols and would change optimization and layout boundaries, so that setup would not represent an installed header-only consumer. The historical same-process signal is retained as context only.

## Compiler and machine-code analysis

Clang `nm -S` and disassembly inspection show that representative specialized quantize callback bodies kept the same instruction-byte size across baseline and candidate (for example, width-12 float remained `0xc1` bytes and width-32 float remained `0xc9`). Their addresses moved by `0xb40` bytes between the inspected executables. `RuntimePipelineDispatcher::create` moved from `0x102c0` with size `0x2df` to `0xf7f0` with size `0x267`. This is evidence that generated callback body size alone does not explain the timing delta; caller and section layout changed as the geometry/resolver implementation changed.

The final resolver check now compares against the exact invalid-index sentinel returned by `block_size_index` and marks that error edge unlikely:

```cpp
if (block_index == supported_block_size_count) [[unlikely]]
    return PERNIX_STATUS_UNSUPPORTED_BLOCK_SIZE;
```

`layout.hpp` documents that every invalid input maps to this sentinel, and every valid mapping is below it. The change removes the broad `>=` comparison without changing runtime validation or valid requests. Its committed source change is `dac129e`.

The default-layout full-matrix Clang family medians after this adjustment were +0.14% compress, +0.14% decompress, +0.53% dequantize, +0.10% pack, −0.51% quantize and −0.01% unpack. GCC medians were +0.32%, +0.12%, −0.02%, +0.03%, −0.12% and +0.50%, respectively. Clang resolver-only latency was +8.86% in the 10-pair comparison, approximately one nanosecond on the measured small call and outside the processing loop. This does not establish a final performance pass because focused Clang cases still need native confirmation below.

## Hardware counter analysis

Hardware performance counters were unavailable inside this VM. `perf_event_paranoid` was `4`; `perf stat -e cycles,instructions,branches,branch-misses` returned “No supported events found”/permission restrictions. No cycle, instruction, branch-miss or instruction-cache counter claims are made. `compare.py` retained per-child context-switch and page-fault information. No native HPC job ran: `sbatch` and `srun` were unavailable and no Paderborn HPC host was configured.

## Alignment experiments

The historical paired `-falign-functions=64 -falign-loops=64` diagnostic reduced complete compression to approximately −0.02% relative to baseline. Earlier, separate 16/32/64-byte alignment diagnostics showed very large layout sensitivity at 16 bytes and near-zero results at 32/64 bytes. Those experiments used an earlier source state and are not an acceptance comparison for the final candidate.

Alignment can move the result, but the result does not identify whether function entry, loop alignment, callback placement, linker order or unrelated code-size changes are causal. No alignment attribute or default build flag was retained. A blanket alignment policy is not justified by this evidence.

## Candidate implementations

- **Simplify the shared callback generator:** retained as implemented. The large regression is already present at the geometry commit, before `6fa4b99` consolidated callback generation.
- **Change callback organization:** no separate callback-table rewrite was selected. The existing compile-time tables and direct width-independent dequantize function pointers remain intact; callback resolution remains outside element loops.
- **Add a header-only-specific builder:** not selected. Current evidence does not establish that the shared generator is the cause.
- **Add alignment directives:** rejected as a default solution. The diagnostic flags are compiler/build dependent and do not identify a portable root cause.
- **Retain geometry and resolver organization:** retained. Canonical geometry, runtime input validation and compile-time specialization remain intact.
- **Small resolver-path adjustment:** committed in `dac129e` (`==` sentinel plus C++20 `[[unlikely]]`). It brings full-matrix family medians close to baseline on both compilers, while focused Clang cases remain an open performance gate.

## Selected solution

Keep CT-001 and CT-002, retain the shared compile-time generator, and keep the small invalid-geometry branch adjustment. Do not revert callback consolidation based on evidence that places the major quantize regression earlier, in the geometry revision. Do not claim Goal 02b complete: the candidate has not passed the native performance acceptance gate, and targeted Clang results remain ambiguous.

## Correctness validation

All validation below used the exact candidate source at `dac129e` (or its uncommitted identical source immediately before commit):

| Configuration | Result |
|---|---|
| GCC 15.2 release, x86 enabled, OpenMP, C/C++ examples | 12/12 Meson targets passed |
| Clang 21.1.8 release, same feature configuration | 12/12 Meson targets passed |
| Scalar debug, ASan and UBSan | 7/7 targets passed |
| Header-only extended matrix | 2,048 GCC and 2,048 Clang cases passed correctness preflight |
| Installed header-only consumer | Compiled and ran; `ldd` showed no `libpernix` dependency |
| Installed C API example | `examples/c/roundtrip.c` compiled and ran against the staged install |
| AArch64 GCC cross build | NEON/SVE/SVE2 variants built; 99 targets initially and 60 OpenMP-enabled affected targets rebuilt |
| QEMU ARM64 | Full suite 14/14; SVE and SVE2 requested vector lengths 16–256 bytes and ARM fusion vector-length checks passed |
| Intel SDE VBMI | 10 functional tests passed; the native-unavailable guard was expectedly skipped under SDE |
| CUDA | Not run: `nvcc` unavailable |

The supported block-size set and width range remain unchanged. Existing independent oracle, exact packed-output, numerical, invalid-input and callback-selection checks were not weakened. QEMU and SDE results are functional evidence only.

## Native performance comparison

The host is a KVM virtual machine, not suitable native bare-metal confirmation. The full initial comparison used ten pairs. In a separate focused Clang comparison with 20 pairs, the following results remain relevant:

| Workload | Paired median latency change | Mean change | 95% CI for mean paired change |
|---|---:|---:|---:|
| Decompress f32 signed, width 32, block 512, 32 blocks | +3.63% | +3.62% | [+1.91%, +5.35%] |
| Dequantize f32 signed, width 12, block 64, 32 blocks | +2.60% | +1.51% | [−0.66%, +3.08%] |
| Dequantize f32 signed, width 32, block 64, 32 blocks | +4.02% | +3.21% | [+0.89%, +5.36%] |
| Quantize f32, width 12, block 512, 32 blocks | −1.49% | −4.45% | [−8.01%, −1.17%] |

The family aggregate for both dequantize cases was +2.90% median, +2.36% mean, with a 95% mean interval [+1.15%, +3.53%]. The focused decompress and width-32 dequantize cases cross the +3% investigation threshold; their intervals do not establish that the true regression is below the threshold. Quantize, the original largest signal, is below baseline in this focused run.

The 10-pair full initial matrix gives a more favorable candidate picture, but an overall/family median cannot override the focused workload results. The 20-pair baseline-versus-baseline run also shows substantial individual-case spread, and measurements are still in KVM. A suitable native host is needed to resolve whether these individual effects are persistent. No native performance equivalence claim is made.

Compiled scalar performance remains the Goal 02 result: +0.21% median across 270 cases. Goal 02b did not change compiled backend code. Candidate-versus-Goal02 focused Clang comparisons improved quantize by about 25% and compress by about 17%, but this does not replace baseline comparison or native acceptance.

## Compilation-time comparison

No controlled Goal 02b clean-build or header-only-consumer compile-time comparison was completed. The prior Goal 02 clean release comparison remains historical: 583.40 s to 579.76 s (−0.62%), and installed header-only consumer compile median +1.73%. The one-line resolver change adds no template instantiations; this is a source-level observation, not a measured Goal 02b build-time result.

## Binary-size comparison

In identical GCC 15.2 release shared-library builds, Goal 02 and the current candidate were byte-identical: 5,586,272-byte shared library, `.text` 3,578,755 bytes, `.rodata` 36,368, `.data.rel.ro` 4,176, `.data` 24, `.bss` 520, and 8,494,936 bytes of 19 production object files. The exported symbol-name sets were identical at 6,025 symbols. The change is in a header-only path, so no shared-library change is expected. No separate header-only executable text-size comparison was completed.

## Remaining limitations

- A native bare-metal performance host was unavailable. The KVM results leave the individual Clang dequantize/decompress cases unresolved.
- Hardware performance counters were blocked by the VM/kernel settings.
- No Paderborn HPC job ran; no `sbatch`/`srun` or configured host was available.
- Full extended-matrix timing, header-only executable size, and a fresh Goal 02b compile-time comparison were not completed.
- CUDA was not built because `nvcc` was unavailable.
- Native ARM, SVE and VBMI throughput was not measured; emulators were used only for functionality.
- Existing SSH allowed-signers verification emits `/home/woobb/.ssh/allowed_signers:1: missing key`; the signature itself verifies as a good ED25519 signature. No signing configuration was changed.

## CT-002 final status

CT-002 remains `implemented` with `validation_status: awaiting-performance-validation`. The callback generator is shared, constexpr tables remain, callbacks resolve once before processing, and no dynamic initialization or per-element dispatch was added. The reproducible benchmark found that the principal regression begins with the geometry commit, and the final resolver-path adjustment brings full-matrix medians close to baseline. Focused Clang cases still cross the investigation threshold and need controlled native confirmation. The CT-002 implementation is not marked fully performance-validated.

LUT-001 remains retained and revalidated; LUT-002 remains retained with functional-only vector-length validation; LUT-008 remains retained and revalidated. CT-001 remains implemented and validated.

## Readiness for Goal 03

Goal 03 is **not ready to start**. Complete the same default-release paired comparisons on suitable native x86 hardware, including at least ten paired measurements for the focused Clang cases and a GCC confirmation. Resolve or explicitly accept any persistent per-workload regression, then update CT-002 and this report. The geometry implementation, callback generator, public API and packed format should remain unchanged unless new evidence demonstrates a concrete defect.
