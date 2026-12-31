# Cleanup Goal 02

**Follow-up:** The historical measurements below are preserved. [Cleanup Goal 02b](goal-02b.md) adds the permanent header-only benchmark, isolates the main Clang quantize/compression regression to the geometry revision, and records the remaining native-performance gate. Goal 02 performance acceptance remains open pending that evidence.

## Starting commit

Goal 02 started from `0d6e17fff25925fb903c5ff8e98818380dd9d385` on `dev/modernization`. This is the Goal 01 documentation commit and the working branch matched `origin/dev/modernization` before changes. The original audit baseline remains `612b12ad33b58b9e5b2a1acdda040baa0d4ef84e`; its measurements in [01-baseline.md](../01-baseline.md) were not rewritten.

The pre-existing untracked `.serena/` directory was preserved. Build trees, benchmark output, compiler assembly and downloaded dependency sources remained outside the tracked deliverables.

## Implementation summary

The implementation establishes the block-size geometry in `include/pernix/detail/layout.hpp`. Its minimum and maximum, width and block counts, supported-size enumeration, validity check, index, inverse mapping and capability bits now share that definition. Compile-time width and block constants in consumers refer to it. Runtime caller values are still validated before indexing.

Compiled and header-only callback tables now use the same `make_compile_time_table` generation rule. Backend-specific callback types and specializations remain separate. Width, block and backend resolution remains at the request/stage boundary, before the specialized callback processes its span. Tables are `constexpr`; resolution performs no allocation.

The `codec_contract` sign-extension implementation is reused by the staged scalar path. Its checked entry point preserves invalid-width behavior; the unchecked entry point is called only after width validation, avoiding repeated validation in the element loop. C++20, public signatures, exported symbols, packed format, backend availability and fallback behavior are unchanged.

## CT-001

`layout.hpp` defines the supported sizes as powers of two from 64 through 1024 bytes. It derives the five-element count and array, validity through range plus `std::has_single_bit`, the valid size index through `std::countr_zero`, and the inverse with a bounded shift. Invalid index/size inputs return sentinels and cannot reach an invalid shift or array access.

`implementation_registry.hpp` now uses the canonical capability mask, block-size bit and supported-size enumeration. The header-only callback resolver uses the derived index instead of its five-way switch. Validation and benchmark case enumeration use the canonical set; the correctness test intentionally keeps a separately written `{64, 128, 256, 512, 1024}` contract so a defect in the source of truth is detectable.

Compile-time checks cover all five sizes, indices, masks, inverse mappings, invalid sizes, all 32 widths and elements-per-block calculations. A runtime test matrix contains 320 cases (160 width/block pairs for each of `float` and `double`) and uses the independent validation oracle.

## CT-002

`make_compile_time_table<Count>` is the shared C++20 index-sequence expansion used by compiled backend-tagged tables and the header-only scalar tables. The width count and width offset come from `layout.hpp`; the header-only pack/unpack dimensions and inverse layout mapping do as well. Compile-time assertions check table dimensions.

The compiled path still instantiates backend-specific quantize, pack and unpack callbacks. The header-only path only instantiates scalar callbacks and does not include or link compiled registries. Dequantization callbacks do not depend on bit width, so the four redundant 32-entry header-only dequantization tables were removed in favor of direct scalar function pointers. No `std::function`, allocation, dynamic initialization or per-value dispatch was added.

## LUT-001

Retained and revalidated. `detail/pack_tables.h`, `detail/unpack_tables.h` and `arm64/neon/tables.h` were not rewritten. Their constexpr generators remain compile-time-only, and the existing all-width packing/unpacking and table tests passed against independent expected output. No runtime initialization was introduced.

## LUT-002

Retained. No SVE2 table implementation was changed. Width-specialized constants remain compile-time, while lane count, predicates and vector-length-dependent indices remain runtime SVE properties. The QEMU SVE/SVE2 vector-length functional matrix passed. Native ARM SVE performance was not measured; any future hoisting or caching remains in Goal 06.

## LUT-008

Retained and revalidated. `bit_mask<Bits>` continues to use the existing mathematical `codec_contract::raw_mask`; signed limits and sign extension reuse the existing codec contract. Compile-time checks cover every width, the 1-bit special case, 32-bit mask/shift boundaries, signed and unsigned types, invalid widths and sign extension. This goal did not add a runtime mask table.

## Source code impact

No source file was added or removed. Twenty-eight existing C/C++/CUDA source, header, test, benchmark and validation files changed. Across those files the physical-line count is 12,578 before and 12,695 after (+117). By directory, `include/` is +65, `src/` is -2, `tests/` is +75, `validation/` is +2 and `benchmarks/` is -23. These are measured physical lines, not lexer SLOC.

The source diff has 392 insertions and 275 deletions. The extra lines are mainly exhaustive compile-time contracts and the independent geometry test. The removed duplicate mechanisms are the registry's five-case block-size-to-bit switch, the header-only resolver's five-case index switch, redundant fixed width/count expressions, four header-only dequantization callback tables, and a duplicate staged sign-extension body. This goal claims no net source-line reduction; its benefit is fewer independently maintained definitions.

Changed source paths:

- `benchmarks/cuda_bench.cpp`
- `benchmarks/operations/pipeline_support.hpp`
- `benchmarks/operations/stage_support.hpp`
- `benchmarks/operations/staged_pipeline.hpp`
- `include/pernix/cuda/operations.hpp`
- `include/pernix/cuda/pipeline.hpp`
- `include/pernix/detail/codec_contract.hpp`
- `include/pernix/detail/implementation_registry.hpp`
- `include/pernix/detail/integer_representation.hpp`
- `include/pernix/detail/layout.hpp`
- `include/pernix/detail/scalar_codec.hpp`
- `include/pernix/operations.hpp`
- `include/pernix/pipeline.hpp`
- `src/cpu/arm64/neon/fusion.cpp`
- `src/cpu/arm64/sve/fusion.cpp`
- `src/runtime_stage_dispatch.cpp`
- `tests/arm64_fusion_tests.cpp`
- `tests/arm64_neon_stage_tests.cpp`
- `tests/arm64_sve2_stage_tests.cpp`
- `tests/arm64_sve_stage_tests.cpp`
- `tests/avx2_packing_tests.cpp`
- `tests/avx512vbmi_packing_tests.cpp`
- `tests/bmi2_stage_tests.cpp`
- `tests/codec_matrix_tests.cpp`
- `tests/cuda_tests.cpp`
- `tests/runtime_pipeline_tests.cpp`
- `tests/x86_fusion_tests.cpp`
- `validation/registry.hpp`

## Before/after architecture

### Before

```mermaid
flowchart LR
  Caller --> CompiledResolver[Compiled stage resolver]
  Caller --> HeaderResolver[Header-only scalar resolver]
  CompiledResolver --> CompiledTables[Backend-tagged constexpr tables]
  HeaderResolver --> HeaderTables[Independent scalar constexpr tables]
  HeaderResolver --> BlockSwitch[Five-case block-size switch]
  Registry[Backend capability registry] --> BlockSwitch2[Independent block-size switch]
  CompiledTables --> Kernels[Specialized kernels]
  HeaderTables --> Scalar[Header-only scalar kernels]
  Kernels --> Span[Process input span]
  Scalar --> Span
```

### After

```mermaid
flowchart LR
  Geometry[detail/layout.hpp\nCanonical widths and block geometry]
  Caller --> Validate[Validate request once]
  Validate --> BackendChoice[Runtime backend and capability choice]
  Geometry --> BackendChoice
  Geometry --> HeaderResolver[Header-only scalar resolver]
  Geometry --> CompiledResolver[Compiled stage resolver]
  BackendChoice --> CompiledResolver
  HeaderResolver --> Generator[Shared constexpr table generator]
  CompiledResolver --> Generator
  Generator --> ScalarTable[Scalar callback table]
  Generator --> BackendTables[Backend-specialized callback tables]
  ScalarTable --> Scalar[Scalar specialized function]
  BackendTables --> Kernels[Backend specialized function]
  Scalar --> Span[Process span without per-element dispatch]
  Kernels --> Span
```

This is a focused geometry and callback-generation change, not the later backend catalog redesign. Runtime backend/device selection, CPU and OS feature detection, caller width selection, and SVE vector length remain runtime boundary inputs.

## Correctness validation

| Check | Result |
|---|---|
| GCC 15.2 release, shared library, OpenMP, examples and Fortran auto | 14/14 Meson targets passed; principal executable: 1,029 cases, 815 passed, 214 expected/unavailable-architecture skips; header-only executable: 338 cases, 336 passed, 2 skips |
| GCC debug, scalar-only static build, AddressSanitizer and UndefinedBehaviorSanitizer | 7/7 Meson targets passed |
| GCC scalar-only static sequential build | 7/7 targets passed; installed C++ consumer and installed C API round-trip compiled and ran |
| Clang 21.1.8 release build | 9/9 targets passed; final geometry probe also passed `clang++ -std=c++20 -fsyntax-only` |
| Native x86-64 AVX2/BMI2/AVX-512F | Full available native suite passed; host has no AVX-512 VBMI |
| Intel SDE 10.13.1 VBMI | 10 functional tests passed; the native-unavailable guard test was expectedly skipped under SDE |
| AArch64 GCC cross build with NEON, SVE and SVE2 | 147/147 build targets passed |
| QEMU ARM64 | 16/16 targets passed; vector-length script passed 18 SVE requested lengths, 17 SVE2 requested lengths and 20 ARM fusion length cases |
| CUDA | `nvcc` is unavailable in this environment, so CUDA compilation/runtime was not run. CUDA headers were updated only to consume centralized width constants. |

No test tolerances or assertions were weakened. Packed-output checks continue to use independent oracle and golden-vector data. Existing invalid-width, invalid-size, fallback, unaligned-span, tail and numerical tests passed.

## Build matrix

The required language level remains C++20. The final comparison used GCC 15.2.0, Clang 21.1.8, Meson 1.10.1 and Ninja 1.13.2. GCC and Clang builds, scalar-only and ISA-enabled builds, shared and static libraries, sequential and OpenMP paths, header-only consumers, C API and installed C++ consumer were exercised as above. ARM cross/QEMU and SDE results are functional evidence only; they are not native ARM or VBMI performance results.

Google Benchmark 1.8.4 was resolved using the repository's existing wrap/dependency configuration. No production dependency was added. The native benchmark host is an x86-64 Intel Xeon W-2133 under KVM, with AVX2, BMI2 and AVX-512F/BW, without VBMI.

## Performance comparison

The comparable native scalar smoke set includes widths 1, 12 and 32; all five block sizes; compression, decompression, packing, unpacking, quantization and dequantization; kernel and API paths where registered. The core starting/after comparison has 270 matching cases and five repetitions. Its median latency change is **+0.21%** and its mean is **+0.94%**. Family median changes are: compress API +0.35%, compress kernel +2.29%, decompress API +0.83%, decompress kernel +0.36%, pack API -0.30%, pack kernel -0.19%, unpack API +0.41% and unpack kernel -0.13%. No family median crosses the 3% investigation threshold.

The 18 standalone scalar quantize/dequantize cases were compared with the separate starting numerical run: median **+0.16%**, mean **+0.71%**. Two individual short cases exceeded +3% (+6.87% and +4.37%) while their operation-family medians stayed below 1%. The suite includes single-block timings with substantial variability: 47 of 270 core case means were above +3% and 21 were below -3%, which is why the decision uses repeated family/overall medians instead of isolated samples.

The signed staged API cases that initially appeared slower were inspected and repeated. The optimized sign-extension loop is instruction-equivalent to the prior inline formula. In a pinned ABBA run, the same baseline binary varied about 10% between its first and last measurement as the VM warmed. Comparing the warmed baseline and after runs gave approximately +1.0% at block 512, +2.7% at block 1024 and +4.1% at block 256; the latter is near the trigger and is not stable across the ABBA samples. A reliable claim below 3% for every individual stage/API case is not supported by this virtualized host, but the complete matched suite has no operation-family median over the threshold.

A separate temporary Google Benchmark harness measured the header-only `RuntimePipelineDispatcher` with both the starting and final headers, without linking PERNIX. It covered all five block sizes and widths 1, 12 and 32 with 32-block f32 requests. In a same-process, randomized comparison over seven repetitions, the 15 complete-compression cases had a +6.91% median and +13.24% mean latency change; 13 cases crossed +3%. A separate stage run showed quantize at +32.91% median, pack at +0.35%, unpack at +0.01% and dequantize at +0.35%. These temporary measurements are a reproducible investigation signal, not a release benchmark target.

Representative quantize and pack callback bodies have identical optimized instruction sequences between the two revisions. Rebuilding the temporary comparison with `-falign-functions=64 -falign-loops=64` reduced the median comparison to -0.02% across cases, which points to code placement/alignment sensitivity after the header-only callback table changed. The repository release configuration does not use those flags, so this experiment does not resolve the default-build regression. Header-only compression performance remains unverified and is a Goal 02 acceptance blocker.

QEMU and SDE timings are excluded from performance conclusions. Native SVE and CUDA throughput are unavailable. Goal 02 did not alter SVE algorithms or CUDA kernels.

## Compilation-time comparison

The comparable clean GCC release builds used the same Meson options and four Ninja jobs. The Goal 02 starting build took 583.40 s elapsed; the exact final-source clean build took 579.76 s (-0.62%). This is within ordinary machine/build variance and is not attributed as a cleanup gain. Both configurations had 26 targets and 59 compiler commands.

An isolated header-only installed-consumer compile used six interleaved C++20 `g++ -O3` runs per revision. Median time was 3.288 s before and 3.344 s after (+1.73%, below the 5% investigation threshold). The exact final-source compile was measured after the validated-width mask helper was added.

## Binary-size comparison

The same native release configuration produced 19 production object files in both revisions.

| Artifact | Starting | After | Change |
|---|---:|---:|---:|
| Production object files | 8,515,584 B | 8,494,936 B | -20,648 B (-0.24%) |
| Core shared library | 5,598,616 B | 5,586,272 B | -12,344 B (-0.22%) |
| Core `.text` | 4,806,759 B | 4,797,815 B | -8,944 B (-0.19%) |
| Core `.data` | 50,120 B | 50,120 B | 0 |
| Core `.bss` | 520 B | 520 B | 0 |

The dynamic export name/type set is identical (6,025 exports). No public API or ABI difference was detected.

## API and ABI verification

Public declarations and signatures were not edited. The installed C++ and C consumers passed. `nm -D --defined-only` symbol names and types matched between the starting and after shared libraries. C++20 remains the configured standard. The packed format and numerical contracts were checked by the existing independent oracle matrix and golden vectors.

## Remaining limitations

- CUDA compiler and NVIDIA runtime hardware were unavailable, so CUDA translation-unit compilation and GPU runtime tests remain unverified here.
- QEMU validates ARM functionality, not native ARM performance. Native SVE performance and vector-length cache/hoist experiments remain deferred to Goal 06.
- Intel SDE validates VBMI behavior, not native VBMI throughput.
- Header-only runtime compression crossed the 3% investigation threshold in a temporary native benchmark. The observed difference appears sensitive to code layout; no production-default remedy has been validated. CT-002 is implemented but awaiting performance validation.
- The exact final source passed the GCC release and sanitizer builds, the Clang release suite, the AArch64 cross/QEMU vector-length matrix, the native x86 suite and the Intel SDE VBMI suite. The SDE native-unavailable guard was expectedly skipped under emulation.
- Benchmark noise is material for small one-block cases. Conclusions use matched names and repeated results, not an isolated fastest/slowest case.

## Registry updates

`findings.json` remains the machine-readable source of truth. CT-001 is implemented and validated. CT-002 is implemented but has `validation_status: awaiting-performance-validation` because the header-only compression benchmark crossed the investigation threshold. LUT-001 and LUT-008 remain `retained` and revalidated; LUT-002 remains `retained` with functional-only vector-length evidence and native performance deferred. The registry stays at 27 findings: 16 open, 9 retained and 2 implemented.

The signed source commits are `a10c866afd2539c065b0ae98e99645fb65ef9a0e` (geometry), `6fa4b99c53e6a655f56451e61000b82c60c1ab50` (callback generation), and `b88013b10d61766abb8054b4ce9dd55f40fdb24a` (contract tests). The corresponding registry entries record these hashes. `git verify-commit` reported good signatures for all three and also emitted the existing `/home/woobb/.ssh/allowed_signers:1: missing key` diagnostic. The signing configuration was not changed. The documentation commit contains this report and registry/roadmap updates.

## Readiness for Goal 03

The implementation establishes `layout.hpp` as the shared compile-time source for block and width geometry. Runtime capability discovery and backend descriptors remain unchanged. Goal 03 should wait until the default-build header-only compression performance signal is confirmed and resolved or explicitly accepted with evidence; the temporary alignment experiment is not sufficient for acceptance.
