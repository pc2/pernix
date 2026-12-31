# Cleanup roadmap

Baseline: `612b12ad33b58b9e5b2a1acdda040baa0d4ef84e`. Goals are ordered by dependency and validation scope. Each implementation goal should update finding status/evidence and remain independently reviewable. The sequence does not authorize public ABI, packed-format, numerical-contract, language-standard or architecture-support changes.

## Goal 02 — Compile-time geometry and callback selection (implementation complete; performance validation open)

- **Findings:** CT-001, CT-002, LUT-001, LUT-002, LUT-008.
- **Components:** `detail/layout.hpp`, implementation registry, runtime/header-only stage resolution, pack/unpack table generation.
- **Objective and benefit:** Establish one constexpr block-size/geometry source and align duplicate scalar callback builders while retaining runtime width choice at the boundary.
- **Outcome:** CT-001 remains implemented and validated. CT-002 is implemented but awaiting native header-only performance validation. LUT-001 and LUT-008 remain retained and revalidated; LUT-002 remains retained with QEMU functional vector-length evidence and native performance deferred. The [Goal 02 report](reports/goal-02.md) preserves the original measurements; [Goal 02b](reports/goal-02b.md) records the reproducible benchmark, revision isolation and follow-up evidence.
- **Dependencies:** None. Starting and after measurements, test results and limitations are recorded in the Goal 02 report.
- **Constraints:** C++20 only; no changes to 1–32 widths, five supported block sizes, signatures or packed output.
- **Correctness:** Full scalar/header-only tests, all widths/block sizes, tails, invalid inputs, numerical edge values, installed header consumer.
- **Benchmarks:** Compare native scalar throughput, binary/text size, compile time; no runtime lookup in inner loops.
- **Acceptance:** Implementation and available correctness/build checks passed, but performance acceptance remains open. Goal 02b isolated the principal quantize/compression signal to the geometry revision; a resolver-path adjustment brings full-matrix medians close to baseline, while focused Clang dequantize/decompress cases still cross or approach +3% on the KVM host. Goal 02c could not access PC2 or native hardware; it committed the Slurm run harness and documented the exact follow-up. Run that harness on an authorized physical CPU node before accepting performance. CUDA compilation could not run because `nvcc` is unavailable; native SVE performance remains a Goal 06 requirement for any SVE algorithm change. Goal 03 must wait until the default-build header-only signal is resolved or explicitly accepted with evidence.
- **Risk:** Medium due header-only template instantiation and broad geometry consumers.

## Goal 03 — Backend metadata and dispatch ownership

- **Findings:** DISP-001, DISP-002, LUT-003, LUT-004, LUT-005, LUT-009.
- **Components:** `implementation_registry.hpp`, `fusion_dispatch.cpp`, runtime stage dispatch, pipeline fusion mapping, benchmark registry views.
- **Objective and benefit:** Make shared capability facts have an explicit owner and remove conflicting repeated mappings while retaining typed implementation descriptors.
- **Dependencies:** Goal 02 geometry helpers.
- **Constraints:** Preserve public enums/API/ABI, all build macros, runtime fallback reasons and distinct CPU/CUDA kernel types.
- **Correctness:** All backend availability and selection tests across feature masks, compiled/not-compiled builds, fused/staged paths.
- **Benchmarks:** Registry selection micro-measurement only if call frequency suggests cost; end-to-end representative CPU/CUDA configurations.
- **Acceptance:** Every backend/operation/width/block capability has one explainable source; all fallback and availability results match baseline.
- **Risk:** High because these catalogs cross public, internal and benchmark APIs.

## Goal 04 — Scalar and shared codec infrastructure

- **Findings:** CT-001, DUP-C-001 where scalar selector applies, TEST-001.
- **Components:** scalar quantization, integer representation, pack/unpack, numerical contracts, validation matrix.
- **Objective and benefit:** Reuse invariant geometry and contracts without merging the independent oracle or adding generic layers to hot code.
- **Dependencies:** Goals 02–03.
- **Constraints:** Exact packed bytes, numerical behavior and exception handling; preserve oracle independence.
- **Correctness:** All bit widths and block sizes, block boundaries/tails, alignment, exceptional floats, guard pages, sequential/OpenMP.
- **Benchmarks:** Native scalar compression/decompression throughput, instruction count and object size.
- **Acceptance:** Same packed output and numerical bounds; no measured throughput regression outside agreed noise.
- **Risk:** High for numerical and packed-format contracts.

## Goal 05 — x86 common infrastructure

- **Findings:** DUP-F-001, DUP-C-001, DISP-001, TEST-001.
- **Components:** CPU feature cache, shared x86 metadata, AVX2, AVX-512F/VBMI and BMI2 selectors/primitives.
- **Objective and benefit:** Consolidate x86 scaffolding while preserving separate ISA kernels and feature requirements.
- **Dependencies:** Goals 02–04.
- **Constraints:** Runtime CPU plus OS state checks; do not treat SDE as performance; BMI2 and VBMI have distinct operation coverage.
- **Correctness:** Native AVX2/BMI2/AVX-512F, fallback-only; CI/SDE VBMI functional tests; all width/block/tail cases.
- **Benchmarks:** Native available ISA comparisons, assembly, compile time, text/object size; native VBMI hardware for VBMI performance.
- **Acceptance:** Capability and fallback results unchanged; each specialization remains guarded; no hot-loop backend lookup.
- **Risk:** High due conditional source inclusion and instruction safety.

## Goal 06 — ARM common infrastructure

- **Findings:** DUP-C-002, DUP-C-003, MEM-001, TEST-001.
- **Components:** NEON, SVE, SVE2 selectors, packing/decompression helpers and runtime vector-length paths.
- **Objective and benefit:** Share ARM geometry/selector logic and remove proven SVE2 allocation overhead while preserving store specialization.
- **Dependencies:** Goals 02–03.
- **Constraints:** SVE vector length remains runtime; do not flatten NEON/SVE/SVE2 instruction paths or infer performance from QEMU.
- **Correctness:** Native ARM64 where available; QEMU GCC/Clang; SVE length matrix; tails and signed/unsigned conversions.
- **Benchmarks:** Native ARM throughput, allocation count, assembly and code size across vector lengths.
- **Acceptance:** Bit-exact pack output, unchanged numerical contracts, no allocation in hot SVE2 helpers if removal is accepted, native performance neutral or improved.
- **Risk:** High; native ARM evidence is required for performance claims.

## Goal 07 — CUDA and CPU/GPU execution boundary

- **Findings:** LUT-005, LUT-006, LUT-007, CT-003, DISP-001, BENCH-001.
- **Components:** CUDA capability metadata, host pipeline, launch/transfer planning, execution domains.
- **Objective and benefit:** Align codec and capability metadata with CPU while preserving distinct device and memory behavior.
- **Dependencies:** Goals 02–03.
- **Constraints:** Runtime device and domain selection stays at boundaries; no new dependencies or format changes.
- **Correctness:** CUDA compile matrix, optional available-GPU tests, host/device transfer and unsupported-device checks.
- **Benchmarks:** GPU kernel, transfer and host-to-host configurations on usable NVIDIA hardware.
- **Acceptance:** Device selection/fallback and transfer accounting match baseline; compile-only evidence is not reported as throughput.
- **Risk:** High; this baseline has no working NVIDIA driver.

## Goal 08 — Execution policy and fused/staged pipelines

- **Findings:** DISP-002, DUP-C-001, CT-002.
- **Components:** `pipeline.hpp`, `execution.hpp`, fusion dispatch, sequential/OpenMP policies.
- **Objective and benefit:** Keep one-time runtime selection, specialized kernels and clear fused/staged fallback behavior with fewer repeated pair mappings.
- **Dependencies:** Goals 02–07.
- **Constraints:** Preserve custom policies, reports, parallel safety and exact API behavior.
- **Correctness:** All policy/backend pairs, fused and staged results, report/fallback reasons, sequential/OpenMP, widths and tails.
- **Benchmarks:** Fused versus staged CPU and CUDA matrices with unchanged benchmark semantics.
- **Acceptance:** No dispatch inside per-value loops; fallback reports unchanged; fused/staged performance measured separately.
- **Risk:** High due interactions among policies, backends and execution domains.

## Goal 09 — Public and internal API boundary

- **Findings:** API-001, SIMP-001.
- **Components:** C/C++ API headers, dispatcher wrapper, installed header manifest and package metadata.
- **Objective and benefit:** Clarify supported public headers and remove unnecessary forwarding only where compatibility evidence permits.
- **Dependencies:** Goals 03 and 08.
- **Constraints:** No public signature/ABI change; no installed header removal absent documented migration policy.
- **Correctness:** C/C++ installed consumer builds, header-only and shared/static linking, examples and bindings.
- **Benchmarks:** No throughput change expected; track compile time and dependency impact.
- **Acceptance:** Explicit public-header list and tested compatibility policy; internal direct consumers handled deliberately.
- **Risk:** High for downstream consumers, low for the accessor alone.

## Goal 10 — Test and validation infrastructure

- **Findings:** TEST-001, DEAD-001.
- **Components:** test fixtures/matrices, validation datasets, oracle contracts, architecture test registration.
- **Objective and benefit:** Parameterize equivalent test setup and reduce duplicate fixtures without reducing the coverage union.
- **Dependencies:** Goals 02–09 implementations.
- **Constraints:** Keep independent oracles independent; retain all architecture, exceptional-input and guard-page cases.
- **Correctness:** Compare enumerated test cases before/after, run all Meson suites and architecture workflows.
- **Benchmarks:** None for harness-only changes; ensure test runtime is recorded.
- **Acceptance:** Every original case maps to a retained or stronger case; no reduced assertions or skipped configuration.
- **Risk:** Medium; test organization can hide coverage loss.

## Goal 11 — Benchmark framework consolidation

- **Findings:** DUP-C-004, BENCH-001, LUT-003.
- **Components:** common registration, CPU operation runners, CUDA benchmark registration/configuration.
- **Objective and benefit:** Share repeated setup/filter helpers and reduce registration maintenance.
- **Dependencies:** Goals 03, 07 and 10.
- **Constraints:** Preserve names, parameters, timed regions, correctness preflight, counters and transfer semantics.
- **Correctness:** Benchmark smoke configs and preflight checks on available backends.
- **Benchmarks:** Compare old/new case lists and native representative/full configs; CUDA configs on GPU.
- **Acceptance:** Case identity and measured work match; no material throughput regression and no new skipped cases.
- **Risk:** High because small harness changes can change what is timed.

## Goal 12 — Build system, CI and tooling

- **Findings:** CI-001 and any confirmed Meson duplication discovered in prior goals.
- **Components:** `meson.build`, `meson.options`, `.github`, `cross/`, containers and scripts.
- **Objective and benefit:** Reduce repeated configuration while keeping the full backend/build matrix discoverable.
- **Dependencies:** Goals 04–11.
- **Constraints:** Keep existing compiler/ISA combinations, install checks, sanitizers, Fortran and CUDA compile coverage.
- **Correctness:** All 14 current CI job contracts plus SDE helper decision; test build options and cross configurations.
- **Benchmarks:** Benchmark-smoke only; no performance claim from emulation.
- **Acceptance:** Every prior CI job maps to an equivalent or stronger job; all scripts are either referenced or explicitly documented as manual.
- **Risk:** Medium to high due conditional Meson graphs.

## Goal 13 — Dead code and documentation cleanup

- **Findings:** DEAD-001, API-001, CI-001, DOC-001 and confirmed candidates from Goals 02–12.
- **Components:** unreferenced declarations, obsolete compatibility paths, generated docs and user-facing documentation.
- **Objective and benefit:** Remove only proven unused code and correct outdated descriptions.
- **Dependencies:** External-consumer evidence and completed dependency goals.
- **Constraints:** Preserve compatibility, architecture support, examples and CI-only usage.
- **Correctness:** Installed consumers, symbol/export review, all architecture/configuration builds, docs links and examples.
- **Benchmarks:** Confirm binary size and no performance regression where production code is removed.
- **Acceptance:** Every removed item has a recorded usage proof and validation; no candidate is deleted solely from text-search absence.
- **Risk:** High for installed headers and compatibility paths.

## Goal 14 — Full correctness and performance regression gate

- **Findings:** All findings whose status changed to implemented; retained LUT findings remain documented.
- **Components:** complete library, bindings, examples, validation, tests, benchmarks, CI.
- **Objective and benefit:** Establish final equivalence and performance after cleanup sequence.
- **Dependencies:** Goals 02–13.
- **Constraints:** Use native machines for performance; separate QEMU/SDE functional evidence; preserve the baseline configuration records.
- **Correctness:** GCC/Clang, debug/sanitizers, x86 ISA matrix, ARM native/QEMU plus SVE lengths, CUDA compile and GPU runtime when available, Fortran and installed consumers.
- **Benchmarks:** CPU smoke/representative/full matrix; CUDA transfer/kernel suite on GPU; compare throughput, code size and build time to recorded baseline.
- **Acceptance:** No packed-format or numerical changes; all supported configurations pass; performance differences are explained and accepted against agreed thresholds.
- **Risk:** High; complete native ARM/VBMI/CUDA coverage depends on hardware access.
