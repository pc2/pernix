# Duplication index

Baseline: `612b12ad33b58b9e5b2a1acdda040baa0d4ef84e`. Exact and token-normalized file comparisons were run across all 279 tracked files. The script detects exact bytes and conservative C/C++ token identity; it does not claim semantic equivalence. Functional clone decisions below were checked against source and Meson inclusion.

## File-level results

| Result | Count | Evidence |
|---|---:|---|
| Byte-identical files | 3 files in 1 group | `src/cpu/{scalar,x86_64,arm64}/features.cpp` |
| Redundant copies beyond one representative | 2 files / 24 physical lines | Each file is 12 lines and has the same token stream |
| Additional whitespace/comment-normalized groups | 0 | Same three feature wrappers only |
| Generated or copied third-party source | 0 tracked source files | `.wrap` declarations are tracked; fetched dependency trees are excluded |

The three feature files provide the same forwarding and function-local cache around `detect_cpu_features_uncached()`. Their parent architecture source selection and link ownership must be mapped before consolidation. A small common implementation fragment or shared source can remove the copies while leaving each platform's feature detector intact (DUP-F-001).

## Reviewed code clones

Clone classes follow the requested taxonomy: Type I exact copies; Type II renamed copies; Type III modified copies; Type IV semantic equivalence with different structure. A family can carry more than one type where the files contain both renamed symbols and additional implementation differences.

| Finding | Clone class | Paths | Similarity / difference | Recommendation |
|---|---|---|---|---|
| DUP-C-001 | Type III/IV | `include/pernix/dispatch/select_impl.h` and per-backend selectors in `src/cpu/*/*/decompression.cpp` | The 2,256-line header is a generated-style matrix of width, block, sign and scalar fallback cases. Backend source selectors repeat the case structure but bind distinct kernel symbols and compile only for their architecture. | Generate or describe the case matrix once, then emit or instantiate backend-specific selectors. Keep specialized function pointers and compile guards. Measure compile time and binary size before choosing the generator form. |
| DUP-C-002 | Type II/III | `src/cpu/arm64/neon/decompression.cpp`, `src/cpu/arm64/sve2/decompression.cpp` | Selector macros and case matrices are token-near-identical; included headers, namespace aliases, and target functions differ. Both are included by `src/cpu/arm64/meson.build`. | Share selector structure through a narrow template or include parameterization. Preserve separate symbols and architecture compilation. |
| DUP-C-003 | Type III/IV | `src/cpu/arm64/sve/packing.cpp`, `src/cpu/arm64/sve2/packing.cpp` | Both use the same bit-width pack plan and vector-length iteration. SVE2 stores interleaved bytes with `svst4_u8`; SVE uses temporary words and endian-aware copying. The output path is materially different. | Share only packing geometry/plan helpers after checking inlining and register pressure. Keep distinct store paths. |
| DUP-C-004 | Type III/IV | `benchmarks/operations/compress.hpp`, `decompress.hpp`, and fused/staged operation headers | Operation wrappers repeat benchmark state setup, codec invocation, counters and correctness preflight with compress/decompress role changes. Fused, staged and direct paths have distinct setup and measured work. | Consolidate only common setup/counter helpers; retain separately named benchmark bodies and equivalent work per iteration. Verify output and timing comparability. |

## Intentional duplication and exclusions

- ISA kernels repeat control flow where instructions, lane geometry, vector length, packing stores, or fallback behavior differ. Similar source is not proof that sharing improves code generation. Keep AVX2, AVX-512/VBMI, BMI2, NEON, SVE/SVE2, and CUDA instruction-level paths specialized unless generated assembly and performance tests support a change.
- `validation/oracle.hpp` is intentionally independent from the production scalar codec. Sharing its implementation would weaken its value as a correctness oracle.
- Test matrices sometimes repeat backend cases to exercise different public and internal entry points. Preserve the union of coverage when parameterizing them.
- `subprojects/gtest.wrap` and `subprojects/google-benchmark.wrap` are project-owned dependency declarations, not duplicate third-party implementation files. Externally maintained dependency sources and generated build output were excluded.

Estimated removal from confirmed exact copies: 24 physical lines at most, before accounting for replacement glue. The larger clone groups offer maintenance reduction but no reliable line or performance estimate until a design is prototyped.
