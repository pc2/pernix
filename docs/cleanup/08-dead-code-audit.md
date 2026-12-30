# Dead and obsolete code audit

Baseline: `612b12ad33b58b9e5b2a1acdda040baa0d4ef84e`. No code is removed by Goal 01. A textual reference search alone is insufficient for installed headers, templates, conditional backends or external consumers.

| Candidate | Classification | Evidence and next step |
|---|---|---|
| `include/pernix/arm64/sve2/packing.h::packing_unimplemented_v` | Probably unused / unknown external use | Only the declaration was found in the tracked tree. The entire header tree is installed. Check downstream usage and inspect SVE2 packing diagnostics before removal. Finding DEAD-001. |
| Internal `include/pernix/detail/`, dispatch and backend headers | Used internally; external compatibility unknown | `src/meson.build:96–97` installs all `include/pernix`. Header-only consumers and downstream users can include them. Build an installed-header inventory and compatibility policy before narrowing installs. Finding API-001. |
| `src/cpu/arm64/sve2/decompression.cpp` and `packing.cpp` | Architecture-specific requirement | Meson includes both in the SVE2 build; they are not dead because the audit host is x86. |
| `scripts/run-avx512vbmi-sde-tests.sh` | CI/tooling-only, usage not confirmed | Script exists and SDE is available in the environment, but current workflow does not invoke it. Decide whether to add a CI/manual validation entry or retain as developer tool. Do not delete based on no workflow reference. |
| `include/pernix/dispatch/select_impl.h` fallback selectors | Used internally and publicly through selector headers | Large and generated-looking, but included in the dispatch surface and selected by compiled configurations. Consolidate only after symbol/build matrix proof. |
| `validation/oracle.hpp` | Test/validation-only and intentionally independent | It serves as an independent correctness model. Production reuse would compromise oracle independence. |
| CUDA tests, bindings, examples and optional Fortran paths | Configuration-conditional | Some are not built in the native baseline but are referenced by Meson and CI. A native x86 build cannot establish deadness. |

No candidate is classified “confirmed unused” in the library. Source-tree searches cannot prove absence of downstream header-only consumers. Before any dead-code removal, inspect all Meson target sources, conditional macros, export symbols, installed consumer fixtures, examples, bindings, CI jobs and supported architecture builds.

## Documentation review

The four tracked Markdown documents were checked for stale backend names, the removed `stdpar` path, build commands and benchmark/configuration references. No specific incorrect or obsolete claim was confirmed. `README.md` is 1,490 lines, so its navigation and section boundaries are a low-priority review candidate (DOC-001); split content only if it improves finding and maintaining API guidance without losing examples or context.
