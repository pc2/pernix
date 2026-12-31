# Cleanup registry

Baseline: `612b12ad33b58b9e5b2a1acdda040baa0d4ef84e`. The canonical, machine-readable registry is [`findings.json`](findings.json); it contains exact locations, evidence, status, priority, risk, expected benefit and required validation. This page is an index only.

Status `open` means the finding needs implementation or a deliberate decision. Status `retained` records a justified runtime mechanism or a compile-time mechanism intentionally kept. Status `implemented` means the proposed change landed; consult `validation_status` for its evidence level. CT-002 is implemented but awaits native header-only throughput validation. Goal 02b records the reproducible benchmark and revision isolation; [Goal 02c](reports/goal-02c.md) records the unavailable native environment and the prepared Slurm run. Confidence is `confirmed` for source-observed behavior and `candidate` where design/performance evidence is still required.

After Goal 02, Goal 02b and the blocked Goal 02c preparation: **27 findings — 16 open, 9 retained, 2 implemented**. See [Goal 02](reports/goal-02.md), [Goal 02b](reports/goal-02b.md), and [Goal 02c](reports/goal-02c.md).

| ID | Category | Finding | Status | Priority |
|---|---|---|---|---|
| DUP-F-001 | Duplicate files | Three byte-identical CPU feature cache wrappers | open | P2 |
| DUP-C-001 | Duplicate code | Fallback selector specialization matrix | open | P1 |
| DUP-C-002 | Duplicate code | ARM NEON/SVE2 decompression selector clone | open | P2 |
| DUP-C-003 | Duplicate code | Shared SVE/SVE2 packing geometry with distinct stores | open | P2 |
| DUP-C-004 | Duplicate code | Benchmark operation runner scaffolding | open | P2 |
| LUT-001 | Lookup tables | Compile-time generated pack/unpack and NEON tables | retained | P3 |
| LUT-002 | Lookup tables | Runtime SVE vector-length-aware table values | retained | P2 |
| LUT-003 | Lookup tables | Small backend descriptor scans | retained | P3 |
| LUT-004 | Lookup tables | Cached CPU/OS feature detection | retained | P1 |
| LUT-005 | Lookup tables | Runtime CUDA device/domain capabilities | retained | P1 |
| LUT-008 | Lookup tables | Mathematical compile-time bit-width masks | retained | P3 |
| LUT-009 | Lookup tables | Runtime boundary choice of specialized legacy kernels | retained | P2 |
| CT-001 | Compile-time | Single block-size geometry definition | implemented | P1 |
| CT-002 | Compile-time | Consolidate header-only and compiled scalar callback builders | implemented | P2 |
| CT-003 | Compile-time | Specialize CUDA staged dequantization invariants at launch | open | P1 |
| LUT-006 | Lookup tables | CUDA width switches select templated kernels at launch | retained | P2 |
| LUT-007 | Lookup tables | Runtime status-to-message mappings on error paths | retained | P3 |
| DISP-001 | Dispatch | Clarify and consolidate overlapping backend catalogs | open | P1 |
| DISP-002 | Dispatch | Share or exhaustively validate fusion tag-pair mapping | open | P2 |
| MEM-001 | Memory handling | SVE2 dequantization temporary allocations | open | P1 |
| API-001 | API consolidation | Installed internal header boundary | open | P2 |
| SIMP-001 | Code simplification | Trivial C dispatcher backend accessor | open | P4 |
| DEAD-001 | Dead code | Unreferenced SVE2 packing marker | open | P3 |
| TEST-001 | Test infrastructure | Repeated backend/width/block test setup | open | P2 |
| BENCH-001 | Benchmark infrastructure | Repeated benchmark registration/filter scaffolding | open | P2 |
| CI-001 | CI and automation | Decide how to validate the VBMI SDE helper | open | P3 |
| DOC-001 | Documentation | Review navigation in the 1,490-line project README | open | P4 |

No production code is changed in this audit. Findings with unknown external usage or architecture-specific performance remain candidates, not deletion instructions.
