# PERNIX cleanup audit

This directory is the source of truth for the repository-wide cleanup plan. It records the tracked baseline at `612b12ad33b58b9e5b2a1acdda040baa0d4ef84e` and contains findings only. No production implementation was changed during Goal 01.

Goal 02 implemented the first scoped cleanup. Its source changes and historical measurements are recorded in [Cleanup Goal 02](reports/goal-02.md); the Goal 01 baseline remains unchanged. [Cleanup Goal 02b](reports/goal-02b.md) adds a reproducible header-only regression benchmark and isolates the main regression to the geometry revision. The [Goal 02c report](reports/goal-02c.md) records that native hardware is unavailable here and prepares the PC2 Slurm acceptance run. CT-002 remains awaiting native performance validation, and Goal 03 is not ready to start.

## Read order

1. [Baseline and reproducibility](01-baseline.md)
2. [File and symbol index](02-file-index.md)
3. [Duplicate files and code](03-duplication-index.md)
4. [Lookup and compile-time audit](04-compile-time-audit.md)
5. [Complexity and simplification audit](05-complexity-audit.md)
6. [Architecture audit](06-architecture-audit.md)
7. [Dispatch audit](07-dispatch-audit.md)
8. [Dead and obsolete code audit](08-dead-code-audit.md)
9. [Test and benchmark audit](09-test-benchmark-audit.md)
10. [Cleanup registry](10-cleanup-registry.md)
11. [Dependency-aware roadmap](11-cleanup-roadmap.md)

`findings.json` contains the machine-readable registry and lookup classifications. Markdown pages cite its stable IDs. Do not copy an item into a later implementation goal without carrying its validation constraints and status forward.

Registry statuses use `open`, `retained`, and `implemented`. The separate `validation_status` field distinguishes validated implementations from retained runtime mechanisms and implementations awaiting performance evidence. After Goal 02 the registry has 27 findings: 16 open, 9 retained and 2 implemented.

## Scope and status

The audit covers every file in the baseline Git tree under `include/pernix/`, `src/`, `benchmarks/`, `tests/`, `validation/`, `bindings/`, `examples/`, `scripts/`, `tools/`, `.github/`, `cross/`, `containers/`, `subprojects/`, and the repository root. The two tracked `.wrap` files are included as dependency declarations. Their externally maintained source trees are not in Git and were not counted. Generated build output and the pre-existing untracked `.serena/` cache are excluded.

Findings distinguish source-confirmed facts from candidates that need an external-consumer scan, an architecture-specific build, or performance measurement. `status: retained` means the runtime choice is justified at its current boundary; it is recorded to prevent a later cleanup from moving it into a hot loop or removing runtime flexibility.

## Reproduce the file index

Run the inventory from a checkout where baseline source files match the audited commit:

```sh
python3 tools/cleanup/audit_inventory.py \
  --baseline 612b12ad33b58b9e5b2a1acdda040baa0d4ef84e \
  --output docs/cleanup/02-file-index.md
```

The script uses `git ls-tree`, SHA-256, conservative C/C++ lexical normalization, direct tracked include edges, exact Meson file-path references, same-name backend peer leads and Pygments when available for estimated SLOC. It exits if a baseline file differs from the requested commit. Structural and semantic clone decisions remain source-reviewed entries in `03-duplication-index.md`.

## Change control

Goal 01 was an audit-only goal. Follow the roadmap in small commits, update the corresponding finding status and evidence, and retain every listed packed-format, numerical, architecture, safety, and performance validation requirement. Goal 02 records its implementation and validation outcome in the report above.
