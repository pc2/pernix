# Dispatch audit

Baseline: `612b12ad33b58b9e5b2a1acdda040baa0d4ef84e`. This section traces the public API, legacy complete-codec API, independent-stage runtime path, fused path and benchmark-facing registry. Exact source-level dispatch ownership is also indexed in [02-file-index.md](02-file-index.md).

## Current flow

```mermaid
flowchart TD
  A[Public C or C++ request] --> B[Validate width, block, spans, policy]
  B --> C{Execution shape}
  C -->|legacy codec| D[Backend enum and codec descriptor]
  D --> E[Per-backend selector returns specialized kernel pointer]
  C -->|independent stages| F[Stage backend and capability descriptors]
  F --> G[Resolve runtime width/layout callbacks]
  G --> H[Staged quantize / pack or unpack / dequantize]
  C -->|pipeline| I[Compile-time fusion pair mapping]
  I --> J[Runtime fusion descriptor and availability]
  J -->|available| K[Fused typed kernel]
  J -->|not available or staged| H
  C -->|CUDA| L[Device/domain and capability check]
  L --> M[CUDA host pipeline and device kernels]
  F --> N[CPU feature cache: CPU plus OS support]
  D --> N
  J --> N
```

Legacy selectors are heavily expanded in `include/pernix/dispatch/select_impl.h`. Stage dispatch uses `StageBackendDescriptor` in `include/pernix/detail/implementation_registry.hpp`; `src/runtime_stage_dispatch.cpp` resolves width-specialized callbacks. `src/fusion_dispatch.cpp` has a distinct fusion descriptor array and availability check. `pipeline.hpp` also maps template tag pairs at compile time. Benchmarks consume both legacy and modern catalogs and add runtime configuration expansion.

## Findings

- `DISP-001`: Three CPU catalogs (legacy codec, stages, fusion) and separate CUDA stage/pipeline capability entries repeat backend IDs, build state, required features and supported operation/geometry data. Establish a metadata owner and derive views only where fields really match. Do not force kernel function pointer types into one universal descriptor.
- `DISP-002`: Compile-time fusion pair tables are repeated for compression/decompression, while runtime fusion descriptors separately identify implementations. Share or exhaustively validate the type-pair relation and descriptor mapping.
- `DUP-C-001`: Generated fallback selection has nested runtime width/block/sign cases that return compile-time kernels. Keep the runtime selection boundary and specialize the function pointer targets.
- `CT-002`: Stage callback lookup is already performed once per resolved request; do not move width or backend decisions into per-element loops.
- `LUT-003`: Small descriptor scans happen at boundaries and are not proven hot. Preserve until profiling identifies material cost.
- `LUT-004` and `LUT-005`: CPU/OS feature support and CUDA device/domain choice are necessary runtime decisions.
- `LUT-006`: CUDA quantize, pack/unpack and fused width switches select templated kernels at launch boundaries. Keep that boundary selection.
- `CT-003`: Staged CUDA dequantization is an exception: width and rounding mode flow into device helpers, and width-based sign extension occurs in the per-element loop. Evaluate specializing it once per launch against GPU code size and throughput.
- `LUT-007`: Status-to-message switches are error-path mappings and do not justify hot-path table machinery.

## Proposed target flow

```mermaid
flowchart TD
  A[Public request and explicit execution policy] --> B[Validate request once]
  B --> C[Resolve runtime facts at boundary]
  C --> C1[CPU and OS features]
  C --> C2[CUDA device and memory domain]
  C --> C3[Caller backend and pipeline strategy]
  C1 --> D[Canonical backend metadata plus build-specific implementation views]
  C2 --> D
  C3 --> D
  D --> E[Select typed width/layout-specialized callbacks once]
  E --> F{Fused pair available?}
  F -->|yes| G[Specialized fused kernel]
  F -->|no or staged requested| H[Specialized staged kernels]
  G --> I[Execution policy over ranges]
  H --> I
  I --> J[Inner loops contain no backend/width registry lookup]
  D --> K[CUDA launch plan or CPU kernel plan]
```

The target retains runtime flexibility and compile-time kernel specialization. It consolidates metadata ownership without flattening distinct CPU/CUDA execution mechanics. Runtime callbacks are selected once at the boundary, and fallback reasons remain observable through `PipelineReport`.

## Difference between public, direct and benchmark paths

Public C/C++ requests validate arguments and can choose automatic or explicit backends/policies. Direct backend APIs expose architecture-specific operations and assume a narrower caller contract. Benchmark registration enumerates supported configurations and validates them before measurement; it is not itself production dispatch. Consolidation must preserve these contract boundaries and benchmark case identity.
