# Lookup and compile-time audit

Baseline: `612b12ad33b58b9e5b2a1acdda040baa0d4ef84e`. This inventory classifies production lookup families found in headers and `src/`; benchmark/test configuration containers are covered in [09-test-benchmark-audit.md](09-test-benchmark-audit.md). Classification is per lookup's role, not a blanket recommendation to replace all tables.

## Classification index

| ID / source family | Class | Information and decision |
|---|---|---|
| LUT-001 `detail/pack_tables.h`, `detail/unpack_tables.h`, `arm64/neon/tables.h` | CT-2 | Permute, spill and shift masks are derived from bit width and lane geometry. Existing `constexpr` generators already create the arrays. Keep them generated; test output against independent geometry contracts. |
| LUT-002 `arm64/sve2/tables.h` | CT-6 | SVE vector indices and predicates use runtime vector length. The C++ template knows bit width, but lane count is a runtime architectural property. Keep vector-length-aware intrinsics; benchmark any hoisting or reuse on native SVE. |
| CT-002 `runtime_stage_dispatch.cpp`, header-only resolver in `pipeline.hpp` | CT-4 | Width/layout-specific function pointers are generated at compile time, then indexed by caller-provided width and block bytes once when resolving an immutable callback set. Keep selection at the execution boundary; callbacks avoid repeated lookup in per-value loops. Consolidate the compiled and header-only builders if ABI and compile-time costs allow. |
| LUT-003 `detail/implementation_registry.hpp` and `fusion_dispatch.cpp` | CT-6 | Backend enum to descriptor lookup scans small constexpr/static arrays. Runtime backend choice and compiled capability are genuine inputs. Measure only if registry size or call frequency warrants replacing scans with enum-indexed tables. |
| LUT-004 CPU feature caches in `src/cpu/{scalar,x86_64,arm64}/features.cpp` and feature checks | CT-5 | CPU and OS instruction-state support is only known at runtime. Detection is cached with a function-local static. Retain the boundary check; eliminate duplicate wrappers as DUP-F-001. |
| LUT-005 CUDA device selection and capability properties in `src/cuda/` and `include/pernix/cuda/runtime.hpp` | CT-5 | Device properties, availability, memory domains and caller-selected offload are runtime facts. Keep checks at CUDA request/plan boundaries, outside kernels. |
| LUT-006 CUDA bit-width dispatch in `src/cuda/operations.cu` | CT-4 | Quantize, pack/unpack and fused CUDA paths switch on request width at launch time and call `Bits`-specialized kernels. Retain one boundary dispatch and keep width out of those kernel loops. |
| CT-003 CUDA dequantization and rounding inputs | CT-4 candidate | Staged dequantization passes bit width and rounding mode into a generic kernel; `sign_extend` uses runtime width per element, and CUDA rounding helpers switch on runtime mode in per-value helpers. Evaluate width/mode specialization at launch boundaries with native GPU performance and code-size evidence. |
| LUT-007 status-to-message mappings | CT-5 | C and CUDA status enums select messages in error-reporting paths. The runtime status is the key and the switches are cold-path mappings; retain unless an actual consistency defect is found. |
| CT-001 block-size validation and index switches | CT-7 | Supported sizes are a fixed set `{64,128,256,512,1024}`. The set, bit-mask mapping and repeated switch/index logic occur in `detail/layout.hpp`, `implementation_registry.hpp`, `pipeline.hpp`, benchmark support and validation registry. Keep one constexpr list and derive validity/index/mask; remove redundant runtime switches without adding a lookup table. |
| LUT-008 bit masks and numerical constants | CT-1 / CT-3 | `detail/integer_representation.hpp` already centralizes width masks and bounds. Compile-time bit-width templates use specialization. Audit remaining independently maintained formulas before replacing; no runtime table is needed for mathematical masks. |
| LUT-009 legacy nested switches in `dispatch/select_impl.h` | CT-3 | Width, block-size and sign branches select specialized function pointers. The selected width is runtime input, but the selected kernel can remain compile-time specialized. Consider a generated indexed table only if object size, compile time and branch behavior improve. |
| DISP-002 repeated fusion tag-pair cases in `pipeline.hpp` | CT-1 candidate | Compression and decompression `consteval` maps encode inverse tag orders and map to the same fusion enum. Derive both from one compile-time relation or add exhaustive static assertions; avoid an abstraction that obscures supported pair order. |

No confirmed production `std::map` or `std::unordered_map` registry was found. `std::vector` use is extensive in host APIs, tests and benchmarks; the production hot-path concern is the SVE2 temporary allocation at MEM-001, not vector use in general.

## Runtime placement

The current desired flow is request validation → one-time backend/width/layout resolution → immutable specialized callbacks or kernel pointer → processing loop. Runtime CPU/OS detection, SVE vector length, CUDA device properties, caller backend choice, block count and external memory-domain choice remain runtime. Width specialization can remove per-element width branches even though selecting the width-specific function remains runtime.

The main compile-time opportunity is consolidating duplicated metadata and formulas, not replacing necessary runtime facts with `constexpr` data. A generated lookup table is only beneficial when it removes repeated work or simplifies selection without increasing code size, compile time, or register pressure.

## Required performance evidence

For table or dispatch changes, compare optimized assembly, text size, compile time and native throughput for supported width/block matrices. Use native x86 for Scalar/BMI2/AVX2/AVX-512F; use Intel SDE only for functional VBMI validation. Validate ARM SVE/SVE2 on native hardware for performance and multiple vector lengths; QEMU is functional evidence only. CUDA performance requires a usable NVIDIA GPU; compile-only CI cannot establish throughput.
