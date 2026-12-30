# Architecture audit

Baseline: `612b12ad33b58b9e5b2a1acdda040baa0d4ef84e`. Eight independent stage descriptors describe Scalar, BMI2, AVX2, AVX-512F, AVX-512VBMI, NEON, SVE and SVE2. A separate legacy codec registry has six conditionally compiled complete-codec descriptors. Six CPU fusion pairs and CUDA device/pipeline capability metadata are maintained separately.

## Shared algorithmic contract

The strongest safe sharing points are data-independent rules: supported widths 1–32; block geometry and value count; packed bit ordering; integer representation and masks; quantization/dequantization contract; operation/value-type capability identifiers; and block-size capabilities. The scalar implementation is the portable semantic reference. Existing compile-time width templates and architecture table generators already share part of these definitions.

Backend-specific implementations should continue to own instruction selection, lane arrangement, vector-length adaptation, register lifetime, tail strategy and store format. In particular:

- AVX2 and AVX-512 share x86 concepts but have different vector widths and instruction subsets. VBMI byte permutations and BMI2 bit operations remain specialized.
- NEON uses fixed-width vectors; SVE and SVE2 are vector-length agnostic. SVE2 operations and stores differ from SVE, including the packing output path.
- CUDA shares codec layout/numerical contracts, but device memory, launch and transfer semantics are a separate execution domain.
- Scalar is the portable fallback and correctness anchor. Keep independent validation oracles separate from it.

## Consolidation candidates

`DUP-F-001` centralizes the three byte-identical feature-cache wrappers without merging architecture detection. `DUP-C-002` and `DUP-C-003` factor only common ARM selector/packing geometry where generated code remains specialized. `CT-001` centralizes block geometry and `DISP-001` reviews backend capability vocabulary. These depend on dispatch/catalog ownership work and require architecture builds before acceptance.

Known architecture requirements include CPU plus OS state detection for x86, NEON/SVE/SVE2 build/runtime availability, SVE runtime vector length, and CUDA device compute capability. A build flag alone is insufficient to execute a backend safely. Fallback must remain predictable when a backend is uncompiled or unavailable.

## Validation matrix for architecture changes

| Target | Correctness evidence | Performance evidence |
|---|---|---|
| Scalar/x86 | Native GCC and Clang; all widths, block sizes, boundary/tail, numerical and guard-page tests | Native representative/full CPU benchmark configs, assembly and code-size comparison |
| AVX-512VBMI | CI plus Intel SDE functional run when native VBMI is absent | Native VBMI hardware only; SDE is not performance evidence |
| NEON/SVE/SVE2 | Native ARM64 where available; AArch64 GCC/Clang under QEMU; SVE vector-length matrix | Native ARM64 only, across vector lengths and benchmark configs |
| CUDA | CI compile for `sm_61` and `sm_89`; GPU tests where available | Usable NVIDIA GPU with transfer and kernel benchmark configs |

QEMU and SDE establish functional behavior only. The audit host had neither native ARM64 nor working CUDA; AVX-512VBMI was absent. Those gaps remain open for implementation goals.
