# PERNIX

PERNIX is a small C/C++ library for CPU-based scientific data compression. It quantizes `float` or `double` values to a
user-chosen bit width and packs the quantized integers into fixed 64-byte blocks. The main goal is fast block
decompression with a portable fallback path and optional SIMD backends.

The public API includes:

* a reusable C++ `pernix::Dispatcher` in `<pernix/pernix.hpp>`
* a plain C ABI in `<pernix/pernix.h>`, including opaque dispatcher creation and `pernix_compress_block_f32` /
  `pernix_decompress_block_f32`
* `_f64` variants for double-precision input/output
* optional Fortran bindings that call the C ABI

## Block Format

The normal PERNIX block is exactly 64 bytes, or 512 bits. Scalar codec operations also accept 128-, 256-, 512-, and
1024-byte blocks. For bit width `N`, one block stores:

```text
elements_per_block = (64 * 8) / N
```

Valid public bit widths are `1..32`. The scalar backend supports every width in this range for `float` and `double`.
Public helpers expose these constants and calculations:

* `pernix::compressed_block_size()` / `pernix_compressed_block_size()` returns `64`
* `pernix::elements_per_block(bit_width)` / `pernix_elements_per_block(bit_width)` returns the 64-byte element count
* `pernix::is_valid_bit_width(bit_width)` / `pernix_is_valid_bit_width(bit_width)` checks `1..32`
* `pernix::min_bit_width()` and `pernix::max_bit_width()` return `1` and `32`

The 64-byte block remains the documented interchange format. Multi-block calls retain block boundaries; each block is
packed separately.

Packed values are unsigned raw integers, written least-significant bits first within each value and byte. The format is
little-endian and independent of native alignment or byte order. Compression clears unused tail bits and bytes. When
`sign_values=true`, decompression sign-extends each `N`-bit value before multiplying by scale. When `sign_values=false`,
decompression treats it as unsigned. Width one preserves the scalar format's special binary `0/1` semantics in both
modes.

The scalar backend packs and unpacks with a portable word-at-a-time bitstream reader and writer. The serialized block
is not a native integer dump. The modern SIMD stages and fused pipelines support widths 1–32 and all five block sizes.
The older complete AVX2 and BMI2 codecs remain limited to their registered safe widths and layouts. The legacy runtime
`Backend::Auto` path selects the canonical Scalar codec because the legacy kernels have not been proven to match the
canonical numerical contract for every exceptional input. Use an explicit backend to request a retained legacy codec.
An explicit unavailable SIMD request returns `PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION`.

## Quantization And Scale

For a block with maximum magnitude `bmax` and bit width `N`, PERNIX uses this forward decompression scale:

```text
scale = bmax / (2^(N - 1) - 1)
```

For `N == 1`, the denominator is treated as `1`. For `bmax == 0`, helper functions return a small positive scale rather
than zero.

The compression API expects the inverse scale:

```text
quantized = round(input * inverse_scale)
```

The decompression API expects the forward scale:

```text
output = quantized * scale
```

Use these helpers to avoid mixing the two conventions:

* C++: `pernix::decompression_scale_from_bmax`, `pernix::compression_scale_from_bmax`, `pernix::inverse_scale`
* C: `pernix_decompression_scale_f32`, `pernix_compression_scale_f32`, `pernix_inverse_scale_f32`
* C f64: the same names with `_f64`

The scalar quantizer multiplies in the input type (`float` or `double`), bounds the scaled value before calling
`std::lrint`, and saturates to the width's exact signed integer limits. The default rounding mode is nearest-even; `lrint`
follows the active floating-point rounding mode. NaN input maps to zero, infinities saturate to the applicable endpoint,
and finite out-of-range values saturate. Width one uses the range `[0, 1]`. At width 32, float32 checks the rounded upper
boundary before conversion, avoiding an out-of-range cast while preserving the original float32 multiplication.

Scale arguments passed to compression and decompression must be finite and greater than zero. Zero, negative, NaN, or
infinite scales return `PERNIX_STATUS_INVALID_ARGUMENT`.

## Independent Scalar Operations

`<pernix/pernix.hpp>` exposes typed stage APIs for quantization, dequantization, packing, and unpacking, as well as fused
and staged pipelines. Quantization produces signed 32-bit values; packing stores their low `N` bits. Unpacking produces
raw unsigned 32-bit values, which can be sign-extended before signed dequantization.

```cpp
constexpr unsigned bits = 12;
constexpr std::size_t block_bytes = 64;
constexpr std::size_t values = block_bytes * 8 / bits;
using Scalar = pernix::backend::Scalar;

std::array<float, values> input{};
std::array<pernix::detail::SignedQuantizedValue, values> quantized{};
std::array<pernix::detail::RawPackedValue, values> raw{};
std::array<float, values> restored{};
std::array<pernix::u8, block_bytes> compressed{};
const float inverse_scale = 100.0F;
const float scale = 1.0F / inverse_scale;

using Quantizer = pernix::Quantizer<Scalar, bits, float>;
using Packer = pernix::Packer<Scalar, bits, block_bytes, pernix::detail::SignedQuantizedValue>;
using Unpacker = pernix::Unpacker<Scalar, bits, block_bytes>;
using Dequantizer = pernix::Dequantizer<Scalar, bits, float>;

Quantizer::quantize(input, inverse_scale, quantized);
Packer::pack(quantized, compressed);
Unpacker::unpack(compressed, raw);
for (std::size_t i = 0; i < values; ++i) {
    quantized[i] = pernix::detail::sign_extend<bits>(raw[i]);
}
Dequantizer::dequantize<pernix::detail::SignedQuantizedValue>(quantized, scale, restored);

using Codec = pernix::Pipeline<Scalar, bits, block_bytes, float>;
Codec::FusedCompressor::compress(input, inverse_scale, compressed);
Codec::StagedDecompressor::decompress(compressed, scale, restored);
```

The stage methods operate on spans and support complete batches where the operation has block boundaries. The generic
staged pipeline selects quantization, packing, unpacking, and dequantization policies independently at compile time;
the standard `Compressor` and `Decompressor` remain the fused scalar path.

On x86-64 builds with `-Dx86_bmi2=enabled` (or `auto` when the compiler supports it), `pernix::backend::BMI2` is also
available as an independent tag for `Packer` and `Unpacker`. This stage implementation is compiled with BMI2 only and
does not require AVX2. A mixed pipeline can keep quantization and dequantization scalar while selecting BMI2 for packing
and unpacking. It covers widths 1–32 and block sizes 64, 128, 256, 512, and 1024 bytes, with single-block and batch
operations. The policy overloads support sequential or OpenMP batch execution. PEXT/PDEP throughput varies across x86
microarchitectures, so use the registered pack/unpack benchmarks before choosing it over scalar stages. The existing
`pernix::Backend::X86Bmi2` legacy complete codec uses AVX2 numerical kernels and BMI2 packing, so it requires both
AVX2 and BMI2. The independent BMI2 stage remains BMI2-only.

On x86-64 builds with `-Dx86_avx2=enabled` (or `auto` when supported), `pernix::backend::AVX2` provides independent
quantization, dequantization, packing, and unpacking stages. The floating-point stages support float32 and float64;
integer packing supports signed int32 and raw uint32 inputs, and unpacking returns raw uint32 values. Every stage supports
widths 1–32, block sizes 64, 128, 256, 512, and 1024 bytes, single blocks, and native multi-block calls. The AVX2 target
requires AVX2 and operating-system XMM/YMM state support, but does not require BMI2 or consumer-side `-mavx2` flags.

Integer stages use compile-time bit offsets and AVX2 variable shifts for irregular widths, with byte-aligned paths for
8, 16, 24, and 32 bits. Groups of eight values are processed at a time. Packing widths 17–31 (except the byte-aligned
24-bit path) permute source lanes so the eight destination words are assembled in parallel from up to three values;
smaller irregular widths assemble each destination word from the value lanes. Final partial groups use bounded scalar
code. Loads accept unaligned input, stores write only the requested block bytes, and unused tail bits and bytes are
zeroed. Signed packing keeps the low `N` two's-complement bits; raw packing masks high bits to `N` bits; unpacking
never sign-extends. The 16-bit path biases values before signed narrowing so saturation exactly reproduces unsigned raw bits.
The existing AVX2 quantizer preserves scalar rounding, saturation, NaN, infinity, scale validation, and width-one
behavior. All four stages compose through the existing generic staged pipelines, including AVX2+AVX2, Scalar+AVX2,
AVX2+Scalar, AVX2+BMI2, and BMI2+AVX2 combinations. Sequential and optional OpenMP policies use the production batch
executor. The legacy `pernix::Backend::X86Avx2` fused codec remains available independently.

On x86-64 builds with `-Dx86_avx512f=enabled`, `pernix::backend::AVX512F` provides independent quantization and
dequantization for float32 and float64, widths 1–32, signed int32 values, and the full raw uint32 range. Packing and
unpacking are independently selectable; staged pipelines can use Scalar, BMI2, AVX2, or AVX-512VBMI for those integer
stages. The floating-point feature has its own compiled target, uses `-mavx512f` without enabling additional AVX-512
extensions, and does not depend on the AVX2 or BMI2 build options. Runtime dispatch requires CPUID AVX-512F and OS support for the complete
XMM/YMM/opmask/ZMM state. The API preserves the scalar saturation and NaN rules, honors the active rounding mode, and
uses native unsigned integer-to-float conversions for raw uint32 dequantization. Quantization multiplies in the input
precision, maps NaN to zero, saturates infinities, preserves width-one `[0, 1]` behavior and the full signed width-32
range, and uses masked tails after 16-lane float32 or 8-lane float64 vector loops.

```cpp
#include <pernix/pernix.hpp>

#include <array>
#include <cstddef>
#include <cstdint>

int main() {
    constexpr unsigned bits = 12;
    constexpr std::size_t block_bytes = 64;
    constexpr std::size_t values = block_bytes * 8 / bits;
    constexpr float inverse_scale = 16.0F;
    constexpr float scale = 1.0F / inverse_scale;

    std::array<float, values> input{}, signed_result{}, unsigned_result{};
    std::array<std::int32_t, values> signed_codes{};
    std::array<std::uint32_t, values> raw_codes{};
    for (std::size_t i = 0; i < values; ++i) {
        input[i] = static_cast<float>(i) / 8.0F - 2.0F;
        raw_codes[i] = 0x80000000U + static_cast<std::uint32_t>(i);
    }

    using Quantizer = pernix::Quantizer<pernix::backend::AVX512F, 12, float>;
    using Dequantizer = pernix::Dequantizer<pernix::backend::AVX512F, 12, float>;

    if (Quantizer::quantize(input, inverse_scale, signed_codes) != PERNIX_STATUS_OK) return 1;
    if (Dequantizer::dequantize<std::int32_t>(signed_codes, scale, signed_result) != PERNIX_STATUS_OK) return 2;
    if (Dequantizer::dequantize<std::uint32_t>(raw_codes, scale, unsigned_result) != PERNIX_STATUS_OK) return 3;

    std::array<std::uint8_t, block_bytes> scalar_packed{}, bmi2_packed{}, avx2_packed{};
    using ScalarCompressor = pernix::StagedCompressor<
        pernix::backend::AVX512F, pernix::backend::Scalar,
        pernix::ScalarQuantizationPolicy, pernix::ScalarPackingPolicy, bits, block_bytes, float>;
    using Bmi2Compressor = pernix::StagedCompressor<
        pernix::backend::AVX512F, pernix::backend::BMI2,
        pernix::ScalarQuantizationPolicy, pernix::ScalarPackingPolicy, bits, block_bytes, float>;
    using Avx2Compressor = pernix::StagedCompressor<
        pernix::backend::AVX512F, pernix::backend::AVX2,
        pernix::ScalarQuantizationPolicy, pernix::ScalarPackingPolicy, bits, block_bytes, float>;
    if (ScalarCompressor::compress(input, inverse_scale, scalar_packed) != PERNIX_STATUS_OK) return 4;
    if (Bmi2Compressor::compress(input, inverse_scale, bmi2_packed) != PERNIX_STATUS_OK) return 5;
    if (Avx2Compressor::compress(input, inverse_scale, avx2_packed) != PERNIX_STATUS_OK) return 6;

    std::array<float, values> avx2_restored{};
    using Avx2UnpackAvx512FDequantizer = pernix::StagedDecompressor<
        pernix::backend::AVX2, pernix::backend::AVX512F,
        pernix::ScalarUnpackingPolicy, pernix::ScalarDequantizationPolicy, bits, block_bytes, float>;
    if (Avx2UnpackAvx512FDequantizer::decompress(avx2_packed, scale, avx2_restored, true) != PERNIX_STATUS_OK) return 7;
}
```

Build the compiled stages with `-Dx86_avx512f=enabled`; the example's mixed BMI2 and AVX2 calls also require their
respective build options and runtime CPU support. The AVX512F stage itself does not require the AVX2 or BMI2 options.

### Independent AVX-512VBMI packing and unpacking

On x86-64 builds with `-Dx86_avx512_vbmi=enabled`, `pernix::backend::AVX512VBMI` supplies signed `int32_t` and raw
`uint32_t` packing plus raw `uint32_t` unpacking for widths 1–32 and 64-, 128-, 256-, 512-, and 1024-byte blocks.
It is a compiled-library stage; consumers do not need global AVX-512 compiler flags. The stage requires AVX-512F,
AVX-512BW, and AVX-512VBMI, plus OS support for XMM/YMM/opmask/ZMM state. It does not require AVX-512VBMI2, DQ, VL,
AVX2, or BMI2. A checked operation returns `PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION` when the CPU or OS cannot safely
execute it. The legacy fused VBMI codec remains a separate dispatcher backend.

The integer kernel processes 16 values in a ZMM register and uses full-width `VPERMB` permutations for byte gather and
compaction. Masked byte loads and stores cover the exact packed span; final partial groups use bounded scalar handling.
Signed packing preserves the low `N` two's-complement bits, raw packing masks to `N` bits, and unpacking returns
zero-extended raw values. The code below demonstrates direct signed and raw packing, raw unpacking, AVX-512F+VBMI and
AVX2+VBMI compression/decompression, Scalar+VBMI compression, and VBMI+Scalar decompression.

```cpp
#include <pernix/pernix.hpp>

#include <array>
#include <cstddef>
#include <cstdint>

int main() {
    constexpr unsigned bits = 12;
    constexpr std::size_t block_bytes = 64;
    constexpr std::size_t values = block_bytes * 8 / bits;
    constexpr float inverse_scale = 4.0F;
    constexpr float scale = 1.0F / inverse_scale;

    std::array<std::int32_t, values> signed_values{};
    std::array<std::uint32_t, values> raw_values{}, unpacked{};
    std::array<std::uint8_t, block_bytes> signed_packed{}, raw_packed{};
    std::array<float, values> input{}, f_vbmi_output{}, avx2_vbmi_output{}, scalar_output{};
    std::array<std::uint8_t, block_bytes> f_vbmi_compressed{}, avx2_vbmi_compressed{}, scalar_vbmi_compressed{};
    for (std::size_t i = 0; i < values; ++i) {
        signed_values[i] = static_cast<std::int32_t>(i) - 20;
        raw_values[i] = 0xfedc0000U + static_cast<std::uint32_t>(i);
        input[i] = static_cast<float>(i) / 8.0F - 2.0F;
    }

    using SignedPacker = pernix::Packer<pernix::backend::AVX512VBMI, bits, block_bytes, std::int32_t>;
    using RawPacker = pernix::Packer<pernix::backend::AVX512VBMI, bits, block_bytes, std::uint32_t>;
    using RawUnpacker = pernix::Unpacker<pernix::backend::AVX512VBMI, bits, block_bytes>;
    auto status = SignedPacker::pack(signed_values, signed_packed);
    if (status == PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION) return 0;
    if (status != PERNIX_STATUS_OK) return 1;
    if (RawPacker::pack(raw_values, raw_packed) != PERNIX_STATUS_OK) return 2;
    if (RawUnpacker::unpack(raw_packed, unpacked) != PERNIX_STATUS_OK) return 3;

    using Avx512FAndVbmiCompressor = pernix::StagedCompressor<
        pernix::backend::AVX512F, pernix::backend::AVX512VBMI,
        pernix::ScalarQuantizationPolicy, pernix::ScalarPackingPolicy, bits, block_bytes, float>;
    using VbmiAndAvx512FDecompressor = pernix::StagedDecompressor<
        pernix::backend::AVX512VBMI, pernix::backend::AVX512F,
        pernix::ScalarUnpackingPolicy, pernix::ScalarDequantizationPolicy, bits, block_bytes, float>;
    if (Avx512FAndVbmiCompressor::compress(input, inverse_scale, f_vbmi_compressed) != PERNIX_STATUS_OK) return 4;
    if (VbmiAndAvx512FDecompressor::decompress(f_vbmi_compressed, scale, f_vbmi_output, true) != PERNIX_STATUS_OK) return 5;

    using Avx2AndVbmiCompressor = pernix::StagedCompressor<
        pernix::backend::AVX2, pernix::backend::AVX512VBMI,
        pernix::ScalarQuantizationPolicy, pernix::ScalarPackingPolicy, bits, block_bytes, float>;
    using VbmiAndAvx2Decompressor = pernix::StagedDecompressor<
        pernix::backend::AVX512VBMI, pernix::backend::AVX2,
        pernix::ScalarUnpackingPolicy, pernix::ScalarDequantizationPolicy, bits, block_bytes, float>;
    if (Avx2AndVbmiCompressor::compress(input, inverse_scale, avx2_vbmi_compressed) != PERNIX_STATUS_OK) return 8;
    if (VbmiAndAvx2Decompressor::decompress(avx2_vbmi_compressed, scale, avx2_vbmi_output, true) != PERNIX_STATUS_OK) return 9;

    using ScalarAndVbmiCompressor = pernix::StagedCompressor<
        pernix::backend::Scalar, pernix::backend::AVX512VBMI,
        pernix::ScalarQuantizationPolicy, pernix::ScalarPackingPolicy, bits, block_bytes, float>;
    using VbmiAndScalarDecompressor = pernix::StagedDecompressor<
        pernix::backend::AVX512VBMI, pernix::backend::Scalar,
        pernix::ScalarUnpackingPolicy, pernix::ScalarDequantizationPolicy, bits, block_bytes, float>;
    if (ScalarAndVbmiCompressor::compress(input, inverse_scale, scalar_vbmi_compressed) != PERNIX_STATUS_OK) return 6;
    if (VbmiAndScalarDecompressor::decompress(scalar_vbmi_compressed, scale, scalar_output, true) != PERNIX_STATUS_OK) return 7;
    return 0;
}
```

Enable only the independent VBMI integer stage with `-Dx86_avx512_vbmi=enabled -Dx86_avx512f=disabled`; the latter
controls the separate floating-point backend, not the AVX-512F instructions required by VBMI. For the complete AVX-512F
pipeline, enable both options. AVX2+VBMI pipelines also require `-Dx86_avx2=enabled`; AVX2 and BMI2 stages are
independently controlled by `x86_avx2` and `x86_bmi2`.

### Independent ARM NEON stages

On AArch64 Linux, `-Darm64_neon=enabled` builds the independent `pernix::backend::NEON` stages in a separate compiled
target. The implementation uses baseline ARMv8-A Advanced SIMD and supports float32 and float64 quantization and
dequantization, signed int32 and raw uint32 packing, and raw uint32 unpacking. It covers widths 1–32 and block sizes
64, 128, 256, 512, and 1024 bytes. The generic public API does not include `<arm_neon.h>` and applications do not need
architecture-specific compiler flags.

Quantization multiplies in the input precision, maps NaN to zero, saturates infinities and finite out-of-range values,
and follows the active floating-point rounding mode. Width one preserves `[0, 1]`; width 32 keeps the full signed
int32 range. Unsigned dequantization preserves all raw uint32 values. Packing serializes the low `N` bits of each
value, least-significant bit first, and clears padding. Unpacking returns raw values without sign extension. All four
stages accept tails safely and compose through the existing pipeline and OpenMP APIs. The example
[`examples/cpp/neon_stages.cpp`](examples/cpp/neon_stages.cpp) calls all four stages, uses both signed and unsigned
dequantization, and runs a complete NEON compressor/decompressor pair.

On an AArch64 machine, build and test with:

```bash
meson setup build-neon --buildtype=release -Darm64=enabled -Darm64_neon=enabled -Darm64_sve2=disabled \
  -Dtests=enabled -Dexamples=true -Dopenmp=enabled
meson compile -C build-neon
meson test -C build-neon --print-errorlogs
```

The repository includes a GCC cross file and a QEMU user-mode wrapper for x86-64 development hosts:

```bash
meson setup build-neon-qemu --cross-file cross/aarch64-linux-gnu.ini --buildtype=release \
  -Darm64=enabled -Darm64_neon=enabled -Darm64_sve2=disabled \
  -Dtests=enabled -Dexamples=true -Dbenchmarks=enabled -Dopenmp=enabled
meson compile -C build-neon-qemu
meson test -C build-neon-qemu --print-errorlogs
```

The cross file forces GoogleTest and Google Benchmark to use their Meson subprojects, so host x86 libraries cannot be
selected for the AArch64 binaries. `scripts/aarch64-qemu-wrapper.sh` uses the restricted `cortex-a72` profile by
default and derives the target runtime root from the cross compiler. Set `PERNIX_AARCH64_SYSROOT`,
`PERNIX_AARCH64_CXX`, `PERNIX_QEMU_AARCH64`, or `PERNIX_QEMU_CPU` to override those defaults. For a secondary Clang
cross build, use `cross/aarch64-linux-gnu-clang.ini`; it uses the installed GNU target runtime and can be run with the
same wrapper. Disable the backend with `-Darm64_neon=disabled` to build and test the Scalar-only AArch64 library.

Run the committed tool probes with `scripts/run-aarch64-probes.sh`. It executes real baseline NEON instructions under
`cortex-a72`, then runs predicated baseline SVE under an SVE-only `a64fx` profile and at all 16 architectural vector
lengths from 16 through 256 bytes under QEMU `max`. It also runs an SVE2-specific rounded multiply-accumulate probe
at representative lengths. These probes are development-tool checks; PERNIX's production NEON
stages do not use SVE or SVE2. The benchmark registry exposes the typed NEON stages under `cpu/arm64-neon/` and
mixed or complete staged codecs under `cpu/arm64-neon+scalar/`, `cpu/scalar+arm64-neon/`, and
`cpu/arm64-neon+arm64-neon/`. For example, filter for a pack correctness preflight with
`--benchmark_filter='^cpu/arm64-neon/pack/.*bits:12/block:64/size:single/.*'`. QEMU validates functionality and
instruction execution only; its timings must not be used as native performance results.

### Independent baseline ARM SVE stages

On AArch64 Linux, `-Darm64_sve=enabled` builds the independent `pernix::backend::SVE` quantize, dequantize, pack, and
unpack stages in their own compiled target. They require baseline SVE and do not require SVE2. Compiler auto-vectorization
is disabled for this target because a compiler-generated scalable mask in scalar packing-plan setup mishandled
non-power-of-two lane counts; explicit SVE intrinsics remain enabled. The stages support
float32 and float64, widths 1–32, all five block sizes, signed int32 packing, raw uint32 packing, and raw uint32
unpacking. Checked calls reject unavailable CPUs before entering the SVE target, and applications do not need SVE
compiler flags. SVE types and `<arm_sve.h>` stay out of public headers.

The scalable kernels use runtime lane counts and predicates for tails. Quantization follows the active floating-point
rounding mode and preserves NaN, infinity, saturation, and width-one semantics. Dequantization supports signed and
full-range unsigned values. Packing forms each 32-bit output word from gathered input fields, then writes exactly the
requested block bytes; unpacking gathers from bounded block-local scratch storage. Both preserve the little-endian
bitstream and zero padding, independent of vector length. Batch calls retain per-block boundaries, while the production
sequential and OpenMP policies can compose the four stages independently.

Linux assigns SVE vector length per thread. PERNIX reads the executing thread's active lane count inside each kernel and
does not change or cache a process-wide vector length. This lets OpenMP workers operate correctly even when their
configured vector lengths differ. See the [Arm ACLE](https://arm-software.github.io/acle/main/acle.html) for the SVE
programming model and [Linux SVE prctl documentation](https://www.kernel.org/pub/linux/docs/man-pages/book/man-pages-6.9.1.pdf#page=1241)
for per-thread vector-length controls.

The stage example calls each independent operation, exercises signed and raw integer representations, demonstrates both
floating-point precisions, and runs complete SVE and Scalar/SVE pipelines:
[`examples/cpp/sve_stages.cpp`](examples/cpp/sve_stages.cpp).

```cpp
using SVE = pernix::backend::SVE;
using Quantizer = pernix::Quantizer<SVE, 12, float>;
using Packer = pernix::Packer<SVE, 12, 64, pernix::detail::SignedQuantizedValue>;
using Unpacker = pernix::Unpacker<SVE, 12, 64>;
using Dequantizer = pernix::Dequantizer<SVE, 12, float>;

Quantizer::quantize(input, inverse_scale, signed_codes);
Packer::pack(signed_codes, compressed);
Unpacker::unpack(compressed, raw_codes);
for (std::size_t i = 0; i < raw_codes.size(); ++i)
    signed_codes[i] = pernix::detail::sign_extend<12>(raw_codes[i]);
Dequantizer::dequantize<pernix::detail::SignedQuantizedValue>(signed_codes, scale, restored);

using Compressor = pernix::StagedCompressor<
    SVE, SVE, pernix::ScalarQuantizationPolicy, pernix::ScalarPackingPolicy, 12, 64, float>;
using Decompressor = pernix::StagedDecompressor<
    SVE, SVE, pernix::ScalarUnpackingPolicy, pernix::ScalarDequantizationPolicy, 12, 64, float>;
Compressor::compress(input, inverse_scale, compressed);
Decompressor::decompress(compressed, scale, restored, true);
```

For GCC or Clang cross compilation, use the repository's AArch64 cross files. These commands configure a complete
SVE+NEON build or an SVE-only stage build:

```bash
meson setup build-sve-qemu --cross-file cross/aarch64-linux-gnu.ini --buildtype=release \
  -Darm64=enabled -Darm64_neon=enabled -Darm64_sve=enabled -Darm64_sve2=disabled \
  -Dtests=enabled -Dexamples=true -Dbenchmarks=enabled -Dopenmp=enabled
meson compile -C build-sve-qemu

meson setup build-sve-only --cross-file cross/aarch64-linux-gnu.ini --buildtype=release \
  -Darm64=enabled -Darm64_neon=disabled -Darm64_sve=enabled -Darm64_sve2=disabled \
  -Dtests=enabled -Dexamples=true -Dbenchmarks=disabled -Dopenmp=disabled
meson compile -C build-sve-only
```

Run the SVE example under the restricted SVE-only `a64fx` profile, then execute the independent width/block oracle
matrix at every requested architectural vector length using the same compiled test binary:

```bash
PERNIX_QEMU_CPU=a64fx scripts/aarch64-qemu-wrapper.sh build-sve-qemu/examples/pernix_example_sve_stages
scripts/run-aarch64-probes.sh
scripts/run-aarch64-sve-vl-matrix.sh build-sve-qemu
```

The matrix records the actual `svcnt*` length and binary hash, checks all 16 lengths from 128 to 2048 bits (including
non-power-of-two lane counts), and verifies serialized-byte equality and decoding across runs. The benchmark registry
exposes SVE stages under `cpu/arm64-sve/` and staged pipelines under `cpu/arm64-sve+scalar/`,
`cpu/scalar+arm64-sve/`, `cpu/arm64-sve+arm64-sve/`, `cpu/arm64-sve+arm64-neon/`, and
`cpu/arm64-neon+arm64-sve/`. Its JSON context reports the observed main-thread and OpenMP-worker vector lengths when
SVE is available. QEMU results establish functionality only; native SVE performance must be measured on physical
SVE hardware.

### Independent ARM SVE2 packing and unpacking

`-Darm64_sve2=enabled` builds a separate, scalable SVE2 integer-stage target alongside the existing legacy SVE2 codec.
The public stage tag is `pernix::backend::SVE2`; it provides signed and raw `Packer` operations and raw `Unpacker`
operations for widths 1–32 and block sizes 64, 128, 256, 512, and 1024 bytes. It intentionally does not provide
SVE2 quantization or dequantization. Compose it with Scalar, NEON, or baseline SVE floating-point stages.

The runtime check requires both Linux `HWCAP_SVE` and `HWCAP2_SVE2`. The isolated target uses
`-march=armv8-a+sve2 -msve-vector-bits=scalable -fno-lto`; its compiler flags do not propagate to consumers or the
baseline SVE target. The implementation uses baseline SVE2 only. It does not require SVE2-BITPERM, SVE2.1, SME,
cryptographic extensions, dot product, or i8mm.

Packing assembles 32-bit output words, extracts each byte with unsigned saturating narrow-bottom operations after
masking each byte to 0–255, then uses a predicated four-way byte store. This avoids the baseline SVE packer's output
word scratch array while retaining exact little-endian bitstream bytes and zero padding. Unpacking copies exactly one
block into bounded word scratch, loads two contiguous scalable word vectors, then uses SVE2 `TBL` across both vectors
to gather each field's source word and its optional spill word before the standard variable shifts and mask. The
lookup indices are
32-bit word indices: even at a 256-byte VL the two-vector table has at most 128 word entries, so every valid index is
representable. Neither algorithm assumes a fixed or power-of-two VL; each call reads the executing thread's active
vector length.

This example exercises signed packing, raw packing, raw unpacking, the SVE+SVE2 compression/decompression pipeline,
and the Scalar+SVE2 pipeline:

```bash
meson setup build-sve2-qemu --cross-file cross/aarch64-linux-gnu.ini --buildtype=release \
  -Darm64=enabled -Darm64_neon=enabled -Darm64_sve=enabled -Darm64_sve2=enabled \
  -Dtests=enabled -Dexamples=true -Dbenchmarks=enabled -Dopenmp=enabled
meson compile -C build-sve2-qemu -j 2
PERNIX_QEMU_CPU=max scripts/aarch64-qemu-wrapper.sh build-sve2-qemu/examples/pernix_example_sve2_stages
```

For a build where only Scalar and SVE2 are compiled, use `-Darm64_neon=disabled -Darm64_sve=disabled` while keeping
`-Darm64_sve2=enabled`. `scripts/run-aarch64-sve-vl-matrix.sh build-sve2-qemu` reuses one test binary and library at
all 16 architectural VLs, verifies the reported SVE/SVE2 HWCAP values and actual VL, compares oracle bytes, and
cross-decodes the shared serialization artifact. It also checks that a64fx (SVE without SVE2) and cortex-a72 (NEON
without SVE) reject explicit SVE2 calls without modifying outputs. SVE2 stage and mixed-pipeline benchmarks use the
existing benchmark registry; filter with `arm64-sve2`, `scalar+arm64-sve2`, `arm64-neon+arm64-sve2`, or
`arm64-sve+arm64-sve2`. QEMU timings are functional smoke results, not native performance measurements.

### Independent AVX2 stage example

Enable the compiled stages with `-Dx86_avx2=enabled -Dx86_bmi2=disabled`; consumers link the compiled PERNIX library
and do not need `-mavx2`. Each operation returns a status so applications can handle an unavailable runtime backend.
This C++ example demonstrates signed and raw AVX2 packing, raw AVX2 unpacking, complete AVX2 pipelines, Scalar+AVX2
compression, AVX2+Scalar decompression, and optional BMI2 mixed stages.

```cpp
#include <pernix/pernix.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

int main() {
    constexpr unsigned bits = 12;
    constexpr std::size_t block_bytes = 64;
    constexpr std::size_t values = block_bytes * 8 / bits;
    constexpr float inverse_scale = 16.0F;
    constexpr float scale = 1.0F / inverse_scale;

    std::array<float, values> input{};
    for (std::size_t i = 0; i < values; ++i) input[i] = static_cast<float>(i) / 8.0F - 2.0F;

    std::array<std::int32_t, values> quantized{};
    std::array<std::uint32_t, values> raw{};
    std::array<float, values> signed_values{}, unsigned_values{};

    using Avx2Quantizer = pernix::Quantizer<pernix::backend::AVX2, bits, float>;
    if (const auto status = Avx2Quantizer::quantize(input, inverse_scale, quantized);
        status == PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION) return 0;
    else if (status != PERNIX_STATUS_OK) return 1;

    if (pernix::Dequantizer<pernix::backend::AVX2, bits, float>::dequantize<std::int32_t>(
            quantized, scale, signed_values) != PERNIX_STATUS_OK) return 2;

    raw.fill(std::numeric_limits<std::uint32_t>::max());
    if (pernix::Dequantizer<pernix::backend::AVX2, bits, float>::dequantize<std::uint32_t>(
            raw, scale, unsigned_values) != PERNIX_STATUS_OK) return 3;

    std::array<std::uint8_t, block_bytes> avx2_signed_packed{}, avx2_raw_packed{};
    using Avx2SignedPacker = pernix::Packer<pernix::backend::AVX2, bits, block_bytes, std::int32_t>;
    using Avx2RawPacker = pernix::Packer<pernix::backend::AVX2, bits, block_bytes, std::uint32_t>;
    if (Avx2SignedPacker::pack(quantized, avx2_signed_packed) != PERNIX_STATUS_OK) return 4;
    if (Avx2RawPacker::pack(raw, avx2_raw_packed) != PERNIX_STATUS_OK) return 5;

    std::array<std::uint32_t, values> unpacked{};
    if (pernix::Unpacker<pernix::backend::AVX2, bits, block_bytes>::unpack(
            avx2_raw_packed, unpacked) != PERNIX_STATUS_OK) return 6;
    constexpr std::uint32_t raw_mask = (std::uint32_t{1} << bits) - 1U;
    for (std::size_t i = 0; i < values; ++i) if (unpacked[i] != (raw[i] & raw_mask)) return 13;

    std::array<std::uint8_t, block_bytes> avx2_packed{}, scalar_avx2_packed{};
    using Avx2Avx2Compressor = pernix::StagedCompressor<
        pernix::backend::AVX2, pernix::backend::AVX2,
        pernix::ScalarQuantizationPolicy, pernix::ScalarPackingPolicy,
        bits, block_bytes, float>;
    if (Avx2Avx2Compressor::compress(input, inverse_scale, avx2_packed) != PERNIX_STATUS_OK) return 7;

    using ScalarAvx2Compressor = pernix::StagedCompressor<
        pernix::backend::Scalar, pernix::backend::AVX2,
        pernix::ScalarQuantizationPolicy, pernix::ScalarPackingPolicy,
        bits, block_bytes, float>;
    if (ScalarAvx2Compressor::compress(input, inverse_scale, scalar_avx2_packed) != PERNIX_STATUS_OK) return 8;

    std::array<std::uint8_t, block_bytes> scalar_packed{};
    using ScalarCompressor = pernix::StagedCompressor<
        pernix::backend::Scalar, pernix::backend::Scalar,
        pernix::ScalarQuantizationPolicy, pernix::ScalarPackingPolicy,
        bits, block_bytes, float>;
    if (ScalarCompressor::compress(input, inverse_scale, scalar_packed) != PERNIX_STATUS_OK) return 14;
    if (avx2_packed != scalar_packed || scalar_avx2_packed != scalar_packed) return 15;

    std::array<float, values> avx2_restored{}, mixed_restored{};
    using Avx2Avx2Decompressor = pernix::StagedDecompressor<
        pernix::backend::AVX2, pernix::backend::AVX2,
        pernix::ScalarUnpackingPolicy, pernix::ScalarDequantizationPolicy,
        bits, block_bytes, float>;
    if (Avx2Avx2Decompressor::decompress(avx2_packed, scale, avx2_restored, true) != PERNIX_STATUS_OK) return 9;

    using Avx2ScalarDecompressor = pernix::StagedDecompressor<
        pernix::backend::AVX2, pernix::backend::Scalar,
        pernix::ScalarUnpackingPolicy, pernix::ScalarDequantizationPolicy,
        bits, block_bytes, float>;
    if (Avx2ScalarDecompressor::decompress(avx2_packed, scale, mixed_restored, true) != PERNIX_STATUS_OK) return 10;
    std::array<float, values> scalar_restored{};
    using ScalarDecompressor = pernix::StagedDecompressor<
        pernix::backend::Scalar, pernix::backend::Scalar,
        pernix::ScalarUnpackingPolicy, pernix::ScalarDequantizationPolicy,
        bits, block_bytes, float>;
    if (ScalarDecompressor::decompress(scalar_packed, scale, scalar_restored, true) != PERNIX_STATUS_OK) return 16;
    if (avx2_restored != scalar_restored || mixed_restored != scalar_restored) return 17;

    std::array<std::uint8_t, block_bytes> bmi2_packed{};
    using Avx2Bmi2Compressor = pernix::StagedCompressor<
        pernix::backend::AVX2, pernix::backend::BMI2,
        pernix::ScalarQuantizationPolicy, pernix::ScalarPackingPolicy,
        bits, block_bytes, float>;
    const auto bmi2_status = Avx2Bmi2Compressor::compress(input, inverse_scale, bmi2_packed);

    if (bmi2_status != PERNIX_STATUS_OK && bmi2_status != PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION) return 11;

    using Bmi2Avx2Decompressor = pernix::StagedDecompressor<
        pernix::backend::BMI2, pernix::backend::AVX2,
        pernix::ScalarUnpackingPolicy, pernix::ScalarDequantizationPolicy,
        bits, block_bytes, float>;
    if (bmi2_status == PERNIX_STATUS_OK) {
        std::array<float, values> restored{};
        if (Bmi2Avx2Decompressor::decompress(bmi2_packed, scale, restored, true) != PERNIX_STATUS_OK) return 12;
    }
    return 0;
}
```

## Execution policies

Existing calls remain sequential. `pernix::execution::Sequential` explicitly selects the same execution strategy;
`pernix::execution::OpenMP` selects optional production parallel execution. Configure the Meson build with
`-Dopenmp=enabled`, `disabled`, or `auto`. OpenMP is a production library dependency when enabled and does not require
benchmarks or tests. Explicit OpenMP requests return `PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION` if it is unavailable;
`pernix::execution::openmp_available()` reports the library or header-only configuration.

The following example uses 16 independent blocks. All calls return a status, which a real application should check.

```cpp
using Scalar = pernix::backend::Scalar;
using Codec = pernix::Pipeline<Scalar, 12, 64, float>;
constexpr std::size_t per_block = 64 * 8 / 12;
constexpr u32 blocks = 16;
std::array<float, per_block * blocks> input{}, output{};
std::array<i32, per_block * blocks> quantized{};
std::array<u32, per_block * blocks> raw{};
std::array<u8, 64 * blocks> packed{};
pernix::execution::OpenMP policy{.threads = 4};
pernix::execution::Report report;

pernix::Quantizer<Scalar, 12, float>::quantize(input, 16.0f, quantized, policy, &report);
pernix::Packer<Scalar, 12, 64, i32>::pack_blocks(quantized, packed, blocks, policy, &report);
pernix::Unpacker<Scalar, 12, 64>::unpack_blocks(packed, raw, blocks, policy, &report);
pernix::Dequantizer<Scalar, 12, float>::dequantize<i32>(quantized, 0.0625f, output, policy, &report);
Codec::FusedCompressor::compress_blocks(input, 16.0f, packed, blocks, policy, &report);
Codec::FusedDecompressor::decompress_blocks(packed, 0.0625f, output, blocks, true, policy, &report);
Codec::StagedCompressor::compress_blocks(input, 16.0f, packed, blocks, policy, &report);
Codec::StagedDecompressor::decompress_blocks(packed, 0.0625f, output, blocks, true, policy, &report);
```

`threads=0` uses the OpenMP runtime default; positive values request a team size. Requests are bounded by the runtime
thread limit, processors available to OpenMP, and independent work units. `Report` records the request, actual team size,
effective policy, and fallback reason. The default threshold is 16 KiB of estimated logical work per worker; set
`min_bytes_per_thread` to change it, or set `force_parallel=true` to measure the OpenMP path even for small work. A call
inside an existing OpenMP region executes its assigned workload sequentially, including when forced. The library does
not change OpenMP global settings. `OMP_NUM_THREADS`, `OMP_PROC_BIND`, `OMP_PLACES`, `OMP_THREAD_LIMIT`, and
`OMP_DYNAMIC` remain under the caller's control.

The independent BMI2 packer and unpacker use these same policy overloads. The independent AVX2 quantization,
dequantization, packing, and unpacking stages expose the same policy overloads. For example,
`pernix::Packer<pernix::backend::BMI2, 12, 64, i32>::pack_blocks(...)` and
`pernix::Unpacker<pernix::backend::BMI2, 12, 64>::unpack_blocks(...)` share the production sequential, forced OpenMP,
and automatic small-workload fallback behavior. Mixed scalar/BMI2 pipelines inherit those policies without a BMI2-specific
executor. AVX2 stages compose with one another or with Scalar and BMI2 stages through `StagedCompressor` and
`StagedDecompressor`; the fused `X86Bmi2` dispatcher remains a separate codec.

## Explicit staged and fused pipeline strategies

`pernix::Pipeline` accepts a pipeline strategy separately from its sequential or OpenMP execution policy. The
`Staged` strategy runs the selected independent stage pair. The `Fused` strategy requests a specialized register-level
pipeline when the selected stage pair has one. The report records both the requested and actual strategy, the fallback
reason, and the execution-policy report. Custom stage policies use the staged path so their behavior is preserved.
`Automatic` strategy uses the selected generic staged path as its conservative default; it does not claim that fusion is
always faster. `Compressor` and `Decompressor` retain their compile-time selected behavior.

The compiled fused pairs are AVX2 quantization with AVX2 packing, AVX2 quantization with BMI2 packing, and AVX-512F
quantization with AVX-512VBMI packing. Decompression uses the corresponding reverse pairs: AVX2 unpacking with AVX2
dequantization, BMI2 unpacking with AVX2 dequantization, and AVX-512VBMI unpacking with AVX-512F dequantization.
They support widths 1–32, all five block sizes, float32 and float64, signed and unsigned decompression, and batch
execution. AVX2 fusion requires AVX2 and OS XMM/YMM state support; AVX2/BMI2 fusion also requires BMI2. AVX-512F/VBMI
fusion requires AVX-512F, AVX-512BW, AVX-512VBMI, and OS XMM/YMM/opmask/ZMM state support. It does not require
AVX-512DQ or AVX-512VL. These internal kernels do not expose vector register types in the public API.

AArch64 builds with the corresponding options also provide NEON/NEON, SVE/SVE, and SVE/SVE2 fused compression and
their reverse decompression pairs. NEON fusion uses baseline ARMv8-A Advanced SIMD. Baseline SVE fusion is compiled
for scalable SVE and does not require SVE2; SVE/SVE2 reuses its SVE numerical processing and adds the SVE2 integer
packing or unpacking operations. The scalable kernels query lane counts in the executing thread and support every
architectural vector length from 16 to 256 bytes. All three pairs cover widths 1–32, the five block sizes, float32 and
float64, and signed or unsigned decompression. Custom stage policies continue through generic staged execution.

The compiled example [`examples/cpp/arm64_fusion.cpp`](examples/cpp/arm64_fusion.cpp) runs the available ARM fused pair
for both floating-point types and checks its compressed bytes and decoded values against the generic staged pipeline.
Build it with the matching ARM backend options, then run it on compatible hardware or through the QEMU wrapper. The
extended `scripts/run-aarch64-sve-vl-matrix.sh` runs the fused correctness matrix at all 16 vector lengths, verifies
cross-length serialized bytes and decoding, checks thread-local vector lengths where supported, and exercises the
NEON-only and SVE-only CPU profiles. Its QEMU runs establish correctness and instruction availability only; native ARM
performance must be measured on ARM hardware.

For a complete cross-build with all three fused pairs and their benchmark registrations:

```bash
meson setup build-arm64-fusion --cross-file cross/aarch64-linux-gnu.ini --buildtype=release \
  -Darm64=enabled -Darm64_neon=enabled -Darm64_sve=enabled -Darm64_sve2=enabled \
  -Dtests=enabled -Dexamples=true -Dbenchmarks=enabled -Dopenmp=enabled
meson compile -C build-arm64-fusion -j 2
PERNIX_QEMU_CPU=max,sve-default-vector-length=48 \
  scripts/aarch64-qemu-wrapper.sh build-arm64-fusion/examples/pernix_example_arm64_fusion
scripts/run-aarch64-sve-vl-matrix.sh build-arm64-fusion
```

The fused benchmark names use `cpu/arm64-neon+arm64-neon/`, `cpu/arm64-sve+arm64-sve/`, and
`cpu/arm64-sve+arm64-sve2/`; filter for the complete compression and decompression operations with
`--benchmark_filter='^cpu/(arm64-neon[+]arm64-neon|arm64-sve[+]arm64-sve|arm64-sve[+]arm64-sve2)/(compress|decompress)/.*'`.

```cpp
#include <pernix/pernix.hpp>

#include <array>
#include <cstddef>
#include <cstdint>

int main() {
    constexpr unsigned bits = 12;
    constexpr std::size_t block_bytes = 64;
    constexpr std::size_t values = block_bytes * 8 / bits;
    using Avx2Pipeline = pernix::Pipeline<
        pernix::backend::AVX2, bits, block_bytes, float,
        pernix::backend::AVX2, pernix::backend::AVX2,
        pernix::ScalarQuantizationPolicy, pernix::ScalarPackingPolicy,
        pernix::backend::AVX2, pernix::backend::AVX2,
        pernix::ScalarUnpackingPolicy, pernix::ScalarDequantizationPolicy>;

    std::array<float, values> input{}, restored{};
    std::array<std::uint8_t, block_bytes> compressed{};
    pernix::PipelineReport report{};
    const auto status = Avx2Pipeline::compress(
        input, 4.0F, compressed, pernix::PipelineStrategy::Fused,
        pernix::execution::Sequential{}, &report);
    if (status != PERNIX_STATUS_OK) return 1;

    const auto decompress_status = Avx2Pipeline::decompress(
        compressed, 0.25F, restored, true, pernix::PipelineStrategy::Fused,
        pernix::execution::Sequential{}, &report);
    if (decompress_status != PERNIX_STATUS_OK) return 2;

    if (report.actual != pernix::PipelineStrategy::Fused ||
        report.fallback != pernix::PipelineFallbackReason::None) return 3;
    return 0;
}
```

Use `PipelineStrategy::Staged` to force generic stage composition when comparing algorithms. A custom policy also
selects the staged path and reports `PipelineFallbackReason::CustomPolicy`. A requested fused backend that is not
compiled or is unsafe on the current CPU reports its fallback reason; the returned status still indicates whether the
staged stages can execute. Sequential and OpenMP calls use the production batch executor for either strategy.

For dynamic independent-stage composition, use `RuntimePipelineDispatcher`. Its request selects a numerical backend
and an integer backend independently, then resolves width- and layout-specialized callbacks once when the dispatcher
is created. It supports the existing stage pairs, runs the generic staged path in bounded two-block tiles, and keeps
worker-local scratch bounded independently of total batch size.
`StageBackend::Automatic` resolves to Scalar. `PipelineStrategy::Automatic` resolves to Staged, which is the stable
default while representative native ranking data is incomplete. Explicit `Fused` requests require a registered,
canonical fused pair and never report staged fallback as fused. The dispatcher reports the actual selected stage pair
and strategy. Custom policies remain available through typed `Pipeline` composition. The header-only target retains
Scalar runtime-pair functionality; non-Scalar runtime stages require the compiled library.

For dynamic selection of a complete modern fused implementation, a compiled-library consumer can also use
`FusedPipelineDispatcher`. It resolves an explicit implementation or the deterministic first eligible entry in the
fused registry, holds that immutable descriptor, and reports the actual implementation on each call. The registry order
is a tie-break only; it is not a fastest-backend claim. Explicit unavailable requests fail during creation. This API
accepts all supported bit widths and block sizes at runtime. Complete legacy codecs remain available through the
existing `Dispatcher` and are not promoted to canonical Auto selection.

```cpp
#include <pernix/pernix.hpp>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

int main() {
    constexpr std::uint8_t bits = 12;
    constexpr std::uint32_t block_bytes = 64;
    constexpr std::uint32_t blocks = 2;
    const std::size_t values = (block_bytes * 8U) / bits * blocks;
    std::vector<float> input(values, 0.5F);
    std::vector<std::uint8_t> compressed(block_bytes * blocks);
    std::vector<float> restored(values);

    pernix::RuntimePipelineRequest request{
        bits, block_bytes, pernix::StageBackend::X86Avx2, pernix::StageBackend::X86Bmi2,
        pernix::PipelineStrategy::Staged};
    pernix::RuntimePipelineDispatcher dispatcher;
    const auto selected = pernix::RuntimePipelineDispatcher::create(request, dispatcher);
    if (selected == PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION) return 0; // The requested CPU pair is unavailable.
    if (selected != PERNIX_STATUS_OK) return 1;

    pernix::RuntimePipelineReport report{};
    if (dispatcher.compress_blocks(std::span<const float>(input), 4.0F,
                                   std::span<std::uint8_t>(compressed), blocks, &report) != PERNIX_STATUS_OK)
        return 2;
    if (dispatcher.decompress_blocks(std::span<const std::uint8_t>(compressed), 0.25F,
                                     std::span<float>(restored), blocks, true, &report) != PERNIX_STATUS_OK)
        return 3;
    return report.actual_strategy == pernix::PipelineStrategy::Staged ? 0 : 4;
}
```

Use the typed `Pipeline` and `StagedCompressor` / `StagedDecompressor` interfaces when selecting custom policies or
when stage policy types must remain compile-time visible. The runtime dispatcher deliberately accepts only the built-in
canonical stage algorithms.

```cpp
#include <pernix/pernix.hpp>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

int main() {
    constexpr std::uint8_t bits = 12;
    constexpr std::uint32_t block_bytes = 64;
    constexpr std::uint32_t blocks = 1;
    const std::size_t values = (block_bytes * 8U) / bits;
    std::vector<float> input(values, 0.5F);
    std::vector<std::uint8_t> compressed(block_bytes * blocks);

    pernix::FusedPipelineDispatcher dispatcher;
    if (pernix::FusedPipelineDispatcher::create(pernix::FusedPipelineBackend::Automatic, dispatcher) != PERNIX_STATUS_OK)
        return 1;

    pernix::FusedPipelineReport report{};
    if (dispatcher.compress_blocks(bits, block_bytes, std::span<const float>(input), 4.0F,
                                   std::span<std::uint8_t>(compressed), blocks, &report) != PERNIX_STATUS_OK)
        return 2;
    // report.actual_backend identifies the selected fused implementation.
    return report.actual_strategy == pernix::PipelineStrategy::Fused ? 0 : 3;
}
```

Parallel operations require nonoverlapping input and output buffers and validate the whole workload before launching
workers. Workers process contiguous complete blocks or value ranges; staged buffers are private. A worker error is
reported using the lowest failing worker index, and output may be partially written. Worker exceptions are translated to
status codes. The initiating thread's rounding mode is applied to workers and each worker's prior rounding mode is
restored. Floating-point exception flags are not collected across the team; flags raised by work executed on the caller's
own OpenMP thread may remain set in the caller. Independent callers may share a configured dispatcher when they use
disjoint buffers and do not destroy or move it during calls.

Built-in staged batch pipelines validate backend availability once per request and reuse bounded intermediate storage
within each worker's contiguous block range. Custom policies still receive the same per-block stage calls and keep the
generic staged semantics. Fused batch kernels also receive contiguous block ranges, while each compressed block keeps
its independent byte boundary. `Report::actual_threads` and `PipelineReport::execution.actual_threads` contain the
team size observed by that call; automatic policy requests can fall back to sequential execution below the configured
minimum work size.

Compiled-library consumers use `pernix.pc`; static consumers should use `pkg-config --static`. A sequential header-only
consumer uses `pernix-header-only.pc`. Explicit OpenMP header-only consumption uses `pernix-header-only-openmp.pc`, or
defines `PERNIX_HEADER_ONLY_OPENMP` and supplies the compiler and linker OpenMP flags. The additive C batch functions
`pernix_compress_blocks_f32_ex`, `pernix_compress_blocks_f64_ex`, and corresponding decompression functions accept a
size-versioned `pernix_execution_options` and optional `pernix_execution_report`; the original C and Fortran calls remain
sequential. The legacy stdpar backend remains available as a compatibility wrapper around shared scalar helpers.

For example, after creating a C dispatcher, a batch can request forced OpenMP as follows:

```c
pernix_execution_options options = {
    .struct_size = sizeof(options), .policy = PERNIX_EXECUTION_OPENMP,
    .threads = 4, .flags = PERNIX_EXECUTION_FORCE_PARALLEL, .min_bytes_per_thread = 16384
};
pernix_execution_report report = {.struct_size = sizeof(report)};
pernix_status status = pernix_compress_blocks_f32_ex(dispatcher, bits, block_bytes, input,
                                                      inverse_scale, output, blocks, &options, &report);
```

Applications own and initialize their buffers and therefore control first-touch memory placement. Contiguous ranges
improve locality but adjacent worker boundaries can still share cache lines when buffers are unaligned. A future backend
provides native batch kernels, registers its operation and thread-safety capabilities, and maps its typed backend to the
registered backend ID; stage policies used in a staged parallel pipeline must declare `thread_safe`.

## API Contracts

All public compression and decompression calls return `pernix_status` (`pernix::Status` in C++).

Status values:

* `PERNIX_STATUS_OK`: success
* `PERNIX_STATUS_INVALID_ARGUMENT`: null pointer, invalid span size, zero block count, or invalid scale
* `PERNIX_STATUS_UNSUPPORTED_BIT_WIDTH`: bit width outside `1..32`
* `PERNIX_STATUS_UNSUPPORTED_BACKEND`: backend enum value is unknown
* `PERNIX_STATUS_UNSUPPORTED_BLOCK_SIZE`: block size is not supported
* `PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION`: backend or requested kernel is not built or is unavailable on this CPU
* `PERNIX_STATUS_OUT_OF_MEMORY`: a C dispatcher handle could not be allocated (the compiled C++ dispatcher uses the same handle)

Use `pernix::status_string(status)` or `pernix_status_string(status)` for readable names.

For one block:

* compression reads at least `(block_size * 8) / bit_width` `float` or `double` values
* compression writes exactly `block_size` bytes
* decompression reads exactly `block_size` bytes
* decompression writes at least `(block_size * 8) / bit_width` `float` or `double` values

For `*_blocks` calls, multiply those sizes by `blocks`. `blocks == 0` is invalid. The C ABI validates null pointers and
basic parameters, but it cannot validate buffer lengths. The C++ `std::span` wrappers validate span sizes before calling
the lower-level kernels.

The `_f32` APIs operate on `float` data and take `float` scale values. The `_f64` APIs operate on `double` data and take
`double` scale values. Both use the same packed integer block format for a given bit width.

Given the same backend, inputs, bit width, scale, and sign mode, behavior is deterministic. Different backends are
tested
for compatible results, but exact floating-point details should not be treated as a cross-backend ABI guarantee beyond
the
documented quantization model.

## Backends

`PERNIX_BACKEND_FALLBACK` is the portable scalar backend and is always available. Create a dispatcher once before
processing data, then reuse it for compression and decompression. `PERNIX_BACKEND_AUTO` resolves to the canonical Scalar
complete codec when the dispatcher is created. This conservative choice prevents automatic selection of legacy kernels
whose exceptional-value numerical behavior has not been proven equivalent. Explicit `PERNIX_BACKEND_*` requests remain
available for those legacy codecs. For modern complete fused pipelines, use `FusedPipelineDispatcher`; automatic
selection there filters compiled, runtime-safe, canonical fused implementations and chooses the first eligible registry
entry without claiming it is fastest. The selected implementation stays fixed for that dispatcher's lifetime.
The C++ `Dispatcher` is move-only. In compiled builds it owns and releases a dispatcher handle; the C API exposes
explicit create and destroy functions. Compiled C++ and C calls share the library registry; the header-only C++ target
uses the same registry definitions inline.

Current backend enum values:

* `PERNIX_BACKEND_AUTO`
* `PERNIX_BACKEND_FALLBACK`
* `PERNIX_BACKEND_X86_AVX2`
* `PERNIX_BACKEND_X86_BMI2`
* `PERNIX_BACKEND_X86_AVX512_VBMI`
* `PERNIX_BACKEND_ARM64_NEON`
* `PERNIX_BACKEND_ARM64_SVE`
* `PERNIX_BACKEND_FALLBACK_STDPAR`

`Dispatcher::create(Backend::Auto, ...)` resolves to the canonical Scalar complete codec and holds that selection for its
lifetime. One-shot API calls resolve their request for each operation. If an explicitly selected backend has no kernel for
an operation or configuration, that call returns `PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION`. ARM64 provides independent
NEON, SVE, and SVE2 stages plus modern fused pipelines; legacy ARM complete codecs retain their narrower registered
capabilities.

x86 SIMD kernels are compiled with per-source ISA flags when enabled. Generic dispatch and fallback code are built for
the baseline target. The stdpar fallback is
disabled by default. `-Dstdpar=enabled` exposes its legacy dispatch backend in the header-only target; the compiled
library currently retains the public enum but does not register that backend. Its 8-value grouped implementation uses
sequential `std::for_each_n` by default. Defining
`PERNIX_STDPAR_USE_PARALLEL_POLICY` opts into `std::execution::par_unseq` when the selected standard library provides
that execution policy; Meson does not set this macro. This legacy backend is separate from the explicit sequential and
OpenMP execution policies documented above.

The independent BMI2 and AVX2 stages are listed in the C++ stage registry, not as `pernix_backend` values. BMI2
packing requires BMI2 alone; AVX2 stages require AVX2 and OS XMM/YMM state support, without BMI2. The older
`PERNIX_BACKEND_X86_BMI2` enum identifies its legacy AVX2+BMI2 complete codec, while the modern AVX2+BMI2
register-fused pipeline is selected through `FusedPipelineDispatcher` or the typed pipeline API.

## C++ Example

```cpp
#include <pernix/pernix.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

int main() {
    constexpr u8 bit_width = 16;
    constexpr u32 block_size = pernix::compressed_block_size();
    constexpr usize elements = pernix::elements_per_block(bit_width);

    std::array<float, elements> input{};
    for (usize i = 0; i < input.size(); ++i) {
        input[i] = std::sin(static_cast<float>(i) * 0.25f);
    }

    float bmax = 0.0f;
    for (float value : input) {
        bmax = std::max(bmax, std::abs(value));
    }

    float scale = 0.0f;
    float inverse_scale = 0.0f;
    if (pernix::decompression_scale_from_bmax(bmax, bit_width, scale) != PERNIX_STATUS_OK ||
        pernix::inverse_scale(scale, inverse_scale) != PERNIX_STATUS_OK) {
        return 1;
    }

    std::array<u8, block_size> compressed{};
    std::array<float, elements> restored{};

    pernix::Dispatcher dispatcher;
    if (pernix::Dispatcher::create(pernix::Backend::Fallback, dispatcher) != PERNIX_STATUS_OK) {
        return 2;
    }
    if (dispatcher.compress_block(bit_width, block_size, input, inverse_scale, compressed) != PERNIX_STATUS_OK) {
        return 3;
    }
    if (dispatcher.decompress_block(bit_width, block_size, compressed, scale, restored) != PERNIX_STATUS_OK) {
        return 4;
    }
}
```

## C Example

```c
#include <pernix/pernix.h>

int main(void) {
    enum { bit_width = 16, block_size = 64, elements = (block_size * 8) / bit_width };
    float input[elements];
    float restored[elements];
    u8 compressed[block_size];
    float bmax = 0.0f;
    pernix_dispatcher* dispatcher = 0;

    for (int i = 0; i < elements; ++i) {
        input[i] = ((float)i - 16.0f) * 0.125f;
        const float magnitude = input[i] < 0.0f ? -input[i] : input[i];
        bmax = bmax < magnitude ? magnitude : bmax;
    }

    float scale = 0.0f;
    float inverse_scale = 0.0f;
    if (pernix_decompression_scale_f32(bmax, bit_width, &scale) != PERNIX_STATUS_OK ||
        pernix_inverse_scale_f32(scale, &inverse_scale) != PERNIX_STATUS_OK) {
        return 1;
    }

    if (pernix_dispatcher_create(PERNIX_BACKEND_FALLBACK, &dispatcher) != PERNIX_STATUS_OK) {
        return 2;
    }
    if (pernix_compress_block_f32(dispatcher, bit_width, block_size, input, inverse_scale, compressed) != PERNIX_STATUS_OK) {
        pernix_dispatcher_destroy(dispatcher);
        return 3;
    }
    if (pernix_decompress_block_f32(dispatcher, bit_width, block_size, compressed, scale, restored, true) != PERNIX_STATUS_OK) {
        pernix_dispatcher_destroy(dispatcher);
        return 4;
    }
    pernix_dispatcher_destroy(dispatcher);
}
```

## Independent BMI2 stages and mixed pipelines

The independent stage API keeps packing and unpacking separate from quantization. It accepts signed quantized values or
raw unsigned values for packing, and produces raw unsigned values when unpacking. Calls return
`PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION` when the library was built without the BMI2 stage or the current CPU lacks
BMI2.

```cpp
#include <pernix/pernix.hpp>

#include <array>

int main() {
    constexpr unsigned bits = 12;
    constexpr usize block_bytes = 64;
    using Layout = pernix::detail::BlockLayout<bits, block_bytes>;
    using SignedPacker = pernix::Packer<pernix::backend::BMI2, bits, block_bytes,
                                        pernix::detail::SignedQuantizedValue>;
    using RawPacker = pernix::Packer<pernix::backend::BMI2, bits, block_bytes,
                                     pernix::detail::RawPackedValue>;
    using Unpacker = pernix::Unpacker<pernix::backend::BMI2, bits, block_bytes>;

    std::array<pernix::detail::SignedQuantizedValue, Layout::values> signed_values{};
    std::array<pernix::detail::RawPackedValue, Layout::values> raw_values{};
    std::array<u8, Layout::bytes> signed_bytes{};
    std::array<u8, Layout::bytes> raw_bytes{};
    std::array<pernix::detail::RawPackedValue, Layout::values> unpacked{};
    for (usize i = 0; i < Layout::values; ++i) {
        signed_values[i] = static_cast<i32>(i % 31) - 15;
        raw_values[i] = static_cast<u32>(i) & pernix::detail::bit_mask<bits>();
    }

    if (SignedPacker::pack(signed_values, signed_bytes) != PERNIX_STATUS_OK ||
        RawPacker::pack(raw_values, raw_bytes) != PERNIX_STATUS_OK ||
        Unpacker::unpack(raw_bytes, unpacked) != PERNIX_STATUS_OK) {
        return 1;
    }

    using MixedPipeline = pernix::Pipeline<
        pernix::backend::Scalar, bits, block_bytes, float,
        pernix::backend::Scalar, pernix::backend::BMI2,
        pernix::ScalarQuantizationPolicy, pernix::ScalarPackingPolicy,
        pernix::backend::BMI2, pernix::backend::Scalar,
        pernix::ScalarUnpackingPolicy, pernix::ScalarDequantizationPolicy>;
    std::array<float, Layout::values> samples{};
    std::array<float, Layout::values> restored{};
    std::array<u8, Layout::bytes> compressed{};
    for (usize i = 0; i < samples.size(); ++i) {
        samples[i] = (static_cast<float>(static_cast<int>(i % 31) - 15)) / 8.0F;
    }
    if (MixedPipeline::StagedCompressor::compress(samples, 4.0F, compressed) != PERNIX_STATUS_OK ||
        MixedPipeline::StagedDecompressor::decompress(compressed, 0.25F, restored, true) != PERNIX_STATUS_OK) {
        return 2;
    }
}
```

Complete examples are in `examples/cpp`, `examples/c`, and `examples/fortran`.

## Fortran

The Fortran bindings are optional and require a Fortran compiler. They link through the same C ABI as other callers.
Enable them, along with the Fortran test and example, with:

```bash
meson setup build-fortran --buildtype=release -Dfortran=enabled -Dtests=enabled -Dexamples=true
meson compile -C build-fortran
meson test -C build-fortran --suite fortran --print-errorlogs
```

The modules in `bindings/fortran/src` expose dispatcher creation and destruction plus f32 and f64 compression and
decompression entry points. They can be built and used by in-tree tests and examples; installing the Fortran binding
library and module files is deferred.

## Building

PERNIX uses Meson and Ninja. On Debian or Ubuntu, install the build tools with:

```bash
sudo apt-get install meson ninja-build g++ gcc
```

Configure the default release build, compile it, and run tests and examples:

```bash
meson setup build --buildtype=release -Dtests=enabled -Dexamples=true
meson compile -C build
meson test -C build --print-errorlogs
```

GoogleTest is used when available. When it is missing, Meson can build its pinned WrapDB fallback; library-only builds do
not fetch GoogleTest when configured with `-Dtests=disabled`.

Common configurations:

```bash
# Static library (shared is the default)
meson setup build-static --default-library=static

# Portable fallback only
meson setup build-fallback -Dx86_64=disabled -Darm64=disabled

# Pick or require individual architecture backends
meson setup build-isa -Dx86_avx2=enabled -Dx86_bmi2=enabled -Dx86_avx512_vbmi=disabled

# Build the independent BMI2 packing/unpacking stage without AVX2 kernels
meson setup build-bmi2-stages -Dx86_avx2=disabled -Dx86_bmi2=enabled

# Build the independent AVX2 stages without BMI2
meson setup build-avx2-stages -Dx86_avx2=enabled -Dx86_bmi2=disabled

# Build independent VBMI packing without the AVX-512F numeric stage
meson setup build-vbmi-stages -Dx86_avx512_vbmi=enabled -Dx86_avx512f=disabled \
  -Dx86_avx2=disabled -Dx86_bmi2=disabled

# Build both independent AVX-512F numeric and VBMI integer stages
meson setup build-avx512-pipeline -Dx86_avx512f=enabled -Dx86_avx512_vbmi=enabled

# Optional Fortran binding, tests, and example
meson setup build-fortran -Dfortran=enabled -Dtests=enabled -Dexamples=true

# Sanitizers, coverage, LTO, or profiling-friendly builds
meson setup build-sanitize --buildtype=debug -Db_sanitize=address,undefined
meson setup build-coverage --buildtype=debug -Db_coverage=true
meson setup build-lto --buildtype=release -Db_lto=true
meson setup build-profile --buildtype=debugoptimized -Dprofiling=true
```

Architecture options are feature options with `enabled`, `disabled`, and `auto` values. `enabled` requires compiler and
target support; `auto` enables an implementation when it can be compiled for the target. The configuration summary lists
compiled implementations. Runtime CPU and OS state checks determine which compiled implementation is safe to use.

### Meson options mapped from CMake

| Former CMake option | Meson option |
|---|---|
| `BUILD_SHARED_LIBS` | `--default-library=shared` or `static` |
| `BUILD_TESTING` | `-Dtests=enabled` or `disabled` |
| `PERNIX_ENABLE_EXAMPLES` | `-Dexamples=true` or `false` |
| `PERNIX_ENABLE_INSTALL` | `-Dinstall=true` or `false` |
| `PERNIX_ENABLE_FORTRAN_BINDINGS` | `-Dfortran=enabled` |
| `PERNIX_ENABLE_X86_64` | `-Dx86_64=enabled`, `disabled`, or `auto` |
| `PERNIX_ENABLE_X86_64_AVX2` | `-Dx86_avx2=enabled`, `disabled`, or `auto` |
| `PERNIX_ENABLE_X86_64_BMI2` | `-Dx86_bmi2=enabled`, `disabled`, or `auto` |
| `PERNIX_ENABLE_X86_64_AVX512` | `-Dx86_avx512_vbmi=enabled`, `disabled`, or `auto` |
| `PERNIX_ENABLE_ARM64` | `-Darm64=enabled`, `disabled`, or `auto` |
| `PERNIX_ENABLE_ARM64_NEON` | `-Darm64_neon=enabled`, `disabled`, or `auto` |
| `PERNIX_ENABLE_ARM64_SVE2` | `-Darm64_sve2=enabled`, `disabled`, or `auto` |
| `PERNIX_ENABLE_LTO` | Meson's `-Db_lto=true` |
| `PERNIX_ENABLE_SANITIZER_ADDRESS` / `..._UNDEFINED` | Meson's `-Db_sanitize=address`, `undefined`, or `address,undefined` |

Install into a staging directory with:

```bash
meson install -C build --destdir /path/to/stage
```

Installation provides public headers, the library, `pernix.pc`, and `pernix-header-only.pc`. Fortran bindings can be
built locally with `-Dfortran=enabled`; installing their library and module files is deferred.

For `pkg-config` consumers:

```bash
cc app.c $(pkg-config --cflags --libs pernix)
c++ -std=c++20 app.cpp $(pkg-config --cflags --libs pernix-header-only)
```

For a Meson subproject, use the dependency exported by the subproject:

```meson
pernix_project = subproject('pernix')
pernix_dep = pernix_project.get_variable('pernix_dep')
```

The header-only pkg-config target does not link the compiled library. The compiled target propagates
`PERNIX_USE_COMPILED_LIB` and links the library.

### Direct typed C++ API

The direct API selects the scalar implementation at compile time and calls the existing scalar kernels without creating a
runtime dispatcher:

```cpp
using Encoder = pernix::Compressor<pernix::backend::Scalar, 12, 64, float>;
using Decoder = pernix::Decompressor<pernix::backend::Scalar, 12, 64, float>;
Encoder::compress(input, inverse_scale, compressed);
Decoder::decompress(compressed, scale, output);
```

The existing C and C++ runtime dispatcher remains available for applications that need automatic or explicit runtime
backend selection.

## Testing

Tests are grouped into Meson suites. The complete suite and selected groups can be run with:

```bash
meson test -C build --print-errorlogs
meson test -C build --suite unit --print-errorlogs
meson test -C build --suite header-only --print-errorlogs
meson test -C build --suite c-api --print-errorlogs
meson test -C build --suite integration --print-errorlogs
```

Set `PERNIX_TEST_SEED` to reproduce a deterministic matrix input set, `-Dtest_block_size=128` (or another supported
size) to change the matrix block size, or `PERNIX_TEST_REQUIRED_BACKENDS` to require comma-separated backends such as
`X86Avx2,X86Bmi2`. A required backend that cannot run causes a test failure instead of a skip.

Meson's built-in `b_sanitize`, `b_coverage`, and `b_lto` options control instrumentation. With gcovr available, run
`meson compile -C build-coverage coverage` to create a coverage report.

To execute the VBMI tests on a machine without native VBMI, use Intel Software Development Emulator (SDE) with an
Ice Lake profile. The script runs only the backend-specific test group and leaves capability checks enabled:

```bash
SDE_BIN=/path/to/sde64 scripts/run-avx512vbmi-sde-tests.sh \
  build-vbmi-stages/tests/pernix-tests -icl
```

The same build can be tested natively with `meson test -C build-vbmi-stages --print-errorlogs`; unsupported VBMI
operations must return `PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION` without executing the stage instructions. SDE is for
functional and instruction-level validation only; its timing is not representative of native performance.

## Limitations

* The public codec supports compressed blocks of 64, 128, 256, 512, and 1024 bytes and widths 1–32. Some retained legacy
  complete codecs have narrower registered safety restrictions.
* Modern Scalar, SIMD stages, and modern fused pipelines follow the canonical numerical contract described above.
  Retained legacy complete codecs have not all been proven equivalent for exceptional values and are therefore excluded
  from automatic complete-codec selection.
* Scale must be positive and finite.
* `PERNIX_BACKEND_FALLBACK_STDPAR` is not exported by the compiled library target.
* The packed format is intended to be stable for a given bit width and sign mode, but PERNIX is still pre-1.0.

## Performance Notes

Decompression is the performance-sensitive path. `PERNIX_BACKEND_AUTO` selects the canonical Scalar complete codec;
use typed independent stages or `FusedPipelineDispatcher` when selecting modern CPU implementations explicitly. The
automatic fused selector chooses the first eligible implementation in registry order for deterministic behavior, not
as a claim that it is fastest. Native ARM and AVX-512VBMI performance have not been established on this development
host.

The scalar implementation is the single portable backend and contains no explicit SIMD intrinsics. Compilers may
autovectorize independent scalar loops. The benchmark framework measures all six scalar operations and compares fused
and staged compression/decompression pipelines. It uses Google Benchmark, Meson, shared capability filtering,
deterministic validation data, JSON metadata, and optional OpenMP measurement. See
[benchmarks/README.md](benchmarks/README.md) for builds, suites, filters, profiling, reproducible experiment
configurations, result analysis, figure generation, and Slurm instructions. Benchmark JSON and analysis outputs belong
outside the repository, by default under `$HOME/.cache/pernix/experiments/`. The
separate [historical benchmark repository](https://github.com/pc2/pernix-benchmark) is retained for reproducing prior
research results; it is not a dependency of the in-tree framework.

## Optional CUDA Device Stages

CUDA support is a separate optional device library. The default `-Dcuda=auto` enables it when Meson finds a CUDA
compiler; `-Dcuda=disabled` keeps a CPU-only build independent of CUDA development tools and runtime libraries. An
explicit `-Dcuda=enabled` configuration fails clearly when the compiler is unavailable. CUDA is not considered by the
CPU dispatcher, and existing host-span calls never allocate or transfer data to a GPU.

The supported development image is `nvidia/cuda:12.9.2-devel-ubuntu24.04`, using CUDA C++20. The initial target is
Pascal `sm_61`; configure a single or multiple architectures with `-Dpernix_cuda_architectures=61` or
`-Dpernix_cuda_architectures=61,89`. Each target embeds native code and PTX. CUDA kernels use precise arithmetic with
contraction disabled and gradual underflow enabled; fast-math is not used.

Build the development image, compile, test, and run the physical-GPU example from the repository root:

```sh
docker build -f containers/cuda/Dockerfile -t pernix-cuda-dev:12.9.2 .
scripts/run-cuda-container.sh bash -lc '
  meson setup /pernix-cache/build/cuda-gcc /workspace \
    -Dcuda=enabled -Dpernix_cuda_architectures=61 -Dbuildtype=release \
    -Dtests=enabled -Dbenchmarks=enabled -Dexamples=true
  meson compile -C /pernix-cache/build/cuda-gcc -j2
  meson test -C /pernix-cache/build/cuda-gcc --print-errorlogs
  /pernix-cache/build/cuda-gcc/examples/pernix_example_cuda_foundation
'
```

The container wrapper mounts only the checkout and `$HOME/.cache/pernix/cuda-foundation`, where build and validation
artifacts are kept by default. Set `PERNIX_CUDA_CACHE_DIR` to use a goal-specific cache such as
`$HOME/.cache/pernix/cuda-fusion`. It does not mount host credential directories. The complete compiled example is
[cuda_foundation.cpp](examples/cpp/cuda_foundation.cpp); it discovers the GPU, allocates device buffers, queues
quantize/pack/unpack/dequantize and staged/fused compression/decompression on an explicit stream, synchronizes, copies
the results back, compares the serialized bytes, checks decoded values, and releases its allocations.

CUDA-specific interfaces are in `<pernix/cuda/cuda.hpp>`. `DeviceSpan<T>` is a non-owning device-memory view: it does
not allocate, copy, synchronize, or free memory, and it has no host indexing operation. The caller must provide a valid
device-accessible range for the selected device and keep it alive until queued work finishes. Inputs, outputs, and
workspace ranges must not overlap. Set the intended current device, then obtain an immutable context with
`current_execution(execution, stream)`. Device count and architecture are checked when the context is created; each
enqueue checks that the current device still matches it. PERNIX does not change devices or destroy the caller's stream.

Independent quantization, dequantization, packing, and unpacking accept device-resident buffers. Typed operations
specialize width and layout at compile time. `RuntimeQuantizer`, `RuntimePacker`, and `RuntimeUnpacker` provide runtime
selection. Quantization and dequantization take an explicit `RoundingMode`; the host floating-point environment is not
implicitly transferred to the GPU. Stage calls report checked argument and immediate launch errors without blocking.
`cuda::synchronize(execution)` waits for that stream and reports asynchronous execution failures; work that already
launched may have partially modified output on failure.

The explicit rounding modes are `NearestEven` (the default), `Downward`, `Upward`, and `TowardZero`. Both the scale
multiplication and the floating-point/integer conversion use the requested mode. Device execution does not propagate
host floating-point exception flags. CUDA tests can be run with `meson test -C build-cuda --suite cuda`; on a build
without an available CUDA device, those hardware tests are reported as skipped.

`RuntimePipeline<FloatT>` supports explicit staged and fused device-resident compression and decompression. The default
strategy remains `Staged` for source compatibility. Staged compression and decompression each launch two kernels and
use caller-owned workspace of four bytes per logical value; call `RuntimePipeline<FloatT>::workspace_bytes` to
calculate its size. Fused pipelines use one kernel launch and require no global intermediate workspace. Call the
`compress_fused` and `decompress_fused` helpers or select `PipelineStrategy::Fused` explicitly. The typed
`FusedPipeline<Bits, BlockBytes, FloatT>` provides compile-time selection. Both strategies use the same numerical and
serialized contracts.

The fused compressor gives each output word one writer. Width one uses a synchronized warp ballot; widths 2–32 use
compile-time field assembly from the source values that overlap each output word. Values may be quantized again when
their fields cross word boundaries, avoiding a shared-memory barrier and the full global integer intermediate. The
fused decompressor assigns one output value to each thread, extracts its field from exact byte loads, applies signed or
unsigned interpretation, and dequantizes directly to the result. It does not materialize a global raw-integer buffer.
Independent packing uses the same output-word ownership for widths 2–32 and the ballot path for width one. Unaligned
compressed byte spans retain an exact byte-store path. The current launch size is 256 threads; P4000 measurements
motivate this baseline but do not establish an optimum for newer architectures.

Operations on one stream are ordered and may reuse staged workspace after earlier work in that stream. Concurrent
streams need separate workspaces or caller-managed synchronization. Neither strategy performs hidden host transfers or
per-operation device allocations. Fused calls enqueue asynchronously; launch success is distinct from completion
success, which is reported by stream synchronization.

When CUDA is compiled and a device passes correctness preflight, the integrated `pernix-bench` registers
`cuda/device-only/...` event-timed stages and staged pipelines plus `cuda/host-submit/...` submission timing. Device-only
measurements keep buffers resident and exclude allocation and transfers. It registers independent stages, staged and
fused pipelines, plus
`cuda/completed-operation/...` host-observed completion latency and
`cuda/transfer-inclusive/...` pageable-copy reference measurements. These timing modes have different boundaries and
should not be compared as though they measured the same work. For example, use
`pernix-bench --benchmark_filter='^cuda/' --benchmark_min_time=0.1s --benchmark_repetitions=5
--benchmark_out=cuda.json --benchmark_out_format=json`. The CUDA test binary can also be run through Compute Sanitizer
`memcheck`, `racecheck`, `initcheck`, and `synccheck` inside the development container. Emulated CPU validation and GPU
timings are kept separate.

On the physical Quadro P4000 (`sm_61`), the width sweep used 2,048 independent 64-byte codec blocks and five event-timed
repetitions. Ratios below compare the left-hand latency to the right-hand latency; they are medians across widths 1–32.

| Comparison | Median ratio | Width range / observations |
| --- | ---: | --- |
| Earlier P4000 baseline raw pack / current raw pack | 1.08× | 0.97×–1.58×; 26 widths improved by more than 5% |
| Earlier P4000 baseline raw unpack / current raw unpack | 1.01× | 0.99×–1.10×; effectively unchanged overall |
| Earlier P4000 baseline staged f32 compression / current staged f32 compression | 1.06× | 0.92×–1.50×; one width regressed by more than 5% |
| Earlier P4000 baseline staged signed f32 decompression / current staged version | 1.00× | 0.99×–1.05×; effectively unchanged overall |
| Current staged / fused f32 compression | 1.27× | Fused was faster at all 32 widths |
| Current staged / fused signed f32 decompression | 1.41× | Fused was faster at all 32 widths |

At width 12 and 64-byte codec blocks, one-codec-block event medians were 6.71 µs staged versus 4.60 µs fused for f32
compression, and 5.55 µs staged versus 3.52 µs fused for signed f32 decompression. For a larger 8 MiB packed batch
(8,192 1,024-byte codec blocks), f32 compression measured 473 µs staged versus 301 µs fused; signed f32 decompression
measured 482 µs versus 286 µs. The same large-batch f64 comparisons were 613 µs versus 487 µs for compression and
597 µs versus 314 µs for signed decompression. These are P4000 measurements, not performance claims for other GPUs.
Raw JSON and text output are kept in `$HOME/.cache/pernix/cuda-fusion/`.

## CUDA Host Execution and Runtime Domain Selection

`<pernix/cuda/resources.hpp>` provides distinct non-owning `HostSpan<T>`, `PinnedHostSpan<T>`, and the existing
`DeviceSpan<T>` views. `DeviceBuffer<T>` and `PinnedHostBuffer<T>` are move-only owners with explicit `reserve()` and
`reset()` operations. Device buffers remember their device ordinal; device spans do not, so a span passed to an
execution must refer to an allocation on that execution's device. No view allocates, transfers, or frees memory.
Asynchronous calls require their host and device buffers, stream, and context to remain valid through completion.
Destroying an owning context drains its owned streams before releasing its buffers; standalone device-buffer owners
must not be reset while caller-submitted work still uses them.

`HostPipelineContext<FloatT>` in `<pernix/cuda/host_pipeline.hpp>` reuses bounded device and pinned staging buffers,
streams, and completion events. Configure its codec width, block size, staged or fused strategy, device memory budget,
pinned memory budget, target chunk size, and one or two stream slots before calling `create()`. Chunks contain only
complete PERNIX codec blocks. The context reports its planned maximum blocks per chunk and per-slot/total allocations
through `info()`. Fused execution has no integer workspace; staged execution reserves four bytes per value in each
device slot. Two slots have independent buffers and completion events. The context is single-caller; use separate
contexts and buffers for concurrent callers.

Pageable `HostSpan` `compress()` and `decompress()` operations are blocking host-to-host conveniences. They copy each
chunk into bounded internal pinned staging, queue H2D, the selected device pipeline, and D2H, then copy completed
results to caller memory. With two slots, eligible chunks use separate nonblocking streams and may overlap. The result
is host-visible when the call returns. These calls include the staging copies and completion cost.

Mixed-memory calls are explicit as well. `enqueue_compress_pageable_to_device()` and
`enqueue_decompress_pageable_to_device()` copy pageable source chunks before returning and leave device output pending
until `wait()`. `compress_device_to_host()` and `decompress_device_to_host()` synchronously produce pageable host
output. Pinned-host/device overloads enqueue directly from caller-owned pinned spans. Device inputs must already be
ready on the context stream, or the caller must establish a cross-stream event dependency.

Pinned-host overloads of `enqueue_compress()` and `enqueue_decompress()` return after queuing work and record an
internal completion event. Use `query()` or `wait()` before reading outputs, changing inputs, reusing buffers, or
destroying their owners. Mixed pinned-host/device overloads support pinned host input to device output and device
input to pinned host output for both codec directions. They use the context's stream and device scratch and require all
passed spans to remain valid until `wait()`. Direct device-to-device calls remain available through
`RuntimePipeline<FloatT>` and the existing independent CUDA stages. Explicit copy helpers in `resources.hpp` distinguish
asynchronous pinned H2D/D2H and device-to-device copies from synchronous pageable H2D/D2H copies. They validate
element counts and reject overlapping distinct D2D ranges; they do not infer allocation bounds or verify that an
arbitrary pointer is pinned.

`<pernix/cuda/runtime.hpp>` adds host-resident `runtime::compress_host()` and `runtime::decompress_host()` requests.
An explicit CPU request uses the existing CPU runtime dispatcher and never initializes CUDA. An explicit CUDA request
requires a compatible, already-created `HostPipelineContext` and reports failure instead of silently running CPU code.
The default `DomainPreference::CpuOnly` keeps host calls on CPU. `DomainPreference::Automatic` also keeps host input
on CPU unless the caller explicitly sets both `permit_cuda_offload` and `permit_transfers`; if that opted-in request
cannot use the supplied CUDA context and the CPU request is compatible, the report records the CUDA fallback reason.
Automatic selection does not use a performance threshold or run startup benchmarks. Custom CPU stage/pipeline choices
are not silently substituted with canonical CUDA behavior. The additive runtime entry points accept host spans; callers
with device-resident data continue to use the direct CUDA APIs.

`HostOperationReport::transfer_strategy` distinguishes CPU execution, internal pinned staging, and direct caller-pinned
transfers. The runtime can select the direct pinned path when both host memory domains are declared `PinnedHost`; that
declaration is a caller assertion, and the spans must refer to `PinnedHostBuffer` storage or memory registered with
CUDA. A mixed pinned/pageable host request uses the safe blocking staging path. Runtime dispatch never pins or registers
arbitrary caller memory.

For domain diagnostics without host orchestration, `runtime::enqueue_compress_device()` and
`runtime::enqueue_decompress_device()` accept device spans, caller workspace, a `HostPipelineRequest` whose memory
domains are both `CudaDevice`, and the existing `cuda::Execution`. They select the CUDA staged or fused
`RuntimePipeline`, allocate and transfer nothing, and set `completion_pending` after a successful enqueue. The caller
establishes completion with `cuda::synchronize(execution)` or an event on that stream. Device-resident requests cannot
fall back to CPU, and custom CPU policies are rejected because no compatible device policy is provided.

The host pipeline's planned allocations are bounded by its configured budgets and split at codec-block boundaries.
The current host orchestration supports one or two streams (the pure chunk planner accepts up to four slots). There is
no stream pool, hidden process-global allocator, CUDA graph, or multi-GPU scheduling. Pageable H2H calls are synchronous;
true asynchronous host calls require caller-owned pinned buffers. CUDA completion errors are reported by `query()` or
`wait()`, while successful enqueue only confirms validation and submission. A post-launch execution error may leave
output partially modified. Explicit CPU APIs and the existing automatic CPU dispatcher remain CPU-only.

### P4000 execution-layer measurements

The following matched warm measurements use width 12, float32, fused strategy, 2,048 codec blocks, and five benchmark
repetitions on the Quadro P4000 (`sm_61`) attached to a Xeon W-2133 host. The 64-byte layout processes 86,016 values
(344,064 input bytes and 131,072 compressed bytes); the 1,024-byte layout processes 1,396,736 values (5,586,944
input bytes and 2,097,152 compressed bytes). Values are median completed host-operation times; they include the
relevant host staging, transfers, kernels, and completion. They are not device-only kernel times. These historical
measurements are specific to the recorded P4000 host and experiment configuration; their run metadata preserves the
source revision and working-tree state.

| Layout and operation | CPU AVX2/BMI2 | CUDA pageable, 1 stream | CUDA pageable, 2 streams | CUDA pinned, 1 stream |
| --- | ---: | ---: | ---: | ---: |
| 64 B, compress | 181.9 us | 398.7 us | 177.6 us | 326.9 us |
| 64 B, signed decompress | 102.4 us | 327.7 us | 167.0 us | 281.9 us |
| 1,024 B, compress | 2.402 ms | 1.521 ms | 1.258 ms | 0.733 ms |
| 1,024 B, signed decompress | 1.650 ms | 1.477 ms | 1.330 ms | 0.706 ms |

At 64-byte blocks, the 2-stream pageable path was about 2.24x faster than its one-stream counterpart for compression
and 1.96x for decompression. CPU compression and two-stream CUDA were near parity for this batch, while CPU
decompression remained faster. At 1,024-byte blocks, two streams improved pageable makespan by 1.21x for compression
and 1.11x for decompression. The pinned one-stream path was 2.08x and 2.09x faster than pageable one-stream
execution on the larger layout, where it avoids per-chunk CPU staging copies and event waits. These are measured
complete-operation differences; no Nsight timeline or hardware counter claim is made about the fraction of time spent
in actual concurrent execution. The large-layout CUDA measurements had coefficients of variation below 1%; some
64-byte cases ranged from about 0.8% to 7%, so small-workload near-parity and pinned-path differences should be
treated as uncertain. A separate cold allocation-per-operation compression benchmark measured 642.5 us for the
64-byte layout and 6.236 ms for the 1,024-byte layout, compared with 398.7 us and 1.521 ms for warm reusable
one-stream pageable execution. These cold measurements include context/resource creation and are not directly
comparable to warm operation latency as an allocation-only cost.

The results show no universal CPU/GPU crossover. For this host, at width 12 and 2,048 blocks, CPU compression and
two-stream pageable CUDA were near parity for the 64-byte layout (181.9 us versus 177.6 us); CPU decompression was
faster (102.4 us versus 167.0 us). At 1,024-byte blocks, two-stream pageable CUDA compression was about 1.91x
faster than CPU, and decompression was about 1.24x faster. At the same large layout and 8,192 codec blocks, the
two-stream pageable path measured 3.953 ms/4.347 ms for f32 compression/decompression versus 9.750 ms/6.611 ms on
the CPU. The f64 two-stream pageable results were 6.625 ms/7.801 ms versus 11.502 ms/7.570 ms on the CPU, so f64
decompression remained slightly slower end-to-end. The two-stream f32 path also improved on the one-stream pageable
path (6.264 ms/6.248 ms) and pinned f32 execution measured 2.934 ms/2.796 ms. The P4000, host, width, layout, and
selected batching
configuration bound these observations; they do not establish thresholds for other GPUs or workloads. New experiment
results should be collected with the reproducible runner and stored outside the source checkout under
`$HOME/.cache/pernix/experiments/`.

The runnable [CUDA execution example](examples/cpp/cuda_execution.cpp) demonstrates device discovery, reusable
buffers, explicit CPU and CUDA requests, exact serialized-byte comparison, blocking pageable host execution, and
asynchronous pinned-host/device execution with explicit completion. Build it with CUDA enabled and run
`pernix_example_cuda_execution` inside the validated development container. The library provides C and Fortran
compatibility interfaces. A comprehensive binary ABI guarantee for every earlier C++ interface has not been
established.
