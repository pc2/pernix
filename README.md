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

The normal PERNIX block is exactly 64 bytes, or 512 bits. For bit width `N`, one block stores:

```text
elements_per_block = (64 * 8) / N
```

Valid public bit widths are `1..24`. Public helpers expose these constants and calculations:

* `pernix::compressed_block_size()` / `pernix_compressed_block_size()` returns `64`
* `pernix::elements_per_block(bit_width)` / `pernix_elements_per_block(bit_width)` returns the 64-byte element count
* `pernix::is_valid_bit_width(bit_width)` / `pernix_is_valid_bit_width(bit_width)` checks `1..24`
* `pernix::min_bit_width()` and `pernix::max_bit_width()` return `1` and `24`

The implementation also accepts explicit block sizes `128`, `256`, `512`, and `1024` for internal/test coverage. The
documented interchange format is the 64-byte block.

Packed values are written as a byte stream, least-significant bits first within each value and byte. Compression
zero-fills the output block before packing, so unused tail bits in a block are zero. When `sign_values=true`,
decompression
sign-extends each `N`-bit value before multiplying by scale. When `sign_values=false`, decompression treats the packed
value as unsigned. For `bit_width == 1`, signed fallback compression clamps to binary `0/1`.

The scalar fallback packs and unpacks byte-by-byte, so the serialized 64-byte block is not a native integer dump.
Backends
are expected to produce compatible blocks for the same inputs, bit width, scale, and sign mode.

## Quantization And Scale

For a block with maximum magnitude `bmax` and bit width `N`, PERNIX uses this forward decompression scale:

```text
scale = bmax / (2^(N - 1) - 1)
```

For `N == 1`, the denominator is treated as `1`. For `bmax == 0`, helper functions return a small positive scale rather
than zero.

The current compression API expects the inverse scale:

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

Scale arguments passed to compression and decompression must be finite and greater than zero. Zero, negative, NaN, or
infinite scales return `PERNIX_STATUS_INVALID_ARGUMENT`.

## API Contracts

All public compression and decompression calls return `pernix_status` (`pernix::Status` in C++).

Status values:

* `PERNIX_STATUS_OK`: success
* `PERNIX_STATUS_INVALID_ARGUMENT`: null pointer, invalid span size, zero block count, or invalid scale
* `PERNIX_STATUS_UNSUPPORTED_BIT_WIDTH`: bit width outside `1..24`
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
processing data, then reuse it for compression and decompression. `PERNIX_BACKEND_AUTO` resolves to one concrete backend
when the dispatcher is created: AVX512 VBMI, BMI2, AVX2, SVE2, NEON, then scalar fallback, subject to the kernels built
for the library and CPU features available on the host. The selected backend stays fixed for that dispatcher's lifetime.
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

Auto resolves once and never switches backends per operation. If the selected backend has no kernel for an operation,
that call returns `PERNIX_STATUS_UNSUPPORTED_IMPLEMENTATION`. ARM64 compression kernels are currently incomplete, so use
the fallback backend for a portable compression/decompression round trip on ARM64.

x86 SIMD kernels are compiled with per-source ISA flags when enabled. Generic dispatch and fallback code are built for
the
baseline target. ARM decompression paths exist, but ARM compression is incomplete/stubbed. The stdpar fallback is
disabled
by default. When enabled, both the compiled library and the header-only target export stdpar dispatch. If TBB is
available,
stdpar uses standard parallel execution policies; otherwise it preserves the same 8-value grouping logic while executing
sequentially.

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
decompression entry points.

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

# Optional Fortran binding, tests, and example
meson setup build-fortran -Dfortran=enabled -Dtests=enabled -Dexamples=true

# Sanitizers, coverage, LTO, or profiling-friendly builds
meson setup build-sanitize --buildtype=debug -Db_sanitize=address,undefined
meson setup build-coverage --buildtype=debug -Db_coverage=true
meson setup build-lto --buildtype=release -Db_lto=true
meson setup build-profile --buildtype=debugoptimized -Dprofiling=true

# Generate and install Doxygen HTML documentation
meson setup build-docs -Ddocs=enabled -Dinstall_docs=true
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
| `PERNIX_ENABLE_INSTALL_CONSUMER_TESTS` | `-Dinstall_consumer_tests=enabled` |
| `PERNIX_ENABLE_FORTRAN_BINDINGS` | `-Dfortran=enabled` |
| `PERNIX_ENABLE_X86_64` | `-Dx86_64=enabled`, `disabled`, or `auto` |
| `PERNIX_ENABLE_X86_64_AVX2` | `-Dx86_avx2=enabled`, `disabled`, or `auto` |
| `PERNIX_ENABLE_X86_64_BMI2` | `-Dx86_bmi2=enabled`, `disabled`, or `auto` |
| `PERNIX_ENABLE_X86_64_AVX512` | `-Dx86_avx512_vbmi=enabled`, `disabled`, or `auto` |
| `PERNIX_ENABLE_ARM64` | `-Darm64=enabled`, `disabled`, or `auto` |
| `PERNIX_ENABLE_ARM64_NEON` | `-Darm64_neon=enabled`, `disabled`, or `auto` |
| `PERNIX_ENABLE_ARM64_SVE2` | `-Darm64_sve2=enabled`, `disabled`, or `auto` |
| `PERNIX_ENABLE_DOCS` / `PERNIX_INSTALL_DOCS` | `-Ddocs=enabled -Dinstall_docs=true` |
| `PERNIX_ENABLE_LTO` | Meson's `-Db_lto=true` |
| `PERNIX_ENABLE_SANITIZER_ADDRESS` / `..._UNDEFINED` | Meson's `-Db_sanitize=address`, `undefined`, or `address,undefined` |

Install into a staging directory with:

```bash
meson install -C build --destdir /path/to/stage
```

The package installs public headers, the library, `pernix.pc` and `pernix-header-only.pc`, plus a minimal CMake package
configuration for existing consumers. If Fortran is enabled, it also installs the Fortran binding library, module files,
and `pernix-fortran.pc`. It remains a Meson project; the CMake files are package interoperability files only. Validate an
isolated install with `-Dinstall_consumer_tests=enabled`.

For `pkg-config` consumers:

```bash
cc app.c $(pkg-config --cflags --libs pernix)
c++ -std=c++20 app.cpp $(pkg-config --cflags --libs pernix-header-only)
gfortran app.f90 $(pkg-config --cflags --libs pernix-fortran)
```

For a Meson subproject, use the dependency exported by the subproject:

```meson
pernix_project = subproject('pernix')
pernix_dep = pernix_project.get_variable('pernix_dep')
```

CMake consumers that use the compatibility package can still write:

```cmake
find_package(pernix CONFIG REQUIRED)
target_link_libraries(my_target PRIVATE pernix::pernix)
```

`pernix::pernix_header_only` selects the header-only target. C++ consumers need C++20. The header-only target does not
link the compiled library; the compiled target propagates `PERNIX_USE_COMPILED_LIB` and links the library.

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

## Limitations

* Public documentation is centered on fixed 64-byte blocks; larger accepted block sizes are compatibility/internal
  paths.
* Input values should be finite and within the intended quantization range for portable cross-backend behavior. The
  scalar
  fallback clamps NaN, infinity, and out-of-range scaled values, but that is not yet specified as a cross-backend
  policy.
* Scale must be positive and finite.
* ARM64 compression backends are incomplete/stubbed.
* `PERNIX_BACKEND_FALLBACK_STDPAR` is not exported by the compiled library target.
* The packed format is intended to be stable for a given bit width and sign mode, but PERNIX is still pre-1.0.

## Performance Notes

Decompression is the performance-sensitive path. Prefer `PERNIX_BACKEND_AUTO` for normal use so PERNIX can select an
available optimized backend. Use `PERNIX_BACKEND_FALLBACK` when deterministic portable fallback behavior is more
important
than backend selection.

A separate benchmark framework exists at <https://github.com/pc2/pernix-benchmark>.
