#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    printf 'Usage: %s <AArch64 Meson build directory>\n' "$0" >&2
    exit 2
fi

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
build_dir=$(cd "$1" && pwd)
test_binary="$build_dir/tests/pernix-tests"
if [[ ! -x "$test_binary" ]]; then
    printf 'Missing compiled test executable: %s\n' "$test_binary" >&2
    exit 2
fi

cache_dir=${PERNIX_SVE_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/pernix/sve-modernization/qemu/vl-matrix}
mkdir -p "$cache_dir"
artifact="$cache_dir/cross-vector-length-reference.bin"
test_hash=$(sha256sum "$test_binary" | awk '{print $1}')
sve_library="$build_dir/src/libpernix.so.0.1.0"
if [[ -f "$sve_library" ]]; then
    library_hash=$(sha256sum "$sve_library" | awk '{print $1}')
    binary_hash=$(printf '%s\n%s\n' "$test_hash" "$library_hash" | sha256sum | awk '{print $1}')
    printf 'SVE test binary: %s\nSHA-256: %s\nSVE shared library: %s\nSHA-256: %s\n' \
        "$test_binary" "$test_hash" "$sve_library" "$library_hash"
else
    binary_hash=$test_hash
    printf 'SVE test binary (statically linked SVE implementation): %s\nSHA-256: %s\n' \
        "$test_binary" "$test_hash"
fi
printf 'Combined test and implementation identity: %s\n' "$binary_hash"

reference_hash=
first_run=true
for vector_bytes in $(seq 16 16 256); do
    cpu="max,sve-default-vector-length=$vector_bytes"
    mode=read
    if [[ "$first_run" == true ]]; then
        mode=write
    fi
    log="$cache_dir/max-vl-${vector_bytes}-bytes.txt"
    if PERNIX_SVE_INTEROP_FILE="$artifact" PERNIX_SVE_INTEROP_MODE="$mode" \
        PERNIX_QEMU_CPU="$cpu" "$script_dir/aarch64-qemu-wrapper.sh" "$test_binary" \
        --gtest_filter='Arm64SveStageTest.*' >"$log" 2>&1; then
        cat "$log"
    else
        cat "$log" >&2
        exit 1
    fi
    actual=$(sed -n 's/^SVE_ACTUAL_VL_BYTES=//p' "$log" | tail -n 1)
    [[ "$actual" == "$vector_bytes" ]] || {
        printf 'Requested %s bytes but the test process observed %s bytes.\n' "$vector_bytes" "${actual:-missing}" >&2
        exit 1
    }
    interop_hash=$(sed -n 's/^SVE_INTEROP_HASH=//p' "$log" | tail -n 1)
    [[ -n "$interop_hash" ]] || {
        printf 'Missing cross-vector-length fingerprint at %s bytes.\n' "$vector_bytes" >&2
        exit 1
    }
    if [[ -z "$reference_hash" ]]; then
        reference_hash=$interop_hash
    elif [[ "$interop_hash" != "$reference_hash" ]]; then
        printf 'Cross-vector-length fingerprint changed at %s bytes.\n' "$vector_bytes" >&2
        exit 1
    fi
    if rg -q '\[  SKIPPED \]' "$log"; then
        printf 'SVE correctness run at %s bytes skipped tests.\n' "$vector_bytes" >&2
        exit 1
    fi
    first_run=false
done

log="$cache_dir/a64fx-sve-only.txt"
if PERNIX_SVE_INTEROP_FILE="$artifact" PERNIX_SVE_INTEROP_MODE=read PERNIX_QEMU_CPU=a64fx \
    "$script_dir/aarch64-qemu-wrapper.sh" "$test_binary" \
    --gtest_filter='Arm64SveStageTest.*' >"$log" 2>&1; then
    cat "$log"
else
    cat "$log" >&2
    exit 1
fi
actual=$(sed -n 's/^SVE_ACTUAL_VL_BYTES=//p' "$log" | tail -n 1)
[[ -n "$actual" ]] || {
    printf 'The a64fx run did not report its actual SVE vector length.\n' >&2
    exit 1
}
interop_hash=$(sed -n 's/^SVE_INTEROP_HASH=//p' "$log" | tail -n 1)
[[ "$interop_hash" == "$reference_hash" ]] || {
    printf 'The a64fx cross-vector-length fingerprint differs.\n' >&2
    exit 1
}
if rg -q '\[  SKIPPED \]' "$log"; then
    printf 'The a64fx SVE-only correctness run skipped tests.\n' >&2
    exit 1
fi

log="$cache_dir/cortex-a72-no-sve.txt"
if PERNIX_QEMU_CPU=cortex-a72 "$script_dir/aarch64-qemu-wrapper.sh" "$test_binary" \
    --gtest_filter='Arm64SveDispatchTest.UnsupportedSVEOperationsAreRejectedWithoutWritingOutput' >"$log" 2>&1; then
    cat "$log"
else
    cat "$log" >&2
    exit 1
fi

printf 'Same-binary multi-VL validation passed. Artifact: %s\n' "$artifact"
