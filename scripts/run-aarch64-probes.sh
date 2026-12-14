#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(cd "$script_dir/.." && pwd)
cxx=${PERNIX_AARCH64_CXX:-aarch64-linux-gnu-g++}
cache_dir=${PERNIX_ARM_PROBE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/pernix/sve-modernization/probes}
mkdir -p "$cache_dir"

"$cxx" -std=c++20 -O2 -march=armv8-a+simd "$repo_dir/tools/arm/neon_probe.cpp" -o "$cache_dir/neon-probe"
PERNIX_QEMU_CPU=cortex-a72 "$script_dir/aarch64-qemu-wrapper.sh" "$cache_dir/neon-probe"

"$cxx" -std=c++20 -O2 -march=armv8-a+sve -msve-vector-bits=scalable \
    "$repo_dir/tools/arm/sve_probe.cpp" -o "$cache_dir/sve-probe"
"$cxx" -std=c++20 -O2 -march=armv8.5-a+sve2 -msve-vector-bits=scalable \
    "$repo_dir/tools/arm/sve2_probe.cpp" -o "$cache_dir/sve2-probe"

restricted_output=$(PERNIX_QEMU_CPU=a64fx "$script_dir/aarch64-qemu-wrapper.sh" "$cache_dir/sve-probe")
printf '%s\n' "$restricted_output" | tee "$cache_dir/sve-a64fx.txt"
[[ "$restricted_output" == *"sve=1 sve2=0"* ]] || {
    printf 'The a64fx profile must expose SVE without SVE2.\n' >&2
    exit 1
}

: > "$cache_dir/sve-vl-matrix.txt"
for vector_bytes in $(seq 16 16 256); do
    cpu="max,sve-default-vector-length=$vector_bytes"
    output=$(PERNIX_QEMU_CPU="$cpu" "$script_dir/aarch64-qemu-wrapper.sh" "$cache_dir/sve-probe")
    printf '%s\n' "$output" | tee -a "$cache_dir/sve-vl-matrix.txt"
    actual=$(printf '%s\n' "$output" | sed -n 's/^SVE bytes=\([0-9][0-9]*\) .*/\1/p')
    [[ "$actual" == "$vector_bytes" ]] || {
        printf 'Requested SVE VL %s bytes, observed %s bytes.\n' "$vector_bytes" "${actual:-missing}" >&2
        exit 1
    }
    if [[ "$vector_bytes" == 16 || "$vector_bytes" == 32 || "$vector_bytes" == 64 || \
          "$vector_bytes" == 128 || "$vector_bytes" == 256 ]]; then
        PERNIX_QEMU_CPU="$cpu" "$script_dir/aarch64-qemu-wrapper.sh" "$cache_dir/sve2-probe"
    fi
done

printf 'Probe binaries and logs: %s\n' "$cache_dir"
