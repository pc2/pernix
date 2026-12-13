#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(cd "$script_dir/.." && pwd)
cxx=${PERNIX_AARCH64_CXX:-aarch64-linux-gnu-g++}
cache_dir=${PERNIX_ARM_PROBE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/pernix/neon-modernization/probes}
mkdir -p "$cache_dir"

"$cxx" -std=c++20 -O2 -march=armv8-a+simd "$repo_dir/tools/arm/neon_probe.cpp" -o "$cache_dir/neon-probe"
PERNIX_QEMU_CPU=cortex-a72 "$script_dir/aarch64-qemu-wrapper.sh" "$cache_dir/neon-probe"

"$cxx" -std=c++20 -O2 -march=armv8.2-a+sve -msve-vector-bits=scalable \
    "$repo_dir/tools/arm/sve_probe.cpp" -o "$cache_dir/sve-probe"
"$cxx" -std=c++20 -O2 -march=armv8.5-a+sve2 -msve-vector-bits=scalable \
    "$repo_dir/tools/arm/sve2_probe.cpp" -o "$cache_dir/sve2-probe"

for vector_bytes in 16 32 64 128 256; do
    cpu="max,sve-default-vector-length=$vector_bytes"
    PERNIX_QEMU_CPU="$cpu" "$script_dir/aarch64-qemu-wrapper.sh" "$cache_dir/sve-probe"
    PERNIX_QEMU_CPU="$cpu" "$script_dir/aarch64-qemu-wrapper.sh" "$cache_dir/sve2-probe"
done

printf 'Probe binaries and logs: %s\n' "$cache_dir"
