#!/usr/bin/env bash
set -euo pipefail

qemu_bin=${PERNIX_QEMU_AARCH64:-qemu-aarch64}
compiler=${PERNIX_AARCH64_CXX:-aarch64-linux-gnu-g++}
cpu=${PERNIX_QEMU_CPU:-cortex-a72}
sysroot=${PERNIX_AARCH64_SYSROOT:-}

if [[ -z "$sysroot" ]]; then
    libc_path=$("$compiler" -print-file-name=libc.so)
    if [[ "$libc_path" != libc.so && -e "$libc_path" ]]; then
        libc_path=$(realpath "$libc_path")
        sysroot=$(dirname "$(dirname "$libc_path")")
    fi
fi

if [[ -z "$sysroot" || ! -d "$sysroot" ]]; then
    printf 'Unable to derive the AArch64 runtime root. Set PERNIX_AARCH64_SYSROOT.\n' >&2
    exit 2
fi

exec "$qemu_bin" -cpu "$cpu" -L "$sysroot" "$@"
