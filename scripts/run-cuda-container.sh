#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cache_dir="${PERNIX_CUDA_CACHE_DIR:-${HOME}/.cache/pernix/cuda-foundation}"
image_name="${PERNIX_CUDA_IMAGE:-pernix-cuda-dev:12.9.2}"

mkdir -p "${cache_dir}"

exec docker run --rm --gpus all \
    -v "${repo_root}:/workspace" \
    -v "${cache_dir}:/pernix-cache" \
    -w /workspace \
    "${image_name}" "$@"
