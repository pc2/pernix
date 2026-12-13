#!/usr/bin/env bash
set -euo pipefail

if (($# < 1)); then
  printf 'Usage: %s TEST_BINARY [SDE_PROFILE] [GTEST_ARGS...]\n' "$0" >&2
  printf 'Example: %s build/tests/pernix-tests -icl\n' "$0" >&2
  exit 2
fi

test_binary=$1
profile=${2:--icl}
if (($# >= 2)); then
  shift 2
else
  shift
fi

sde_bin=${SDE_BIN:-}
if [[ -z $sde_bin ]]; then
  sde_bin=$(command -v sde64 || command -v sde || true)
fi
if [[ -z $sde_bin || ! -x $sde_bin ]]; then
  printf 'Intel SDE executable not found; set SDE_BIN to its path.\n' >&2
  exit 1
fi
if [[ ! -x $test_binary ]]; then
  printf 'Test binary is not executable: %s\n' "$test_binary" >&2
  exit 1
fi

exec "$sde_bin" "$profile" -- "$test_binary" \
  --gtest_filter='Avx512VbmiPackingTest.*' "$@"
