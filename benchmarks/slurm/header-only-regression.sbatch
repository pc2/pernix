#!/usr/bin/env bash
#SBATCH --job-name=pernix-ho-regression
#SBATCH --partition=normal
#SBATCH --account=hpc-prf-tenstorrent
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --output=pernix-ho-regression-%j.out

set -euo pipefail

submit_dir="${SLURM_SUBMIT_DIR:-$PWD}"
repo="$(git -C "$submit_dir" rev-parse --show-toplevel)"
job_id="${SLURM_JOB_ID:?submit this script through Slurm}"
allocated_cpus="${SLURM_CPUS_PER_TASK:-}"
if [[ ! "$allocated_cpus" =~ ^[1-9][0-9]*$ || "$allocated_cpus" -lt 2 ]]; then
  echo "the job needs at least two allocated CPUs (one for builds, one for timing)" >&2
  exit 2
fi

baseline_rev="${PERNIX_BASELINE_REV:-0d6e17fff25925fb903c5ff8e98818380dd9d385}"
candidate_rev="${PERNIX_CANDIDATE_REV:-dac129e63c535e6e76c549c03384429b96b395a0}"
goal02_rev="${PERNIX_GOAL02_REV:-aafb9a3066b55f68e73e70f0f494bb352b2cc339}"
harness_rev="${PERNIX_HARNESS_REV:-c295503d6002e59fd4da2acb81b4174bdc910a4e}"
compiler="${PERNIX_COMPILER:-gcc}"
matrix="${PERNIX_MATRIX:-focused}"
result_root="${PERNIX_RESULT_ROOT:-$HOME/.cache/pernix/goal02c}"
build_jobs="${PERNIX_BUILD_JOBS:-$allocated_cpus}"
seed="${PERNIX_SEED:-20261230}"
perf_mode="${PERNIX_PERF_COUNTERS:-auto}"
compile_pairs="${PERNIX_COMPILE_PAIRS:-10}"

for revision in "$baseline_rev" "$candidate_rev" "$harness_rev"; do
  if ! git -C "$repo" cat-file -e "${revision}^{commit}" 2>/dev/null; then
    echo "required commit is missing from this checkout: $revision" >&2
    echo "fetch the branch containing the Goal 02c revisions before submitting" >&2
    exit 2
  fi
done
if [[ "$matrix" == focused ]] && ! git -C "$repo" cat-file -e "${goal02_rev}^{commit}" 2>/dev/null; then
  echo "Goal 02 revision is missing from this checkout: $goal02_rev" >&2
  exit 2
fi
if [[ ! "$build_jobs" =~ ^[1-9][0-9]*$ || "$build_jobs" -gt "$allocated_cpus" ]]; then
  echo "PERNIX_BUILD_JOBS must be between 1 and SLURM_CPUS_PER_TASK ($allocated_cpus)" >&2
  exit 2
fi

case "$compiler" in
  gcc) cc="${PERNIX_CC:-gcc}"; cxx="${PERNIX_CXX:-g++}" ;;
  clang) cc="${PERNIX_CC:-clang}"; cxx="${PERNIX_CXX:-clang++}" ;;
  *) echo "PERNIX_COMPILER must be gcc or clang" >&2; exit 2 ;;
esac
if [[ -n "${PERNIX_ENV_INIT_SCRIPT:-}" ]]; then
  if [[ ! -r "$PERNIX_ENV_INIT_SCRIPT" ]]; then
    echo "PERNIX_ENV_INIT_SCRIPT is not readable: $PERNIX_ENV_INIT_SCRIPT" >&2
    exit 2
  fi
  # shellcheck disable=SC1090
  source "$PERNIX_ENV_INIT_SCRIPT"
fi
if [[ -n "${PERNIX_MODULES:-}" ]]; then
  if ! command -v module >/dev/null 2>&1; then
    echo "PERNIX_MODULES was set but the site's module command is unavailable" >&2
    exit 2
  fi
  # Intentional word splitting: this is a space-separated site module list.
  # shellcheck disable=SC2086
  module load $PERNIX_MODULES
fi
if ! command -v "$cc" >/dev/null 2>&1 || ! command -v "$cxx" >/dev/null 2>&1; then
  echo "compiler commands are unavailable: CC=$cc CXX=$cxx" >&2
  echo "load site-supported modules with PERNIX_ENV_INIT_SCRIPT or PERNIX_MODULES" >&2
  exit 2
fi

case "$matrix" in
  initial)
    benchmark_matrix=initial
    default_pairs=10
    default_min_time=0.1s
    default_filter='HeaderOnly/.*'
    ;;
  focused)
    benchmark_matrix=initial
    default_pairs=20
    default_min_time=0.1s
    default_filter='HeaderOnly/(Dequantize/f32/signed/bits:12/block:64|Dequantize/f32/signed/bits:32/block:64|Decompress/f32/signed/bits:32/block:512|Quantize/f32/bits:12/block:512).*'
    ;;
  extended)
    benchmark_matrix=extended
    default_pairs=10
    default_min_time=0.05s
    default_filter='HeaderOnly/.*'
    ;;
  *) echo "PERNIX_MATRIX must be initial, focused, or extended" >&2; exit 2 ;;
esac
pairs="${PERNIX_PAIRS:-$default_pairs}"
min_time="${PERNIX_MIN_TIME:-$default_min_time}"
filter="${PERNIX_FILTER:-$default_filter}"
resolve_filter="${PERNIX_RESOLVE_FILTER:-HeaderOnly/Resolve/.*}"
if [[ ! "$pairs" =~ ^[1-9][0-9]*$ ]]; then
  echo "PERNIX_PAIRS must be a positive integer" >&2
  exit 2
fi
if [[ "$matrix" == initial && "$pairs" -lt 10 ]]; then
  echo "initial matrix requires at least 10 pairs" >&2
  exit 2
fi
if [[ "$matrix" == extended && "$pairs" -lt 10 ]]; then
  echo "extended matrix requires at least 10 pairs" >&2
  exit 2
fi
if [[ "$matrix" == focused && "$pairs" -lt 20 ]]; then
  echo "focused matrix requires at least 20 pairs" >&2
  exit 2
fi
if [[ "$perf_mode" != off && "$perf_mode" != auto && "$perf_mode" != 1 ]]; then
  echo "PERNIX_PERF_COUNTERS must be auto, 1, or off" >&2
  exit 2
fi
if [[ ! "$compile_pairs" =~ ^[1-9][0-9]*$ || "$compile_pairs" -lt 10 ]]; then
  echo "PERNIX_COMPILE_PAIRS must be an integer of at least 10" >&2
  exit 2
fi

timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
node="$(hostname -s | tr -c 'A-Za-z0-9._-' '_')"
run_dir="$result_root/${timestamp}-${node}-job${job_id}-${compiler}-${matrix}"
mkdir -p "$run_dir/metadata" "$run_dir/builds" "$run_dir/results" "$run_dir/worktrees"
if command -v module >/dev/null 2>&1; then
  module list > "$run_dir/metadata/modules.txt" 2>&1 || true
fi

worktrees=()
cleanup_worktrees() {
  local tree
  for tree in "${worktrees[@]}"; do
    git -C "$repo" worktree remove --force "$tree" >/dev/null 2>&1 || true
  done
}
trap cleanup_worktrees EXIT

if [[ -n "${PERNIX_ENV_INIT_SCRIPT:-}" ]]; then
  printf '%s\n' "$PERNIX_ENV_INIT_SCRIPT" > "$run_dir/metadata/environment-init-script.txt"
fi
{
  printf 'job_id=%s\nnode=%s\npartition=%s\naccount=%s\n' \
    "$job_id" "$node" "${SLURM_JOB_PARTITION:-unknown}" "${SLURM_JOB_ACCOUNT:-unknown}"
  printf 'date_utc=%s\nrepository_commit=%s\nharness_revision=%s\n' \
    "$timestamp" "$(git -C "$repo" rev-parse HEAD)" "$harness_rev"
  printf 'baseline_revision=%s\ncandidate_revision=%s\ngoal02_revision=%s\n' \
    "$baseline_rev" "$candidate_rev" "$goal02_rev"
  printf 'compiler=%s\nCC=%s\nCXX=%s\n' "$compiler" "$cc" "$cxx"
  printf 'matrix=%s\npairs=%s\nfilter=%s\nmin_time=%s\nseed=%s\n' \
    "$matrix" "$pairs" "$filter" "$min_time" "$seed"
  printf 'resolve_filter=%s\ncompile_pairs=%s\nperf_counters=%s\n' \
    "$resolve_filter" "$compile_pairs" "$perf_mode"
  printf 'module_list=%s\n' "${PERNIX_MODULES:-site-default}"
  printf 'allocated_cpus=%s\nbuild_jobs=%s\n' "$allocated_cpus" "$build_jobs"
} > "$run_dir/metadata/run.txt"
"$cc" --version > "$run_dir/metadata/cc-version.txt" 2>&1
"$cxx" --version > "$run_dir/metadata/cxx-version.txt" 2>&1
meson --version > "$run_dir/metadata/meson-version.txt"
ninja --version > "$run_dir/metadata/ninja-version.txt"
srun --version > "$run_dir/metadata/slurm-version.txt" 2>&1 || true
uname -a > "$run_dir/metadata/kernel.txt"
lscpu > "$run_dir/metadata/lscpu.txt"
free -h > "$run_dir/metadata/memory.txt" 2>&1 || cat /proc/meminfo > "$run_dir/metadata/memory.txt"
env | sort | grep '^SLURM_' > "$run_dir/metadata/slurm-environment.txt" || true
if command -v scontrol >/dev/null 2>&1; then
  scontrol show job "$job_id" > "$run_dir/metadata/slurm-job.txt" 2>&1 || true
fi
if command -v cpupower >/dev/null 2>&1; then
  cpupower frequency-info > "$run_dir/metadata/cpu-frequency.txt" 2>&1 || true
fi

add_worktree() {
  local name="$1" revision="$2"
  local tree="$run_dir/worktrees/$name"
  git -C "$repo" worktree add --quiet --detach "$tree" "$revision"
  worktrees+=("$tree")
  git -C "$repo" show "$harness_rev:benchmarks/meson.build" > "$tree/benchmarks/meson.build"
  rm -rf "$tree/benchmarks/tools/header_only"
  mkdir -p "$tree/benchmarks/tools"
  git -C "$repo" archive "$harness_rev" benchmarks/tools/header_only | tar -xf - -C "$tree"
  printf '%s\n' "$(git -C "$tree" rev-parse HEAD)" > "$run_dir/metadata/$name-source-revision.txt"
  git -C "$tree" status --short > "$run_dir/metadata/$name-overlay-status.txt"
  printf '%s\n' "$tree"
}

add_worktree baseline "$baseline_rev"
baseline_tree="$run_dir/worktrees/baseline"
add_worktree candidate "$candidate_rev"
candidate_tree="$run_dir/worktrees/candidate"
goal02_tree=""
if [[ "$matrix" == focused ]]; then
  add_worktree goal02 "$goal02_rev"
  goal02_tree="$run_dir/worktrees/goal02"
fi

run_timed() {
  local metric_file="$1"
  shift
  python3 - "$metric_file" "$@" <<'PY'
import json
import subprocess
import sys
import time
from pathlib import Path

metric = Path(sys.argv[1])
command = sys.argv[2:]
log_path = metric.with_suffix(metric.suffix + ".log")
started = time.perf_counter()
with log_path.open("w", encoding="utf-8") as log:
    completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
elapsed = time.perf_counter() - started
metric.write_text(json.dumps({"elapsed_seconds": elapsed, "command": command,
                              "exit_code": completed.returncode}, indent=2) + "\n", encoding="utf-8")
if completed.returncode:
    print(log_path.read_text(encoding="utf-8", errors="replace"), file=sys.stderr)
    raise SystemExit(completed.returncode)
PY
}

build_role() {
  local role="$1" tree="$2"
  local bench_build="$run_dir/builds/$role/header-only"
  local prod_build="$run_dir/builds/$role/production"
  local stage_prefix="$run_dir/stage/$role"
  mkdir -p "$run_dir/builds/$role" "$stage_prefix"

  run_timed "$run_dir/metadata/$role-header-only-clean-build.json" \
    env CC="$cc" CXX="$cxx" meson setup "$bench_build" "$tree" \
      --buildtype=release -Dbenchmarks=enabled -Dtests=disabled \
      -Dopenmp=disabled -Dcuda=disabled -Dx86_64=disabled -Darm64=disabled \
      -Dfortran=disabled -Dexamples=false
  run_timed "$run_dir/metadata/$role-header-only-target-build.json" \
    meson compile -C "$bench_build" -j "$build_jobs" pernix-header-only-bench
  ninja -C "$bench_build" -t commands > "$run_dir/metadata/$role-header-only-commands.txt"
  printf 'ninja_commands=%s\ncompiler_commands=%s\n' \
    "$(wc -l < "$run_dir/metadata/$role-header-only-commands.txt")" \
    "$(grep -c ' -c ' "$run_dir/metadata/$role-header-only-commands.txt" || true)" \
    > "$run_dir/metadata/$role-header-only-command-counts.txt"
  meson introspect --buildoptions "$bench_build" > "$run_dir/metadata/$role-header-only-buildoptions.json"

  local bench_exe="$bench_build/benchmarks/tools/header_only/pernix-header-only-bench"
  if [[ ! -x "$bench_exe" ]]; then
    echo "header-only benchmark executable was not built: $bench_exe" >&2
    exit 1
  fi
  ldd "$bench_exe" > "$run_dir/metadata/$role-header-only-ldd.txt" 2>&1
  if grep -qi 'libpernix' "$run_dir/metadata/$role-header-only-ldd.txt"; then
    echo "$role header-only benchmark unexpectedly links a PERNIX library" >&2
    exit 1
  fi
  stat -c '%n %s bytes' "$bench_exe" > "$run_dir/metadata/$role-header-only-size.txt"
  size -A "$bench_exe" > "$run_dir/metadata/$role-header-only-sections.txt"

  run_timed "$run_dir/metadata/$role-production-clean-build.json" \
    env CC="$cc" CXX="$cxx" meson setup "$prod_build" "$tree" \
      --prefix="$stage_prefix" --buildtype=release -Ddefault_library=shared \
      -Dtests=disabled -Dbenchmarks=disabled -Dcuda=disabled \
      -Dfortran=disabled -Dexamples=false
  run_timed "$run_dir/metadata/$role-production-target-build.json" \
    meson compile -C "$prod_build" -j "$build_jobs"
  meson introspect --buildoptions "$prod_build" > "$run_dir/metadata/$role-production-buildoptions.json"
  ninja -C "$prod_build" -t commands > "$run_dir/metadata/$role-production-commands.txt"
  printf 'ninja_commands=%s\ncompiler_commands=%s\n' \
    "$(wc -l < "$run_dir/metadata/$role-production-commands.txt")" \
    "$(grep -c ' -c ' "$run_dir/metadata/$role-production-commands.txt" || true)" \
    > "$run_dir/metadata/$role-production-command-counts.txt"
  run_timed "$run_dir/metadata/$role-install.json" meson install -C "$prod_build"

  local shared_lib
  shared_lib="$(find "$prod_build" -type f \( -name 'libpernix.so' -o -name 'libpernix.so.*' \) -print -quit)"
  if [[ -z "$shared_lib" ]]; then
    echo "could not locate the built shared library for $role" >&2
    exit 1
  fi
  stat -c '%n %s bytes' "$shared_lib" > "$run_dir/metadata/$role-shared-library-size.txt"
  size -A "$shared_lib" > "$run_dir/metadata/$role-shared-library-sections.txt"
  find "$prod_build" -type f -name '*.o' -printf '%s\n' | \
    awk '{sum += $1; count += 1} END {printf "object_count=%d\nobject_bytes=%d\n", count, sum}' \
    > "$run_dir/metadata/$role-production-object-sizes.txt"
  nm -D --defined-only --format=posix "$shared_lib" | awk '{print $1, $2}' | sort -u \
    > "$run_dir/metadata/$role-exports.txt"

  local consumer="$run_dir/header-only-installed-consumer.cpp"
  if [[ ! -f "$consumer" ]]; then
    git -C "$repo" show "$harness_rev:tests/installed_sequential_consumer.cpp" > "$consumer"
  fi
  local pc_file pc_dir flags_file
  pc_file="$(find "$stage_prefix" -name pernix-header-only.pc -print -quit)"
  if [[ -z "$pc_file" ]]; then
    echo "installed pernix-header-only.pc was not found for $role" >&2
    exit 1
  fi
  pc_dir="$(dirname "$pc_file")"
  flags_file="$run_dir/metadata/$role-installed-consumer-cflags.txt"
  PKG_CONFIG_PATH="$pc_dir" pkg-config --cflags pernix-header-only > "$flags_file"
  mapfile -t cflags < <(tr ' ' '\n' < "$flags_file" | sed '/^$/d')
  run_timed "$run_dir/metadata/$role-installed-consumer-build.json" \
    "$cxx" -O3 -std=c++20 "${cflags[@]}" "$consumer" \
      -o "$run_dir/builds/$role/installed-header-only-consumer"
  ldd "$run_dir/builds/$role/installed-header-only-consumer" \
    > "$run_dir/metadata/$role-installed-consumer-ldd.txt" 2>&1
  if grep -qi 'libpernix' "$run_dir/metadata/$role-installed-consumer-ldd.txt"; then
    echo "$role installed header-only consumer unexpectedly links a PERNIX library" >&2
    exit 1
  fi
  "$run_dir/builds/$role/installed-header-only-consumer"
  stat -c '%n %s bytes' "$run_dir/builds/$role/installed-header-only-consumer" \
    > "$run_dir/metadata/$role-installed-consumer-size.txt"
  size -A "$run_dir/builds/$role/installed-header-only-consumer" \
    > "$run_dir/metadata/$role-installed-consumer-sections.txt"
  printf '%s\n' "$bench_exe" > "$run_dir/metadata/$role-header-only-executable-path.txt"
}

build_role baseline "$baseline_tree"
build_role candidate "$candidate_tree"
if [[ "$matrix" == focused ]]; then
  build_role goal02 "$goal02_tree"
fi

consumer_source="$run_dir/header-only-installed-consumer.cpp"
for ((pair = 1; pair <= compile_pairs; pair++)); do
  if ((pair % 2)); then roles=(candidate baseline); else roles=(baseline candidate); fi
  for role in "${roles[@]}"; do
    mapfile -t consumer_cflags < <(tr ' ' '\n' < "$run_dir/metadata/$role-installed-consumer-cflags.txt" | sed '/^$/d')
    output="$run_dir/builds/$role/installed-header-only-consumer-pair$(printf '%02d' "$pair")"
    run_timed "$run_dir/metadata/$role-installed-consumer-pair$(printf '%02d' "$pair").json" \
      "$cxx" -O3 -std=c++20 "${consumer_cflags[@]}" "$consumer_source" -o "$output"
  done
done

bench_compare="$candidate_tree/benchmarks/tools/header_only/compare.py"
run_compare() {
  local left="$1" right="$2" pair_count="$3" selected_filter="$4" output="$5"
  mkdir -p "$output"
  srun --ntasks=1 --cpus-per-task=1 --cpu-bind=cores \
    python3 - "$bench_compare" "$left" "$right" "$pair_count" "$benchmark_matrix" \
      "$selected_filter" "$min_time" "$output" "$seed" <<'PY'
import os
import subprocess
import sys

script, baseline, candidate, pairs, matrix, filter_value, min_time, output, seed = sys.argv[1:]
affinity = os.sched_getaffinity(0)
if not affinity:
    raise SystemExit("Slurm step has no CPU affinity")
cpu = min(affinity)
command = [sys.executable, script, baseline, candidate,
           f"--pairs={pairs}", f"--seed={seed}", f"--cpu={cpu}",
           f"--matrix={matrix}", f"--filter={filter_value}",
           f"--min-time={min_time}", f"--output-dir={output}"]
print("Slurm step affinity:", sorted(affinity), flush=True)
print("comparison command:", " ".join(command), flush=True)
subprocess.run(command, check=True)
PY
}

baseline_exe="$run_dir/builds/baseline/header-only/benchmarks/tools/header_only/pernix-header-only-bench"
candidate_exe="$run_dir/builds/candidate/header-only/benchmarks/tools/header_only/pernix-header-only-bench"
run_compare "$baseline_exe" "$baseline_exe" "$pairs" "$filter" "$run_dir/results/baseline-noise"
run_compare "$baseline_exe" "$candidate_exe" "$pairs" "$filter" "$run_dir/results/baseline-candidate"

if [[ "$matrix" == focused ]]; then
  goal02_exe="$run_dir/builds/goal02/header-only/benchmarks/tools/header_only/pernix-header-only-bench"
  run_compare "$goal02_exe" "$candidate_exe" "$pairs" "$filter" "$run_dir/results/goal02-candidate"
  run_compare "$baseline_exe" "$baseline_exe" "$pairs" "$resolve_filter" "$run_dir/results/resolve-baseline-noise"
  run_compare "$baseline_exe" "$candidate_exe" "$pairs" "$resolve_filter" "$run_dir/results/resolve-baseline-candidate"
  run_compare "$goal02_exe" "$candidate_exe" "$pairs" "$resolve_filter" "$run_dir/results/resolve-goal02-candidate"
fi

if [[ "$perf_mode" != off && ( "$perf_mode" == 1 || ( "$perf_mode" == auto && "$matrix" == focused ) ) ]]; then
  perf_filter="${PERNIX_PERF_FILTER:-HeaderOnly/(Dequantize/f32/signed/bits:32/block:64|Decompress/f32/signed/bits:32/block:512|Quantize/f32/bits:12/block:512|Resolve/f32/bits:32/block:512).*}"
  perf_status="$run_dir/metadata/perf-counter-status.txt"
  if ! command -v perf >/dev/null 2>&1; then
    echo "perf is unavailable on this compute node" > "$perf_status"
  else
    perf_failed=0
    for role in baseline candidate goal02; do
      if [[ "$role" == goal02 && "$matrix" != focused ]]; then continue; fi
      exe="$run_dir/builds/$role/header-only/benchmarks/tools/header_only/pernix-header-only-bench"
      perf_output="$run_dir/results/perf-$role.csv"
      perf_json="$run_dir/results/perf-$role.json"
      if ! srun --ntasks=1 --cpus-per-task=1 --cpu-bind=cores \
        perf stat -x, -o "$perf_output" -e cycles,instructions,branches,branch-misses -- \
        "$exe" "--pernix-matrix=initial" "--benchmark_filter=$perf_filter" \
        "--benchmark_min_time=${PERNIX_PERF_MIN_TIME:-0.5s}" \
        --benchmark_repetitions=1 "--benchmark_out=$perf_json" --benchmark_out_format=json; then
        perf_failed=1
      fi
    done
    if [[ "$perf_failed" -eq 0 ]]; then
      echo "requested cycles,instructions,branches,branch-misses for baseline/candidate/original Goal 02; see CSV files" > "$perf_status"
    else
      echo "perf stat was attempted; one or more events were unsupported or access was denied. See CSV files and Slurm output." > "$perf_status"
    fi
  fi
fi

cat > "$run_dir/metadata/artifacts.txt" <<EOF
result_directory=$run_dir
baseline_source=$baseline_rev
candidate_source=$candidate_rev
goal02_source=$goal02_rev
harness_revision=$harness_rev
compiler=$compiler
matrix=$matrix
raw_comparison_directories=$run_dir/results
EOF
echo "Goal 02c native run artifacts: $run_dir"
