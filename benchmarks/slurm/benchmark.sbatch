#!/usr/bin/env bash
#SBATCH --job-name=pernix-bench
#SBATCH --output=pernix-bench-%j.out

set -euo pipefail

submit_dir="${SLURM_SUBMIT_DIR:-$PWD}"
if [[ -n "${PERNIX_ENV_INIT_SCRIPT:-}" ]]; then
  if [[ ! -r "$PERNIX_ENV_INIT_SCRIPT" ]]; then
    echo "PERNIX_ENV_INIT_SCRIPT is not readable: $PERNIX_ENV_INIT_SCRIPT" >&2
    exit 2
  fi
  # Site-specific module/environment setup is supplied by the experiment owner.
  # shellcheck disable=SC1090
  source "$PERNIX_ENV_INIT_SCRIPT"
fi
if [[ -n "${PERNIX_MODULES:-}" ]]; then
  if ! command -v module >/dev/null 2>&1; then
    echo "PERNIX_MODULES was set but the site's module command is unavailable" >&2
    exit 2
  fi
  # Intentional word splitting: this is a space-separated list of site module names.
  # shellcheck disable=SC2086
  module load $PERNIX_MODULES
fi
cpus_per_task="${SLURM_CPUS_PER_TASK:-}"
if [[ ! "$cpus_per_task" =~ ^[1-9][0-9]*$ ]]; then
  echo "SLURM_CPUS_PER_TASK must be set by the sbatch allocation" >&2
  exit 2
fi

benchmark_exe="${PERNIX_BENCH_EXE:-$submit_dir/build-bench/benchmarks/pernix-bench}"
if [[ ! -x "$benchmark_exe" ]]; then
  echo "benchmark executable is missing or not executable: $benchmark_exe" >&2
  exit 2
fi

suite="${PERNIX_SUITE:-standard}"
execution="${PERNIX_EXECUTION:-sequential}"
omp_threads="${PERNIX_OMP_THREADS:-$cpus_per_task}"
omp_mode="${PERNIX_OMP_MODE:-forced}"
min_bytes_per_thread="${PERNIX_MIN_BYTES_PER_THREAD:-16384}"
min_time="${PERNIX_MIN_TIME:-1s}"
repetitions="${PERNIX_REPETITIONS:-5}"
cpu_bind="${PERNIX_CPU_BIND:-cores}"
case "$execution" in
  sequential) default_filter='.*sequential.*' ;;
  openmp) default_filter='.*openmp.*' ;;
  both) default_filter='.*' ;;
  *) echo "PERNIX_EXECUTION must be sequential, openmp, or both" >&2; exit 2 ;;
esac
if [[ "$suite" == "latency" && "$execution" != "sequential" ]]; then
  echo "the latency suite contains single-block cases and has no OpenMP execution policy" >&2
  exit 2
fi
filter="${PERNIX_BENCH_FILTER:-$default_filter}"

if [[ ! "$omp_threads" =~ ^[1-9][0-9]*$ || "$omp_threads" -gt "$cpus_per_task" ]]; then
  echo "PERNIX_OMP_THREADS must be between 1 and SLURM_CPUS_PER_TASK ($cpus_per_task)" >&2
  exit 2
fi
if [[ ! "$repetitions" =~ ^[1-9][0-9]*$ ]]; then
  echo "PERNIX_REPETITIONS must be a positive integer" >&2
  exit 2
fi
if [[ "$omp_mode" != "forced" && "$omp_mode" != "auto" ]]; then
  echo "PERNIX_OMP_MODE must be forced or auto" >&2
  exit 2
fi
if [[ ! "$min_bytes_per_thread" =~ ^[0-9]+$ ]]; then
  echo "PERNIX_MIN_BYTES_PER_THREAD must be a nonnegative integer" >&2
  exit 2
fi

case "$execution" in
  openmp|both)
    export OMP_NUM_THREADS="$omp_threads"
    export OMP_DYNAMIC=FALSE
    export OMP_PROC_BIND="${OMP_PROC_BIND:-close}"
    export OMP_PLACES="${OMP_PLACES:-cores}"
    thread_args=("--pernix-threads=$omp_threads" "--pernix-openmp-mode=$omp_mode"
                 "--pernix-min-bytes-per-thread=$min_bytes_per_thread")
    ;;
  sequential)
    thread_args=()
    ;;
esac

result_root="${PERNIX_RESULT_ROOT:-$HOME/.cache/pernix/experiments}"
timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
host="$(hostname -s | tr -c 'A-Za-z0-9._-' '_')"
commit="$(git -C "$submit_dir" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
job_id="${SLURM_JOB_ID:-manual}"
result_dir="$result_root/${timestamp}-${host}-${commit}-job${job_id}"
mkdir -p "$result_root"
if [[ -n "${PERNIX_CONFIG:-}" ]]; then
  config_path="$PERNIX_CONFIG"
  if [[ "$config_path" != /* ]]; then config_path="$submit_dir/$config_path"; fi
  if [[ ! -r "$config_path" ]]; then
    echo "PERNIX_CONFIG is not readable: $config_path" >&2
    exit 2
  fi
  runner="$submit_dir/benchmarks/tools/run_experiment.py"
  run_id="slurm-${job_id}-${timestamp}"
  echo "PERNIX experiment config: $config_path"
  srun --ntasks=1 --cpus-per-task="$cpus_per_task" --cpu-bind="$cpu_bind" \
    python3 "$runner" --config "$config_path" --output-dir "$result_root" --run-id "$run_id"
else
  if ! mkdir "$result_dir"; then
    echo "result directory already exists: $result_dir" >&2
    exit 2
  fi
  echo "PERNIX executable: $benchmark_exe"
  echo "PERNIX result directory: $result_dir"
  echo "PERNIX suite=$suite execution=$execution cpus=$cpus_per_task OpenMP_threads=$omp_threads"
  srun --ntasks=1 --cpus-per-task="$cpus_per_task" --cpu-bind="$cpu_bind" \
    "$benchmark_exe" \
    "--pernix-suite=$suite" "${thread_args[@]}" \
    "--benchmark_filter=$filter" \
    "--benchmark_min_time=$min_time" \
    "--benchmark_repetitions=$repetitions" \
    --benchmark_out="$result_dir/results.json" \
    --benchmark_out_format=json 2>&1 | tee "$result_dir/benchmark.log"
  echo "Raw results: $result_dir/results.json"
fi
