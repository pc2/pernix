# Slurm execution

Build the framework on a login node or in a site-approved build job. Enable OpenMP for scaling runs:

```bash
meson setup build-bench --buildtype=release -Dbenchmarks=enabled -Dopenmp=enabled
meson compile -C build-bench
```

Submit from the repository root with a CPU allocation:

```bash
sbatch --cpus-per-task=16 benchmarks/slurm/benchmark.sbatch
```

The script requires `SLURM_CPUS_PER_TASK`, binds one task to its allocation, disables OpenMP dynamic teams, and defaults
to sequential cases. Each run writes outside the checkout under `$HOME/.cache/pernix/experiments/` by default; set
`PERNIX_RESULT_ROOT` for another external filesystem. The JSON context includes Slurm job, node, partition, and
allocation metadata when Slurm provides those variables.

Configure a run through environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `PERNIX_BENCH_EXE` | `$SLURM_SUBMIT_DIR/build-bench/benchmarks/pernix-bench` | Benchmark executable |
| `PERNIX_SUITE` | `standard` | `smoke`, `standard`, `full`, `scaling`, or `latency` |
| `PERNIX_EXECUTION` | `sequential` | `sequential`, `openmp`, or `both` |
| `PERNIX_OMP_THREADS` | `SLURM_CPUS_PER_TASK` | OpenMP team request; cannot exceed the allocation |
| `PERNIX_OMP_MODE` | `forced` | `forced` preserves historical OpenMP cases; `auto` enables the production threshold |
| `PERNIX_MIN_BYTES_PER_THREAD` | `16384` | Logical work threshold per worker for automatic execution |
| `PERNIX_BENCH_FILTER` | Based on execution mode | Google Benchmark regular expression |
| `PERNIX_MIN_TIME` | `1s` | Google Benchmark minimum duration in seconds; use the `s` suffix |
| `PERNIX_REPETITIONS` | `5` | Repetitions per benchmark case |
| `PERNIX_CPU_BIND` | `cores` | Value forwarded to `srun --cpu-bind` |
| `PERNIX_RESULT_ROOT` | `$HOME/.cache/pernix/experiments` | Parent directory for result runs |
| `PERNIX_CONFIG` | unset | Versioned JSON experiment config run through the reproducibility runner |
| `PERNIX_ENV_INIT_SCRIPT` | unset | Site environment setup script sourced by the batch job |
| `PERNIX_MODULES` | unset | Space-separated site module names to load |

Examples:

```bash
PERNIX_EXECUTION=openmp PERNIX_SUITE=scaling PERNIX_OMP_THREADS=16 \
  PERNIX_MIN_TIME=2s sbatch --cpus-per-task=16 benchmarks/slurm/benchmark.sbatch

PERNIX_EXECUTION=both PERNIX_SUITE=standard PERNIX_BENCH_FILTER='.*bits:12.*' \
  sbatch --cpus-per-task=8 benchmarks/slurm/benchmark.sbatch

PERNIX_EXECUTION=openmp PERNIX_OMP_MODE=auto PERNIX_MIN_BYTES_PER_THREAD=16384 \
  sbatch --cpus-per-task=8 benchmarks/slurm/benchmark.sbatch
```

For Otus and Noctua 2, use the account, partition, time limit, compiler, and module setup supplied by the current local
research-computing documentation. Pass those site-specific options to `sbatch`, for example `--account="$ACCOUNT"`
and `--partition="$PARTITION"`, and load the site's supported compiler and OpenMP runtime before running. The script
does not assume personal accounts, partition names, module versions, or local Slurm policy. Set `PERNIX_CONFIG` to a
checked-in experiment specification to preserve the command, metadata, and raw JSON in the versioned result envelope.
No cluster job was submitted as part of this framework work.

## Goal 02c native header-only acceptance run

`header-only-regression.sbatch` builds the Goal 02 baseline and Goal 02b candidate in separate detached worktrees and build directories. It overlays the same committed header-only benchmark harness (`c295503d6002e59fd4da2acb81b4174bdc910a4e`) onto each source revision, then verifies that neither benchmark executable nor the installed header-only consumer links `libpernix`.

The batch defaults target the PC2 Noctua 2 CPU partition: `normal`, project account `hpc-prf-tenstorrent`, one task, four allocated CPU cores, and a four-hour limit. The benchmark comparison runs in one-core Slurm steps and pins both child processes to the step's allocated core. PC2 documents the Noctua 2 `normal` partition as CPU nodes with AMD EPYC 7763, AVX2, 128 cores per node and SMT disabled. Allocated cores are exclusive, while nodes can be shared; the job does not request a whole node. Confirm that the account is authorized for Noctua 2 before submitting.

The script records the job and node, `lscpu`, memory, kernel, CPU affinity, compiler versions, Meson/Ninja/Slurm versions, loaded modules, compiler commands, source revisions, build times, executable and ELF section sizes, object totals, and exported symbols. Results and build artifacts go outside the checkout under `$HOME/.cache/pernix/goal02c` by default; set `PERNIX_RESULT_ROOT` to a suitable project scratch directory if preferred.

Run one job at a time to keep the benchmark environment quiet. From the repository checkout on the PC2 login node, submit one of these commands, wait for that job to finish, then submit the next:

```bash
git fetch origin dev/modernization
git switch dev/modernization
git pull --ff-only

PERNIX_RESULT_ROOT="${PERNIX_RESULT_ROOT:-$HOME/.cache/pernix/goal02c}"
mkdir -p "$PERNIX_RESULT_ROOT/slurm"
PERNIX_COMPILER=gcc PERNIX_MATRIX=initial PERNIX_RESULT_ROOT="$PERNIX_RESULT_ROOT" \
  sbatch --export=ALL --output="$PERNIX_RESULT_ROOT/slurm/pernix-ho-%j.out" \
  benchmarks/slurm/header-only-regression.sbatch
```

Repeat with `PERNIX_COMPILER=clang` for Clang and `PERNIX_MATRIX=focused` or `PERNIX_MATRIX=extended` for the other matrices. `squeue -u "$USER"` shows job state. Do not submit the next acceptance run until the prior benchmark job has exited.

The initial mode runs baseline noise and baseline/candidate comparisons with at least 10 pairs across all 105 cases. Focused mode runs at least 20 pairs for baseline noise, baseline/candidate, and original Goal 02/candidate; it also repeats the resolver-only family in all three comparisons. Extended mode runs baseline noise and baseline/candidate across the benchmark's extended cases. The benchmark performs its independent-oracle preflight before each case is timed. `compare.py` writes raw per-process JSON and summaries with paired latency changes, distributions, confidence intervals, and child resource usage.

For compilers provided as modules, inspect the site's available modules on the login node and pass the exact installed names, for example:

```bash
PERNIX_COMPILER=gcc PERNIX_MODULES="$SITE_GCC_MODULES" PERNIX_MATRIX=focused \
  sbatch --export=ALL benchmarks/slurm/header-only-regression.sbatch
```

The script supports `PERNIX_BASELINE_REV`, `PERNIX_CANDIDATE_REV`, `PERNIX_GOAL02_REV`, `PERNIX_HARNESS_REV`, `PERNIX_PAIRS`, `PERNIX_MIN_TIME`, `PERNIX_FILTER`, `PERNIX_RESOLVE_FILTER`, `PERNIX_BUILD_JOBS`, `PERNIX_COMPILE_PAIRS`, `PERNIX_RESULT_ROOT`, `PERNIX_ENV_INIT_SCRIPT`, `PERNIX_MODULES`, and `PERNIX_PERF_COUNTERS`. Hardware-counter collection is attempted for the focused mode by default; unsupported events or permissions are recorded without discarding timing results. Those counters include process startup and correctness preflight and are diagnostic rather than kernel-only counts.

Current PC2 references: [Noctua 2 node types and partitions](https://upb-pc2.atlassian.net/wiki/spaces/PC2DOK/pages/1902981), [running compute jobs and project accounts](https://upb-pc2.atlassian.net/wiki/spaces/PC2DOK/pages/1902952/Running%2BCompute%2BJobs), and [SSH access requirements](https://upb-pc2.atlassian.net/wiki/spaces/PC2DOK/pages/1903462/Access%2Bwith%2BSSH). These site-managed pages may change; verify access and current compiler modules on the cluster before submission.
