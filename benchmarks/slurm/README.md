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
