# Cleanup Goal 02c

## Starting commit

Goal 02c started at `939e9cb62a8448e45bc42c442da38c2e8cb7266a` on `dev/modernization`. Before work, `git fetch origin dev/modernization` confirmed that local and remote were both at this commit and the tracked tree was clean. The `.serena/` directory was preserved.

The performance comparison remains the Goal 02 baseline `0d6e17fff25925fb903c5ff8e98818380dd9d385` against the Goal 02b candidate `dac129e63c535e6e76c549c03384429b96b395a0`. The Goal 02 implementation `aafb9a3066b55f68e73e70f0f494bb352b2cc339` is included for the focused candidate comparison. The Goal 02b report and both historical reports remain intact.

## Native hardware environment

No native performance run could be performed from this environment. It has no `sbatch`, `srun`, `sinfo`, or `scontrol`, and `lscpu` identifies the visible Xeon W-2133 as a KVM virtual CPU. The SSH configuration has no PC2/Noctua login entry; its `Host *` default is not cluster access. `hpc-prf-tenstorrent` is the project/account name supplied for this task, not a configured host. No benchmark was rerun on KVM for Goal 02c.

The current public PC2 pages consulted for this preparation list Noctua 2's `normal` partition as the CPU partition, with AMD EPYC 7763 nodes, AVX2, 128 cores per node and SMT disabled. PC2's compute-job documentation says allocations are named Slurm accounts and allocated CPU cores are exclusive even when a node is shared. Its access documentation requires PC2 account/project membership and a university network or VPN route. See [Noctua 2 partitions](https://upb-pc2.atlassian.net/wiki/spaces/PC2DOK/pages/1902981), [compute jobs and project accounts](https://upb-pc2.atlassian.net/wiki/spaces/PC2DOK/pages/1902952/Running%2BCompute%2BJobs), and [SSH access](https://upb-pc2.atlassian.net/wiki/spaces/PC2DOK/pages/1903462/Access%2Bwith%2BSSH). These pages are site-managed; the actual account authorization and available compiler modules could not be checked here.

The reusable script targets that documented CPU configuration with one task, four allocated cores, one-core benchmark steps and no GPU. It does not request a whole node: PC2 documents exclusive CPU-core allocations, while full-node exclusivity charges the complete node. The four-hour wall limit is configurable at `sbatch` submission and is used for the initial/focused runs plus optional extended matrix.

## Benchmark reproducibility

Added [`benchmarks/slurm/header-only-regression.sbatch`](../../../benchmarks/slurm/header-only-regression.sbatch) and documented it in [`benchmarks/slurm/README.md`](../../../benchmarks/slurm/README.md). The script commits are `a88943c7ff6b66feaef59119f3af576b3b592466` and `6e863200a5453f6cdacd3d5fab82fce28d8e13aa`. It:

- Creates independent detached worktrees for `0d6e17f`, `dac129e` and, in focused mode, `aafb9a3`.
- Copies the exact benchmark harness from `c295503d6002e59fd4da2acb81b4174bdc910a4e` into each worktree. The baseline receives benchmark-only files; its production headers remain from the baseline commit.
- Builds each header-only benchmark separately with the same compiler, release mode and benchmark dependency. It checks `ldd` to reject any `libpernix` link.
- Uses the committed deterministic inputs and independent oracle preflight in every benchmark case.
- Runs randomized independent-process pairs on a single Slurm-bound CPU and records raw Google Benchmark JSON plus paired summaries.
- Records Slurm job/node/resource metadata, source revisions, compiler and build commands, compiler invocation counts, Meson/Ninja versions, CPU/memory/kernel information and loaded modules.
- Measures clean build setup/compile times, header-only benchmark size and sections, shared library size/sections, production object totals, exported symbol name/type pairs, and installed header-only consumer build times. Consumer builds are interleaved for at least ten pairs.
- Attempts `cycles,instructions,branches,branch-misses` in focused mode when `perf` is installed. It keeps timing results if access is denied or events are unavailable and records that condition. Counters wrap the benchmark process, including startup and correctness preflight, so they are diagnostic rather than kernel-only counts.

The batch defaults are `PERNIX_BASELINE_REV=0d6e17f`, `PERNIX_CANDIDATE_REV=dac129e`, `PERNIX_GOAL02_REV=aafb9a3`, `PERNIX_HARNESS_REV=c295503`, `PERNIX_COMPILER=gcc`, and `PERNIX_MATRIX=focused`. Compiler module names are deliberately not fixed; use modules confirmed on the cluster. Results remain outside Git under `$HOME/.cache/pernix/goal02c` unless `PERNIX_RESULT_ROOT` is set.

Run the jobs one at a time from the updated branch on the PC2 login node, waiting for each to finish before submitting the next:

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

Then repeat with `PERNIX_COMPILER=clang`, and repeat both compilers with `PERNIX_MATRIX=focused` and `PERNIX_MATRIX=extended`. Initial mode enforces at least 10 pairs over the 105 cases. Focused mode enforces at least 20 pairs for baseline noise, baseline/candidate, and Goal 02/candidate, including a separate resolver-family comparison. Extended mode runs baseline noise and baseline/candidate over all registered extended cases by default. `PERNIX_PAIRS`, `PERNIX_MIN_TIME`, and `PERNIX_FILTER` can tune a job without changing its source revisions. Do not start the next job while a previous timing job is running.

The script and README additions passed `bash -n` and `shellcheck -x`. A dry worktree test confirmed that the Goal 02 benchmark-only overlay from `c295503` applies to the historical baseline. The Slurm script itself could not be submitted or integration-tested without Slurm and PC2 access.

## Baseline measurement noise

Not measured in Goal 02c. The required native baseline-versus-baseline runs remain pending for GCC and Clang. The KVM noise data in [Goal 02b](goal-02b.md) is not substituted for this native gate.

## Initial matrix results

Not measured. The prepared `PERNIX_MATRIX=initial` run uses f32, widths 1/12/32, all five block sizes, 32 blocks per request and all seven operation families. It runs at least ten randomized paired comparisons for baseline noise and baseline/candidate under each compiler.

## Focused regression results

Not measured. The prepared focused filter covers f32 signed dequantization at widths 12 and 32 with 64-byte blocks, f32 signed decompression at width 32 with 512-byte blocks, and the width-12 quantize control at 512-byte blocks. It runs at least 20 pairs for baseline noise, baseline/candidate and Goal 02/candidate. No new performance conclusion is drawn from the existing virtualized results.

## Extended matrix results

Not measured. Extended mode supports the existing f32/f64, width, signed/unsigned and 1/32/512-block workload matrix. It can run all registered cases or a user-selected Google Benchmark filter. Its correctness preflight is part of every run.

## Callback resolution overhead

Not measured on native hardware. Focused mode runs the resolver family separately for all three comparisons. Initial/extended compress cases also include one-block and larger requests, so the isolated resolver measurement can be considered alongside single-block and sustained workloads. The previous +8.86% result and approximately one-nanosecond absolute change remain unconfirmed on physical hardware. Resolution stays outside processing loops.

## Hardware counter analysis

No counters were collected because this environment has no native compute node. Focused-mode jobs attempt the four requested core events and preserve permission/unsupported-event errors in their result directory. No event availability or counter value is assumed.

## Compilation-time comparison

Not measured. Each role's release Meson setup and target compilation are timed separately. The script also records compiler invocations and runs at least ten interleaved installed header-only consumer compilation pairs. The exact benchmark harness and compiler settings are shared across source revisions. Comparison and any >5% investigation must wait for job artifacts.

## Binary-size comparison

Not measured. The prepared output records header-only benchmark and installed consumer file sizes and `size -A` sections, production object-file count/bytes, shared-library file size and `size -A` sections, and sorted exported symbol/type pairs. ELF `.text` is reported from `size -A` separately from total file size so it is not conflated with an aggregate text metric. No size result is inferred from the previous builds.

## Correctness validation

No production code changed. Goal 02b's existing GCC/Clang, sanitizer, installed-consumer, architecture and functional evidence remains applicable to the unchanged candidate revision `dac129e`. The native job's benchmark preflight checks each measured operation against the independent validation oracle before timing; the paired runs also require matching case names. The installed consumer is built and executed against staged installed headers and is checked for absence of a `libpernix` dependency. These native preflight/consumer checks remain pending until a job runs.

## Production changes

None. CT-001 canonical geometry, CT-002 shared callback generation, the invalid-index sentinel check, direct width-independent dequantization callbacks, and existing runtime selection boundaries are unchanged.

## Acceptance decision

**Blocked; no native acceptance decision.** Physical x86-64 measurements, baseline variability, both compiler matrices, focused workload results, resolver analysis, and build/size measurements have not been collected. The previously measured KVM values do not meet the native hardware requirement. Do not mark the performance gate passed or begin Goal 03 on this evidence.

## CT-002 final status

CT-002 remains `implemented` with `validation_status: awaiting-performance-validation`. No unrelated finding was changed. CT-001 remains validated; LUT-001 and LUT-008 remain revalidated; LUT-002 remains retained with functional-only vector-length evidence.

## Remaining limitations

- This environment cannot reach or submit to PC2. The Noctua2 login alias, VPN route and authorized project membership were unavailable to verify.
- Noctua2 compiler modules and project-specific time/quota settings must be confirmed on the login node. `PERNIX_MODULES` and `PERNIX_ENV_INIT_SCRIPT` are configurable for those verified settings.
- The script has local syntax/lint and overlay validation only; Slurm integration and all performance/build measurements await an authorized compute job.
- No output directory, job ID, physical node name, compiler module version, benchmark statistics or hardware-counter result exists yet.

## Readiness for Goal 03

Goal 03 is **not ready**. Run the initial GCC and Clang matrices, then focused GCC and Clang runs with baseline noise and the Goal 02/candidate comparison. Resolve the individual 3% threshold cases using paired confidence intervals on the physical node. Collect the extended matrix and build/size results. Update CT-002 only after these results establish a pass or a documented performance decision.
