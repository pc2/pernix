#!/usr/bin/env python3
"""Run randomized paired header-only benchmark comparisons and summarize JSON."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import resource
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Callable


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return math.nan
    location = (len(ordered) - 1) * probability
    low = math.floor(location)
    high = math.ceil(location)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (location - low)


def describe(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "stddev": None, "cv_percent": None, "min": None,
                "p05": None, "p25": None, "median": None, "p75": None, "p95": None, "max": None}
    mean = statistics.fmean(values)
    stddev = statistics.stdev(values) if len(values) > 1 else 0.0
    return {
        "count": len(values),
        "mean": mean,
        "stddev": stddev,
        "cv_percent": (100.0 * stddev / abs(mean)) if mean != 0.0 else None,
        "min": min(values),
        "p05": percentile(values, 0.05),
        "p25": percentile(values, 0.25),
        "median": statistics.median(values),
        "p75": percentile(values, 0.75),
        "p95": percentile(values, 0.95),
        "max": max(values),
    }


def bootstrap_interval(values: list[float], statistic: Callable[[list[float]], float], seed: int) -> list[float] | None:
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    resampled: list[float] = []
    for _ in range(5000):
        sample = [rng.choice(values) for _ in values]
        resampled.append(statistic(sample))
    return [percentile(resampled, 0.025), percentile(resampled, 0.975)]


def child_usage_delta(before: resource.struct_rusage, after: resource.struct_rusage) -> dict[str, float | int]:
    return {
        "user_cpu_seconds": after.ru_utime - before.ru_utime,
        "system_cpu_seconds": after.ru_stime - before.ru_stime,
        "minor_page_faults": after.ru_minflt - before.ru_minflt,
        "major_page_faults": after.ru_majflt - before.ru_majflt,
        "voluntary_context_switches": after.ru_nvcsw - before.ru_nvcsw,
        "involuntary_context_switches": after.ru_nivcsw - before.ru_nivcsw,
    }


def read_measurements(path: Path) -> tuple[dict[str, dict[str, float]], dict[str, str]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    rows: dict[str, dict[str, float]] = {}
    for row in document.get("benchmarks", []):
        if row.get("error_occurred"):
            raise RuntimeError(f"benchmark error in {path}: {row.get('error_message', row)}")
        name = row.get("name")
        if not name or "real_time" not in row:
            continue
        if name in rows:
            raise RuntimeError(f"duplicate benchmark row {name!r} in {path}; use one repetition per process")
        rows[name] = {
            "latency_ns": float(row["real_time"]),
            "items_per_second": float(row["items_per_second"]) if "items_per_second" in row else math.nan,
            "bytes_per_second": float(row["bytes_per_second"]) if "bytes_per_second" in row else math.nan,
        }
    if not rows:
        raise RuntimeError(f"no benchmark rows found in {path}")
    context = {str(key): str(value) for key, value in document.get("context", {}).items()
               if key in {"pernix_source_revision", "pernix_source_dirty", "compiler_id", "compiler_version",
                          "compiler_flags", "build_type", "google_benchmark_version", "cxx_standard",
                          "num_cpus", "mhz_per_cpu", "host_name"}}
    return rows, context


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="baseline pernix-header-only-bench executable")
    parser.add_argument("candidate", type=Path, help="candidate pernix-header-only-bench executable")
    parser.add_argument("--pairs", type=int, default=10, help="independent randomized process pairs (default: 10)")
    parser.add_argument("--seed", type=int, default=20261230, help="order and bootstrap seed")
    parser.add_argument("--cpu", type=int, help="pin each benchmark process to this Linux CPU")
    parser.add_argument("--matrix", choices=("initial", "extended"), default="initial")
    parser.add_argument("--filter", default="HeaderOnly/.*", help="Google Benchmark filter")
    parser.add_argument("--min-time", default="0.05s", help="Google Benchmark minimum time per case")
    parser.add_argument("--output-dir", type=Path, required=True, help="directory for raw runs and summary.json")
    args = parser.parse_args()

    if args.pairs < 2:
        parser.error("--pairs must be at least 2")
    baseline = args.baseline.resolve()
    candidate = args.candidate.resolve()
    for executable in (baseline, candidate):
        if not executable.is_file() or not os.access(executable, os.X_OK):
            parser.error(f"not an executable file: {executable}")
    if args.cpu is not None and (not hasattr(os, "sched_getaffinity") or args.cpu not in os.sched_getaffinity(0)):
        parser.error(f"CPU {args.cpu} is not in this process's affinity mask")

    output_dir = args.output_dir.resolve()
    raw_dir = output_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    binaries = {"baseline": baseline, "candidate": candidate}
    samples: dict[str, dict[str, list[dict[str, float]]]] = {"baseline": {}, "candidate": {}}
    contexts: dict[str, dict[str, str]] = {}
    runs: list[dict[str, object]] = []

    for pair_index in range(args.pairs):
        order = ["baseline", "candidate"]
        rng.shuffle(order)
        pair_rows: dict[str, dict[str, dict[str, float]]] = {}
        for role in order:
            raw_path = raw_dir / f"{role}-pair-{pair_index + 1:02d}.json"
            command = [
                str(binaries[role]),
                f"--pernix-matrix={args.matrix}",
                f"--benchmark_filter={args.filter}",
                f"--benchmark_min_time={args.min_time}",
                "--benchmark_repetitions=1",
                f"--benchmark_out={raw_path}",
                "--benchmark_out_format=json",
            ]
            preexec = None
            if args.cpu is not None:
                preexec = lambda cpu=args.cpu: os.sched_setaffinity(0, {cpu})
            before = resource.getrusage(resource.RUSAGE_CHILDREN)
            completed = subprocess.run(command, text=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                       check=False, preexec_fn=preexec)
            after = resource.getrusage(resource.RUSAGE_CHILDREN)
            if completed.returncode != 0:
                raise RuntimeError(f"benchmark failed ({completed.returncode}): {completed.stderr.strip()}")
            rows, context = read_measurements(raw_path)
            pair_rows[role] = rows
            contexts.setdefault(role, context)
            runs.append({
                "pair": pair_index + 1,
                "role": role,
                "order_in_pair": len(pair_rows),
                "command": command,
                "raw_json": str(raw_path),
                "resource_usage_delta": child_usage_delta(before, after),
            })

        if set(pair_rows["baseline"]) != set(pair_rows["candidate"]):
            missing_candidate = sorted(set(pair_rows["baseline"]) - set(pair_rows["candidate"]))
            missing_baseline = sorted(set(pair_rows["candidate"]) - set(pair_rows["baseline"]))
            raise RuntimeError(f"pair {pair_index + 1} has different benchmark cases: candidate missing {missing_candidate[:3]}, baseline missing {missing_baseline[:3]}")
        for name in pair_rows["baseline"]:
            samples["baseline"].setdefault(name, []).append(pair_rows["baseline"][name])
            samples["candidate"].setdefault(name, []).append(pair_rows["candidate"][name])

    cases: dict[str, dict[str, object]] = {}
    family_pairs: dict[str, list[list[float]]] = {}
    for name in sorted(samples["baseline"]):
        baseline_rows = samples["baseline"][name]
        candidate_rows = samples["candidate"][name]
        latency_differences = [100.0 * (new["latency_ns"] / old["latency_ns"] - 1.0)
                               for old, new in zip(baseline_rows, candidate_rows)]
        speed_differences = [100.0 * (new["items_per_second"] / old["items_per_second"] - 1.0)
                             for old, new in zip(baseline_rows, candidate_rows)
                             if math.isfinite(old["items_per_second"]) and old["items_per_second"] > 0.0 and
                             math.isfinite(new["items_per_second"])]
        seed = args.seed ^ sum(name.encode("utf-8"))
        case_entry = {
            "baseline_latency_ns": describe([row["latency_ns"] for row in baseline_rows]),
            "candidate_latency_ns": describe([row["latency_ns"] for row in candidate_rows]),
            "paired_latency_change_percent": describe(latency_differences),
            "paired_latency_change_mean_ci95_percent": bootstrap_interval(latency_differences, statistics.fmean, seed),
            "paired_latency_change_median_ci95_percent": bootstrap_interval(latency_differences, statistics.median, seed + 1),
            "paired_items_per_second_change_percent": describe(speed_differences),
            "baseline_bytes_per_second_median": statistics.median(
                row["bytes_per_second"] for row in baseline_rows if math.isfinite(row["bytes_per_second"]))
                if any(math.isfinite(row["bytes_per_second"]) for row in baseline_rows) else None,
            "candidate_bytes_per_second_median": statistics.median(
                row["bytes_per_second"] for row in candidate_rows if math.isfinite(row["bytes_per_second"]))
                if any(math.isfinite(row["bytes_per_second"]) for row in candidate_rows) else None,
        }
        cases[name] = case_entry
        family = name.split("/", 2)[1]
        family_pairs.setdefault(family, []).append(latency_differences)

    operation_summary: dict[str, dict[str, object]] = {}
    for family, per_case_pair_changes in sorted(family_pairs.items()):
        per_pair_family = [statistics.median(case_changes[pair] for case_changes in per_case_pair_changes)
                           for pair in range(args.pairs)]
        all_case_medians = [statistics.median(case_changes) for case_changes in per_case_pair_changes]
        operation_summary[family] = {
            "case_count": len(per_case_pair_changes),
            "median_case_latency_change_percent": statistics.median(all_case_medians),
            "paired_family_latency_change_percent": describe(per_pair_family),
            "paired_family_latency_change_mean_ci95_percent": bootstrap_interval(
                per_pair_family, statistics.fmean, args.seed ^ sum(family.encode("utf-8"))),
            "paired_family_latency_change_median_ci95_percent": bootstrap_interval(
                per_pair_family, statistics.median, args.seed ^ sum(family.encode("utf-8")) ^ 0x5A5A),
        }

    report = {
        "schema_version": 1,
        "comparison": {
            "baseline_binary": str(baseline),
            "candidate_binary": str(candidate),
            "baseline_build_context": contexts.get("baseline", {}),
            "candidate_build_context": contexts.get("candidate", {}),
            "matrix": args.matrix,
            "benchmark_filter": args.filter,
            "min_time": args.min_time,
            "pairs": args.pairs,
            "random_order_seed": args.seed,
            "pinned_cpu": args.cpu,
        },
        "operation_families": operation_summary,
        "cases": cases,
        "runs": runs,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"wrote {summary_path}")
    for family, result in operation_summary.items():
        change = result["paired_family_latency_change_percent"]
        interval = result["paired_family_latency_change_mean_ci95_percent"]
        print(f"{family:12s} median={change['median']:+.2f}% mean={change['mean']:+.2f}% "
              f"95% mean CI=[{interval[0]:+.2f}%, {interval[1]:+.2f}%] cases={result['case_count']}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, json.JSONDecodeError) as error:
        print(f"header-only comparison failed: {error}", file=sys.stderr)
        sys.exit(1)
