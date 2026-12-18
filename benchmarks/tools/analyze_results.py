#!/usr/bin/env python3
"""Summarize PERNIX result-v1 files without dropping raw observations or outliers."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import pathlib
import random
import re
import statistics
import sys


UNIT_SECONDS = {"ns": 1e-9, "us": 1e-6, "ms": 1e-3, "s": 1.0}
COMPATIBILITY_FIELDS = {"operation", "bits", "block_bytes", "value_type", "sign_mode", "dataset", "seed",
                        "rounding", "workload_bytes"}


def quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def bootstrap_median_ci(values: list[float], seed: int, samples: int = 4000) -> list[float] | None:
    if len(values) < 5:
        return None
    rng = random.Random(seed)
    medians = [statistics.median(rng.choices(values, k=len(values))) for _ in range(samples)]
    return [quantile(medians, 0.025), quantile(medians, 0.975)]


def load_envelope(path: pathlib.Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("schema_version") != "pernix.benchmark-results/v1" or value.get("validation", {}).get("valid") is not True:
        raise ValueError(f"not a validated results-v1 envelope: {path}")
    raw = value.get("benchmark_results")
    if not isinstance(raw, dict) or not isinstance(raw.get("context"), dict) or not isinstance(raw.get("benchmarks"), list):
        raise ValueError(f"missing Google Benchmark context or rows: {path}")
    experiment = value.get("experiment", {})
    config = experiment.get("configuration", {})
    expected_hash = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    if not experiment.get("id") or not experiment.get("run_id") or experiment.get("configuration_sha256") != expected_hash:
        raise ValueError(f"experiment identity or configuration digest is invalid: {path}")
    required = {"git_commit", "git_dirty", "build_type", "compiler", "compiler_version", "compiler_flags",
                "meson_version", "compiled_backends", "target_architecture", "operating_system", "kernel_version",
                "cpu_architecture", "cpu_model", "process_affinity", "dataset_seed", "dataset_distribution",
                "dataset_generator", "rounding_mode", "benchmark_suite", "experiment_timestamp_utc"}
    if not required <= raw["context"].keys():
        raise ValueError(f"Google Benchmark metadata is incomplete: {path}")
    seen = set()
    count = 0
    for row in raw["benchmarks"]:
        if not isinstance(row, dict) or not isinstance(row.get("name"), str):
            raise ValueError(f"invalid benchmark row: {path}")
        identity = (row["name"], row.get("run_type", "iteration"), row.get("repetition_index"), row.get("report_label"))
        if identity in seen:
            raise ValueError(f"duplicate benchmark identity {identity}: {path}")
        seen.add(identity)
        if row.get("error_occurred") or "error_message" in row or "skip_message" in row:
            raise ValueError(f"failed or skipped benchmark {row['name']}: {path}")
        if row.get("run_type", "iteration") == "aggregate":
            continue
        count += 1
        if (row.get("time_unit") not in UNIT_SECONDS or not isinstance(row.get("real_time"), (int, float)) or
                not math.isfinite(row["real_time"]) or row["real_time"] <= 0 or
                not isinstance(row.get("iterations"), int) or row["iterations"] <= 0):
            raise ValueError(f"invalid timing record {row['name']}: {path}")
    if count == 0 or value["validation"].get("raw_measurement_count") != count:
        raise ValueError(f"measurement count does not match preserved raw rows: {path}")
    if not {"timestamp_utc", "source", "host", "gpu_devices", "build", "slurm", "openmp_environment",
            "container_image"} <= value.get("environment", {}).keys():
        raise ValueError(f"environment metadata is incomplete: {path}")
    if config.get("timing_boundary") not in {
        "cpu_host_resident", "gpu_device_resident", "transfer_only", "gpu_host_to_host", "cold_start", "warm_reusable"
    }:
        raise ValueError(f"experiment has an invalid timing boundary: {path}")
    return value


def raw_records(envelopes: list[dict]) -> list[dict]:
    result = []
    for envelope in envelopes:
        config = envelope["experiment"]["configuration"]
        for row in envelope["benchmark_results"].get("benchmarks", []):
            if row.get("run_type", "iteration") == "aggregate":
                continue
            seconds = float(row["real_time"]) * UNIT_SECONDS[row["time_unit"]]
            counters = row.get("counters", {})
            values = counters.get("values_per_iteration")
            uncompressed = counters.get("uncompressed_bytes_per_iteration", counters.get("logical_bytes_per_iteration"))
            compressed = counters.get("compressed_bytes_per_iteration")
            record = {
                "experiment_id": envelope["experiment"]["id"],
                "source_revision": envelope["environment"]["source"].get("revision", "unavailable"),
                "name": row["name"],
                "timing_boundary": config["timing_boundary"],
                "seconds": seconds,
                "values_per_second": (float(values) / seconds) if values is not None else None,
                "uncompressed_GiB_per_second": (float(uncompressed) / seconds / 1073741824.0) if uncompressed is not None else None,
                "compressed_GiB_per_second": (float(compressed) / seconds / 1073741824.0) if compressed is not None else None,
                "cycles_per_value": (float(counters["cycles"]) / float(values)) if "cycles" in counters and values else None,
                "compression_ratio": counters.get("actual_compression_ratio", counters.get("compression_ratio")),
                "repetition_index": row.get("repetition_index"),
                "outlier_flag": False,
                "_config": config,
            }
            result.append(record)
    return result


def compatibility_signature(config: dict) -> str:
    compare = config.get("comparison", {})
    compatibility = compare.get("compatibility", {})
    payload = json.dumps({"timing_boundary": config.get("timing_boundary"), "compatibility": compatibility},
                         sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def summarize(envelopes: list[dict], cv_warning: float = 0.05) -> dict:
    experiment_ids = [(envelope["experiment"]["id"], envelope["experiment"]["run_id"]) for envelope in envelopes]
    if len(experiment_ids) != len(set(experiment_ids)):
        raise ValueError("duplicate experiment id/run_id pair in input results")
    records = raw_records(envelopes)
    buckets: dict[tuple, list[dict]] = {}
    for row in records:
        config = row["_config"]
        key = (row["experiment_id"], row["source_revision"], row["name"], row["timing_boundary"],
               compatibility_signature(config))
        buckets.setdefault(key, []).append(row)

    summaries = []
    for key, rows in sorted(buckets.items()):
        times = [row["seconds"] for row in rows]
        mean = statistics.fmean(times)
        median = statistics.median(times)
        stdev = statistics.stdev(times) if len(times) > 1 else None
        q1, q3 = quantile(times, 0.25), quantile(times, 0.75)
        iqr = q3 - q1
        low_fence, high_fence = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        for row in rows:
            row["outlier_flag"] = row["seconds"] < low_fence or row["seconds"] > high_fence
        cv = stdev / mean if stdev is not None and mean else None
        config = rows[0]["_config"]
        stable_key = "|".join(map(str, key)).encode()
        ci = bootstrap_median_ci(times, int.from_bytes(hashlib.sha256(stable_key).digest()[:8], "big"))
        def median_field(name: str):
            values = [float(row[name]) for row in rows if row[name] is not None]
            return statistics.median(values) if values else None
        summaries.append({
            "experiment_id": key[0], "source_revision": key[1], "name": key[2], "timing_boundary": key[3],
            "n": len(times), "mean_seconds": mean, "stdev_seconds": stdev, "median_seconds": median,
            "q1_seconds": q1, "q3_seconds": q3, "iqr_seconds": iqr, "median_ci95_low_seconds": ci[0] if ci else None,
            "median_ci95_high_seconds": ci[1] if ci else None, "coefficient_of_variation": cv,
            "unstable": cv is not None and cv > cv_warning, "outlier_count": sum(row["outlier_flag"] for row in rows),
            "values_per_second": median_field("values_per_second"),
            "uncompressed_GiB_per_second": median_field("uncompressed_GiB_per_second"),
            "compressed_GiB_per_second": median_field("compressed_GiB_per_second"),
            "cycles_per_value": median_field("cycles_per_value"), "compression_ratio": median_field("compression_ratio"),
            "comparison": config.get("comparison"), "scaling": config.get("scaling"),
            "compatibility_signature": compatibility_signature(config),
        })

    # Speedups require an explicit shared key, equal timing boundary and equal compatibility declaration.
    comparison_groups: dict[tuple, dict[str, dict]] = {}
    for summary in summaries:
        comparison = summary.get("comparison") or {}
        compatibility = comparison.get("compatibility", {})
        if (comparison.get("group") and comparison.get("key") and
                COMPATIBILITY_FIELDS <= compatibility.keys() and
                comparison.get("role") in ("baseline", "candidate")):
            group_key = (comparison["group"], comparison["key"], summary["timing_boundary"],
                         summary["compatibility_signature"])
            comparison_groups.setdefault(group_key, {})[comparison["role"]] = summary
    for paired in comparison_groups.values():
        if "baseline" in paired and "candidate" in paired:
            baseline, candidate = paired["baseline"], paired["candidate"]
            baseline_time = baseline["median_seconds"]
            if baseline_time > 0:
                candidate["speedup_vs_compatible_baseline"] = baseline_time / candidate["median_seconds"]

    scaling_groups: dict[tuple, dict[int, dict]] = {}
    for summary in summaries:
        scaling = summary.get("scaling") or {}
        if scaling.get("group") and isinstance(scaling.get("workers"), int):
            canonical_name = re.sub(r"/openmp/threads:[0-9]+", "/openmp/threads:N", summary["name"])
            canonical_name = canonical_name.replace("/sequential/", "/policy/").replace("/openmp/threads:N", "/policy/")
            scaling_groups.setdefault((scaling["group"], canonical_name, summary["compatibility_signature"]), {})[
                scaling["workers"]] = summary
    for per_group in scaling_groups.values():
        one = per_group.get(1)
        if one:
            for workers, row in per_group.items():
                if workers > 0 and row["median_seconds"] > 0:
                    speedup = one["median_seconds"] / row["median_seconds"]
                    row["parallel_speedup"] = speedup
                    row["parallel_efficiency"] = speedup / workers

    # Preserve all raw timings, including observations flagged as outliers.
    public_records = [{key: value for key, value in row.items() if not key.startswith("_")} for row in records]
    return {"schema_version": "pernix.analysis/v1", "cv_warning_threshold": cv_warning,
            "raw_measurements": public_records, "summaries": summaries}


def write_csv(summary: dict, path: pathlib.Path) -> None:
    rows = summary["summaries"]
    fields = ["experiment_id", "source_revision", "name", "timing_boundary", "n", "mean_seconds", "stdev_seconds",
              "median_seconds", "q1_seconds", "q3_seconds", "iqr_seconds", "median_ci95_low_seconds",
              "median_ci95_high_seconds", "coefficient_of_variation", "unstable", "outlier_count", "values_per_second",
              "uncompressed_GiB_per_second", "compressed_GiB_per_second", "cycles_per_value", "compression_ratio",
              "speedup_vs_compatible_baseline", "parallel_speedup", "parallel_efficiency"]
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=pathlib.Path)
    parser.add_argument("--json", type=pathlib.Path, required=True)
    parser.add_argument("--csv", type=pathlib.Path)
    parser.add_argument("--cv-warning", type=float, default=0.05)
    args = parser.parse_args(argv)
    try:
        if not math.isfinite(args.cv_warning) or args.cv_warning < 0:
            raise ValueError("--cv-warning must be finite and nonnegative")
        result = summarize([load_envelope(path) for path in args.results], args.cv_warning)
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if args.csv:
            args.csv.parent.mkdir(parents=True, exist_ok=True)
            write_csv(result, args.csv)
        print(f"measurements={len(result['raw_measurements'])} groups={len(result['summaries'])}")
        return 0
    except (OSError, ValueError, json.JSONDecodeError, KeyError) as error:
        print(f"analysis failed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
