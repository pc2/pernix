#!/usr/bin/env python3
"""Run one declared PERNIX experiment and preserve raw Google Benchmark JSON."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import pathlib
import platform
import re
import shlex
import shutil
import subprocess
import sys
import uuid


ROOT = pathlib.Path(__file__).resolve().parents[2]
VALID_BOUNDARIES = {
    "cpu_host_resident", "gpu_device_resident", "transfer_only",
    "gpu_host_to_host", "cold_start", "warm_reusable",
}
UNIT_SECONDS = {"ns": 1e-9, "us": 1e-6, "ms": 1e-3, "s": 1.0}


def canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_config(path: pathlib.Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(config, dict), "experiment config must be a JSON object")
    required = {"schema_version", "experiment_id", "benchmark_executable", "benchmark_filter",
                "pernix_options", "google_benchmark", "timing_boundary"}
    require(required <= config.keys(), f"missing required config fields: {sorted(required - config.keys())}")
    require(config["schema_version"] == 1, "unsupported experiment schema_version")
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", config["experiment_id"]) is not None,
            "experiment_id contains unsupported characters")
    require(config["timing_boundary"] in VALID_BOUNDARIES, "invalid timing_boundary")
    require(isinstance(config["benchmark_filter"], str) and config["benchmark_filter"], "benchmark_filter must be nonempty")
    require(isinstance(config["pernix_options"], dict), "pernix_options must be an object")
    google = config["google_benchmark"]
    require(isinstance(google, dict), "google_benchmark must be an object")
    require("min_time" in google and "repetitions" in google,
            "google_benchmark requires min_time and repetitions")
    require(isinstance(google.get("repetitions"), int) and google["repetitions"] >= 1, "repetitions must be positive")
    if "min_time" in google:
        match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)(ns|us|ms|s)", google["min_time"]
                             if isinstance(google["min_time"], str) else "")
        require(match is not None and float(match.group(1)) > 0, "invalid google_benchmark.min_time")
    if "min_warmup_time" in google:
        value = google["min_warmup_time"]
        require(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0,
                "google_benchmark.min_warmup_time must be positive seconds")
    for field in ("required_case_patterns", "forbidden_case_patterns"):
        require(all(isinstance(item, str) for item in config.get(field, [])), f"{field} must contain strings")
        for item in config.get(field, []):
            re.compile(item)
    require(isinstance(config.get("environment", {}), dict), "environment must be an object")
    require(all(isinstance(k, str) and isinstance(v, str) for k, v in config.get("environment", {}).items()),
            "environment keys and values must be strings")
    return config


def resolve_executable(config: dict, override: str | None) -> pathlib.Path:
    path = pathlib.Path(override or config["benchmark_executable"])
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve()
    require(path.is_file() and os.access(path, os.X_OK), f"benchmark executable is missing or not executable: {path}")
    return path


def option_args(options: dict) -> list[str]:
    args = []
    for name, value in options.items():
        require(re.fullmatch(r"[a-z][a-z0-9-]*", name) is not None, f"invalid PERNIX option name: {name}")
        if isinstance(value, bool):
            rendered = "true" if value else "false"
        elif isinstance(value, list):
            require(value and all(isinstance(item, (str, int, float)) and not isinstance(item, bool) for item in value),
                    f"PERNIX option {name} has an invalid list")
            rendered = ",".join(str(item) for item in value)
        else:
            require(isinstance(value, (str, int, float)) and not isinstance(value, bool),
                    f"PERNIX option {name} has an invalid value")
            rendered = str(value)
        args.append(f"--pernix-{name}={rendered}")
    return args


def command_for(executable: pathlib.Path, config: dict, raw_path: pathlib.Path) -> list[str]:
    google = config["google_benchmark"]
    args = [str(executable), *option_args(config["pernix_options"]),
            f"--benchmark_filter={config['benchmark_filter']}",
            f"--benchmark_min_time={google['min_time']}",
            f"--benchmark_repetitions={google['repetitions']}",
            f"--benchmark_out={raw_path}", "--benchmark_out_format=json",
            "--benchmark_report_aggregates_only=true" if google.get("aggregate_only", False)
            else "--benchmark_report_aggregates_only=false"]
    if "min_warmup_time" in google:
        args.append(f"--benchmark_min_warmup_time={google['min_warmup_time']}")
    return args


def run_capture(command: list[str], env: dict[str, str], timeout: float = 30.0) -> str:
    try:
        result = subprocess.run(command, check=False, capture_output=True, text=True, env=env, timeout=timeout)
        return result.stdout.strip() if result.returncode == 0 else "unavailable"
    except (OSError, subprocess.TimeoutExpired):
        return "unavailable"


def source_metadata() -> dict:
    revision = run_capture(["git", "-C", str(ROOT), "rev-parse", "HEAD"], os.environ.copy())
    status = run_capture(["git", "-C", str(ROOT), "status", "--porcelain"], os.environ.copy())
    return {"revision": revision, "working_tree_dirty": "unavailable" if status == "unavailable" else bool(status)}


def hardware_metadata(env: dict[str, str]) -> dict:
    host = {
        "hostname": platform.node() or "unavailable",
        "os": platform.platform() or "unavailable",
        "kernel": platform.release() or "unavailable",
        "architecture": platform.machine() or "unavailable",
        "cpu_model": "unavailable",
        "logical_cpus": os.cpu_count() or "unavailable",
        "affinity_cpu_ids": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else "unavailable",
        "memory_capacity_bytes": "unavailable",
        "memory_available_bytes": "unavailable",
        "cgroup_memory_limit_bytes": "unavailable",
        "cache_configuration": "unavailable",
        "numa_nodes": "unavailable",
        "cpu_isa_features": "unavailable",
    }
    if pathlib.Path("/proc/cpuinfo").exists():
        for line in pathlib.Path("/proc/cpuinfo").read_text(errors="replace").splitlines():
            if line.startswith(("model name\t:", "Hardware\t:")):
                host["cpu_model"] = line.split(":", 1)[1].strip()
                break
    if pathlib.Path("/proc/meminfo").exists():
        meminfo = pathlib.Path("/proc/meminfo").read_text()
        total_match = re.search(r"^MemTotal:\s+(\d+) kB", meminfo, re.M)
        available_match = re.search(r"^MemAvailable:\s+(\d+) kB", meminfo, re.M)
        if total_match:
            host["memory_capacity_bytes"] = int(total_match.group(1)) * 1024
        if available_match:
            host["memory_available_bytes"] = int(available_match.group(1)) * 1024
    cgroup_limits = (pathlib.Path("/sys/fs/cgroup/memory.max"), pathlib.Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"))
    for candidate in cgroup_limits:
        try:
            value = candidate.read_text().strip()
            if value != "max" and value.isdigit():
                limit = int(value)
                capacity = host["memory_capacity_bytes"]
                if limit < (1 << 60) and (not isinstance(capacity, int) or limit <= capacity * 2):
                    host["cgroup_memory_limit_bytes"] = limit
                    break
        except OSError:
            continue
    cpu_info_text = pathlib.Path("/proc/cpuinfo").read_text(errors="replace") if pathlib.Path("/proc/cpuinfo").exists() else ""
    feature_match = re.search(r"^(?:flags|Features)\s*:\s*(.+)$", cpu_info_text, re.M)
    if feature_match:
        host["cpu_isa_features"] = sorted(feature_match.group(1).split())
    allowed = host["affinity_cpu_ids"]
    first_cpu = allowed[0] if isinstance(allowed, list) and allowed else 0
    host["cache_configuration"] = sorted(str(p) + ":" + p.joinpath("size").read_text().strip()
                                         for p in pathlib.Path(f"/sys/devices/system/cpu/cpu{first_cpu}/cache").glob("index*")
                                         if p.joinpath("size").exists()) or "unavailable"
    nodes = sorted(p.name for p in pathlib.Path("/sys/devices/system/node").glob("node[0-9]*"))
    host["numa_nodes"] = nodes or "unavailable"
    gpu_query = "index,name,compute_cap,memory.total,driver_version,pci.bus_id,clocks.current.memory,clocks.current.graphics,temperature.gpu"
    gpu_output = run_capture(["nvidia-smi", f"--query-gpu={gpu_query}", "--format=csv,noheader,nounits"], env)
    gpu_devices = [] if gpu_output == "unavailable" else [line.strip() for line in gpu_output.splitlines() if line.strip()]
    pcie_query = "index,pcie.link.gen.current,pcie.link.width.current"
    pcie_output = run_capture(["nvidia-smi", f"--query-gpu={pcie_query}", "--format=csv,noheader,nounits"], env)
    pcie_links = [] if pcie_output == "unavailable" else [line.strip() for line in pcie_output.splitlines() if line.strip()]
    toolchain = {}
    for tool, args in (("compiler", ["c++", "--version"]), ("meson", ["meson", "--version"]),
                       ("ninja", ["ninja", "--version"]), ("nvcc", ["nvcc", "--version"])):
        output = run_capture(args, env, timeout=10.0)
        toolchain[tool] = output.splitlines()[0] if output != "unavailable" and output.splitlines() else "unavailable"
    slurm_names = ("SLURM_JOB_ID", "SLURM_JOB_PARTITION", "SLURM_JOB_ACCOUNT", "SLURM_JOB_NODELIST",
                   "SLURM_CPUS_PER_TASK", "SLURM_GPUS_ON_NODE", "SLURMD_NODENAME")
    slurm = {name: env.get(name, "unavailable") for name in slurm_names}
    openmp = {name: env.get(name, "unavailable") for name in
              ("OMP_NUM_THREADS", "OMP_DYNAMIC", "OMP_PLACES", "OMP_PROC_BIND", "OMP_MAX_ACTIVE_LEVELS")}
    return {"host": host, "gpu_devices": gpu_devices or "unavailable", "gpu_pcie_links": pcie_links or "unavailable",
            "toolchain": toolchain,
            "slurm": slurm, "openmp_environment": openmp,
            "container_image": env.get("PERNIX_CONTAINER_IMAGE", "unavailable")}


def measurement_identity(row: dict) -> tuple:
    return (row.get("name"), row.get("run_type", "iteration"), row.get("repetition_index"), row.get("report_label"))


def validate_benchmark_json(result: object, config: dict) -> dict:
    require(isinstance(result, dict), "Google Benchmark output must be an object")
    require(isinstance(result.get("context"), dict), "Google Benchmark output is missing context")
    rows = result.get("benchmarks")
    require(isinstance(rows, list) and rows, "Google Benchmark output contains no benchmark rows")
    seen: set[tuple] = set()
    names: list[str] = []
    raw_count = 0
    for row in rows:
        require(isinstance(row, dict), "benchmark row is not an object")
        require(isinstance(row.get("name"), str) and row["name"], "benchmark row has no name")
        identity = measurement_identity(row)
        require(identity not in seen, f"duplicate benchmark identity: {identity}")
        seen.add(identity)
        names.append(row["name"])
        require(not row.get("error_occurred", False) and "error_message" not in row and "skip_message" not in row,
                f"benchmark was skipped or failed: {row['name']}")
        if row.get("run_type", "iteration") == "aggregate":
            continue
        raw_count += 1
        value = row.get("real_time")
        unit = row.get("time_unit")
        require(isinstance(value, (int, float)) and math.isfinite(value) and value > 0,
                f"invalid real_time in {row['name']}")
        require(unit in UNIT_SECONDS, f"unsupported or missing time unit in {row['name']}: {unit}")
        require(isinstance(row.get("iterations"), int) and row["iterations"] > 0,
                f"invalid iteration count in {row['name']}")
    require(raw_count > 0, "Google Benchmark output has no individual timing records")
    actual_names = [name for row, name in zip(rows, names) if row.get("run_type", "iteration") != "aggregate"]
    boundary_prefixes = {
        "cpu_host_resident": ("cpu/",),
        "gpu_device_resident": ("cuda/device-only/",),
        "transfer_only": ("cuda/transfer/", "cuda/staging/"),
        "gpu_host_to_host": ("cuda/end-to-end/",),
        "cold_start": ("cuda/allocation/", "cuda/end-to-end/"),
        "warm_reusable": ("cuda/end-to-end/",),
    }
    prefixes = boundary_prefixes[config["timing_boundary"]]
    require(all(name.startswith(prefixes) for name in actual_names),
            f"benchmark cases do not match timing boundary {config['timing_boundary']}")
    if config.get("timing_boundary") == "cold_start":
        require(all("/cold/" in name for name in actual_names), "cold_start cases must identify cold resource construction")
    if config.get("timing_boundary") == "warm_reusable":
        require(all("/warm/reusable/" in name for name in actual_names),
                "warm_reusable cases must identify reused resources")
    context = result["context"]
    for key, expected in config.get("expected_context", {}).items():
        require(str(context.get(key, "unavailable")) == str(expected), f"actual context mismatch for {key}")
    for pattern in config.get("required_case_patterns", []):
        require(any(re.search(pattern, name) for name in names), f"required benchmark case was not registered: {pattern}")
    for pattern in config.get("forbidden_case_patterns", []):
        require(not any(re.search(pattern, name) for name in names), f"forbidden benchmark case was registered: {pattern}")
    required_context = {"git_commit", "git_dirty", "build_type", "compiler", "compiler_version", "compiler_flags",
                        "meson_version", "compiled_backends", "target_architecture", "operating_system", "kernel_version",
                        "cpu_architecture", "cpu_model", "process_affinity", "dataset_seed", "dataset_distribution",
                        "dataset_generator", "rounding_mode", "benchmark_suite", "experiment_timestamp_utc"}
    missing_context = sorted(key for key in required_context if key not in context)
    require(not missing_context, f"Google Benchmark context is missing required metadata: {missing_context}")
    if config.get("comparison"):
        compare = config["comparison"]
        require(all(compare.get(key) for key in ("group", "key", "role")),
                "comparison requires explicit group, key, and role")
        require(compare["role"] in ("baseline", "candidate"), "comparison role must be baseline or candidate")
        require(len(set(actual_names)) == 1,
                "a comparison experiment must select exactly one benchmark identity; use one config per case")
        compatibility = compare.get("compatibility", {})
        required_compatibility = {"operation", "bits", "block_bytes", "value_type", "sign_mode", "dataset", "seed",
                                  "rounding", "workload_bytes"}
        require(required_compatibility <= compatibility.keys(),
                f"comparison is missing compatibility fields: {sorted(required_compatibility - compatibility.keys())}")
    if any(name.startswith("cuda/") for name in names):
        cuda_context = {"cuda_device", "cuda_device_ordinal", "cuda_compute_capability", "cuda_driver_version",
                        "cuda_runtime_version", "cuda_total_memory"}
        missing_cuda = sorted(key for key in cuda_context if key not in context)
        require(not missing_cuda, f"CUDA benchmark context is missing required metadata: {missing_cuda}")
    return {"valid": True, "benchmark_count": len(rows), "raw_measurement_count": raw_count,
            "timing_units": sorted({row.get("time_unit") for row in rows if row.get("run_type", "iteration") != "aggregate"})}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=pathlib.Path)
    parser.add_argument("--exe", help="override benchmark_executable from the config")
    parser.add_argument("--output-dir", type=pathlib.Path)
    parser.add_argument("--run-id", help="optional unique run identifier")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config.resolve())
        executable = resolve_executable(config, args.exe)
        run_id = args.run_id or dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
        require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_id) is not None,
                "run_id contains unsupported characters")
        default_root = pathlib.Path.home() / ".cache/pernix/experiments"
        root = args.output_dir or pathlib.Path(config.get("output_directory", default_root)).expanduser()
        root = root.resolve()
        try:
            root.relative_to(ROOT)
        except ValueError:
            pass
        else:
            raise ValueError("results must be written outside the repository checkout")
        result_dir = root / config["experiment_id"] / run_id
        result_dir.mkdir(parents=True, exist_ok=False)
        raw_path = result_dir / "google-benchmark-raw.json"
        command = command_for(executable, config, raw_path)
        env = os.environ.copy()
        env.update(config.get("environment", {}))
        started = dt.datetime.now(dt.timezone.utc)
        process = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, check=False)
        (result_dir / "stdout.log").write_text(process.stdout, encoding="utf-8")
        (result_dir / "stderr.log").write_text(process.stderr, encoding="utf-8")
        require(process.returncode == 0, f"benchmark process exited with status {process.returncode}; see {result_dir / 'stderr.log'}")
        raw = json.loads(raw_path.read_text(encoding="utf-8"))
        validation = validate_benchmark_json(raw, config)
        source = source_metadata()
        machine = hardware_metadata(env)
        context = raw.get("context", {})
        result = {
            "schema_version": "pernix.benchmark-results/v1",
            "experiment": {"id": config["experiment_id"], "run_id": run_id,
                           "configuration": config,
                           "configuration_sha256": hashlib.sha256(canonical_json(config)).hexdigest(),
                           "command": command, "command_shell_display": shlex.join(command),
                           "started_utc": started.isoformat().replace("+00:00", "Z"),
                           "completed_utc": dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")},
            "environment": {"timestamp_utc": started.isoformat().replace("+00:00", "Z"), "source": source,
                           "host": machine["host"], "gpu_devices": machine["gpu_devices"],
                           "gpu_pcie_links": machine["gpu_pcie_links"],
                           "build": {"toolchain": machine["toolchain"], "benchmark_context": context},
                           "slurm": machine["slurm"], "openmp_environment": machine["openmp_environment"],
                           "container_image": machine["container_image"]},
            "benchmark_context": context,
            "benchmark_results": raw,
            "validation": validation,
        }
        (result_dir / "results-v1.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (result_dir / "experiment-config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(result_dir)
        return 0
    except (OSError, ValueError, json.JSONDecodeError, subprocess.SubprocessError) as error:
        print(f"experiment failed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
