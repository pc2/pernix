import importlib.util
import pathlib
import tempfile
import unittest

TOOLS = pathlib.Path(__file__).resolve().parents[1] / "tools"


def load(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner = load("run_experiment")
analysis = load("analyze_results")
plotter = load("plot_results")


class ReproducibilityTests(unittest.TestCase):
    def setUp(self):
        self.config = {
            "schema_version": 1,
            "experiment_id": "test-run",
            "benchmark_executable": "unused",
            "benchmark_filter": "test/.*",
            "timing_boundary": "cpu_host_resident",
            "pernix_options": {"bits": [12, 24], "seed": "12"},
            "google_benchmark": {"min_time": "1ms", "repetitions": 2},
        }

    def benchmark_json(self):
        return {"context": {key: "available" for key in (
            "git_commit", "git_dirty", "build_type", "compiler", "compiler_version", "compiler_flags",
            "meson_version", "compiled_backends", "target_architecture", "operating_system", "kernel_version",
            "cpu_architecture", "cpu_model", "process_affinity", "dataset_seed", "dataset_distribution",
            "dataset_generator", "rounding_mode", "benchmark_suite", "experiment_timestamp_utc")}, "benchmarks": [
            {"name": "cpu/scalar/bits:12", "run_type": "iteration", "repetition_index": i,
             "real_time": value, "time_unit": "ns", "iterations": 10}
            for i, value in enumerate((10.0, 11.0, 12.0, 13.0, 1000.0))
        ]}

    def test_config_argument_rendering_is_deterministic(self):
        self.assertEqual(runner.option_args(self.config["pernix_options"]),
                         ["--pernix-bits=12,24", "--pernix-seed=12"])

    def test_warmup_time_uses_google_benchmark_seconds_format(self):
        config = {**self.config, "google_benchmark": {"min_time": "1ms", "min_warmup_time": 0.25, "repetitions": 1}}
        args = runner.command_for(pathlib.Path("/bin/true"), config, pathlib.Path("/tmp/out.json"))
        self.assertIn("--benchmark_min_warmup_time=0.25", args)
        self.assertNotIn("--benchmark_min_warmup_time=0.25s", args)

    def test_result_validation_rejects_bad_time_and_duplicate_identity(self):
        valid = self.benchmark_json()
        self.assertEqual(runner.validate_benchmark_json(valid, self.config)["raw_measurement_count"], 5)
        bad_time = self.benchmark_json()
        bad_time["benchmarks"][0]["real_time"] = 0
        with self.assertRaises(ValueError):
            runner.validate_benchmark_json(bad_time, self.config)
        duplicate = self.benchmark_json()
        duplicate["benchmarks"].append(dict(duplicate["benchmarks"][0]))
        with self.assertRaises(ValueError):
            runner.validate_benchmark_json(duplicate, self.config)

    def test_summary_retains_outliers_and_marks_them(self):
        rows = self.benchmark_json()["benchmarks"]
        config_bytes = runner.canonical_json(self.config)
        envelope = {
            "schema_version": "pernix.benchmark-results/v1",
            "experiment": {"id": "test-run", "run_id": "one", "configuration": self.config,
                           "configuration_sha256": __import__("hashlib").sha256(config_bytes).hexdigest()},
            "environment": {"timestamp_utc": "now", "source": {"revision": "abc"}, "host": {}, "gpu_devices": "unavailable",
                            "build": {}, "slurm": {}, "openmp_environment": {}, "container_image": "unavailable"},
            "benchmark_results": {"benchmarks": rows},
            "validation": {"valid": True, "benchmark_count": len(rows), "raw_measurement_count": len(rows)},
        }
        envelope["benchmark_results"]["context"] = self.benchmark_json()["context"]
        envelope["experiment"]["configuration"]["timing_boundary"] = "cpu_host_resident"
        envelope["experiment"]["configuration_sha256"] = __import__("hashlib").sha256(
            runner.canonical_json(envelope["experiment"]["configuration"])).hexdigest()
        result = analysis.summarize([envelope])
        self.assertEqual(len(result["raw_measurements"]), 5)
        self.assertEqual(sum(row["outlier_flag"] for row in result["raw_measurements"]), 1)
        self.assertEqual(result["summaries"][0]["n"], 5)
        self.assertAlmostEqual(result["summaries"][0]["median_seconds"], 12e-9)
        with tempfile.TemporaryDirectory() as temp:
            path = pathlib.Path(temp) / "results-v1.json"
            path.write_text(__import__("json").dumps(envelope), encoding="utf-8")
            self.assertEqual(analysis.load_envelope(path)["experiment"]["run_id"], "one")
        with self.assertRaises(ValueError):
            analysis.summarize([envelope, envelope])

    def test_svg_plot_is_reproducible_and_vector(self):
        summary = {"summaries": [{"experiment_id": "one", "name": "cpu/scalar/compress", "median_seconds": 1.0,
                                  "median_ci95_low_seconds": 0.8, "median_ci95_high_seconds": 1.2}]}
        with tempfile.TemporaryDirectory() as temp:
            output = pathlib.Path(temp) / "plot.svg"
            plotter.render(summary, output)
            text = output.read_text(encoding="utf-8")
            self.assertIn("<svg", text)
            self.assertIn("cpu/scalar/compress", text)

    def test_speedup_requires_explicit_compatible_baseline_and_candidate(self):
        compatibility = {"operation": "compress", "bits": 12, "block_bytes": 64, "value_type": "f32",
                         "sign_mode": "n/a", "dataset": "uniform", "seed": "12", "rounding": "nearest-even",
                         "workload_bytes": 4096}
        def envelope(experiment, role, name, ns):
            config = {**self.config, "comparison": {"group": "fusion", "key": "case-12-64", "role": role,
                                                      "compatibility": compatibility}}
            import hashlib
            config = {**config, "timing_boundary": "cpu_host_resident"}
            return {"schema_version": "pernix.benchmark-results/v1",
                    "experiment": {"id": experiment, "run_id": experiment, "configuration": config,
                                   "configuration_sha256": hashlib.sha256(runner.canonical_json(config)).hexdigest()},
                    "environment": {"timestamp_utc": "now", "source": {"revision": "abc"}, "host": {},
                                    "gpu_devices": "unavailable", "build": {}, "slurm": {},
                                    "openmp_environment": {}, "container_image": "unavailable"},
                    "benchmark_results": {"context": self.benchmark_json()["context"], "benchmarks": [{"name": name, "run_type": "iteration",
                        "real_time": ns, "time_unit": "ns", "iterations": 10}]},
                    "validation": {"valid": True, "benchmark_count": 1, "raw_measurement_count": 1}}
        result = analysis.summarize([
            envelope("staged", "baseline", "cpu/scalar/pipeline:staged", 20),
            envelope("fused", "candidate", "cpu/scalar/pipeline:fused", 10),
        ])
        candidate = next(row for row in result["summaries"] if row["experiment_id"] == "fused")
        self.assertEqual(candidate["speedup_vs_compatible_baseline"], 2.0)


if __name__ == "__main__":
    unittest.main()
