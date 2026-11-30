"""Tests for scripts/12_benchmark_variants.py control flow (no torch needed)."""

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def load_script():
    spec = importlib.util.spec_from_file_location(
        "bench12", ROOT / "scripts" / "12_benchmark_variants.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Completed:
    def __init__(self, returncode=0):
        self.returncode = returncode


class BenchmarkScriptTests(unittest.TestCase):
    def setUp(self):
        self.bench = load_script()
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        (self.root / "results").mkdir()
        patcher = patch.object(self.bench, "PROJECT_ROOT", self.root)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self._tmp.cleanup)

    def run_quiet(self, func, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            try:
                func(*args)
            finally:
                self.output = out.getvalue()

    # ---------------------------------------------------------- preflight
    def test_preflight_names_missing_packages_and_how_to_install(self):
        with patch("importlib.util.find_spec",
                   side_effect=lambda n, *a: None if n == "datasets" else object()):
            with self.assertRaises(SystemExit) as caught:
                self.bench.preflight()
        message = str(caught.exception)
        self.assertIn("datasets", message)
        self.assertIn("pip install", message)

    # ------------------------------------------------------------ summary
    def test_summary_flags_stale_old_format_results_instead_of_crashing(self):
        old = {"model": "baseline_smolvlm256m_fp32", "size_mb": 978.6,
               "model_footprint_mb": 1277.0, "mean_latency_ms": 20113.0,
               "bleu4": 0.0488}                    # no isolated_footprint_mb
        (self.root / "results" / "baseline.json").write_text(json.dumps(old))
        self.run_quiet(self.bench.summarize, ["baseline", "quantized"])
        self.assertIn("stale", self.output)
        self.assertIn("(no result)", self.output)

    def test_summary_prints_new_results(self):
        new = {"size_mb": 978.6, "isolated_footprint_mb": 1250.0,
               "mean_latency_ms": 5000.0, "p95_latency_ms": 7000.0,
               "bleu4": 0.2, "invalid_caption_rate": 0.05, "protocol_version": 2}
        (self.root / "results" / "baseline.json").write_text(json.dumps(new))
        self.run_quiet(self.bench.summarize, ["baseline"])
        self.assertIn("1250.0", self.output)
        self.assertNotIn("stale", self.output)

    # ------------------------------------------------------- weights reuse
    def _write_weights(self, scheme):
        spec = self.bench.VARIANTS["quantized"]
        weights = self.root / "results" / spec["weights"]
        weights.write_bytes(b"x")
        if scheme is not None:
            (self.root / "results" / (spec["weights"] + ".meta.json")).write_text(
                json.dumps({"scheme": scheme})
            )
        return spec

    def test_weights_without_marker_are_not_trusted(self):
        spec = self._write_weights(None)        # e.g. built by the old scheme
        self.assertFalse(self.bench.weights_current(spec))

    def test_weights_with_other_scheme_are_not_trusted(self):
        spec = self._write_weights("all-linear-int8")
        self.assertFalse(self.bench.weights_current(spec))

    def test_weights_with_current_scheme_are_trusted(self):
        spec = self._write_weights(self.bench.scheme_for("text"))
        self.assertTrue(self.bench.weights_current(spec))

    # ---------------------------------------------------------- orchestrate
    def commands(self, run_mock):
        return [c.args[0][2:4] for c in run_mock.call_args_list]

    def test_orchestrate_prepares_then_measures_when_weights_missing(self):
        args = self.bench.parse_args(["--variants", "quantized", "--n-samples", "2"])
        with patch.object(self.bench.subprocess, "run", return_value=Completed(0)) as run:
            self.run_quiet(self.bench.orchestrate, args)
        self.assertEqual(self.commands(run),
                         [["--prepare", "quantized"], ["--measure", "quantized"]])

    def test_orchestrate_reuses_current_weights(self):
        self._write_weights(self.bench.scheme_for("text"))
        args = self.bench.parse_args(["--variants", "quantized"])
        with patch.object(self.bench.subprocess, "run", return_value=Completed(0)) as run:
            self.run_quiet(self.bench.orchestrate, args)
        self.assertEqual(self.commands(run), [["--measure", "quantized"]])
        self.assertIn("Reusing current INT8 weights", self.output)

    def test_rebuild_forces_requantization(self):
        self._write_weights(self.bench.scheme_for("text"))
        args = self.bench.parse_args(["--variants", "quantized", "--rebuild"])
        with patch.object(self.bench.subprocess, "run", return_value=Completed(0)) as run:
            self.run_quiet(self.bench.orchestrate, args)
        self.assertEqual(self.commands(run)[0], ["--prepare", "quantized"])

    def test_failure_is_reported_and_exits_nonzero(self):
        args = self.bench.parse_args(["--variants", "baseline"])
        with patch.object(self.bench.subprocess, "run", return_value=Completed(1)):
            with self.assertRaises(SystemExit) as caught:
                self.run_quiet(self.bench.orchestrate, args)
        self.assertEqual(caught.exception.code, 1)
        self.assertIn("FAILED variants", self.output)
        self.assertIn("baseline", self.output)

    def test_failed_prepare_skips_measure(self):
        args = self.bench.parse_args(["--variants", "quantized"])
        with patch.object(self.bench.subprocess, "run", return_value=Completed(1)) as run:
            with self.assertRaises(SystemExit):
                self.run_quiet(self.bench.orchestrate, args)
        self.assertEqual(self.commands(run), [["--prepare", "quantized"]])

    def test_weights_built_for_another_scope_are_not_reused(self):
        spec = self._write_weights(self.bench.scheme_for("text"))
        self.assertTrue(self.bench.weights_current(spec, "text"))
        self.assertFalse(self.bench.weights_current(spec, "text+vision"))

    def test_scope_is_forwarded_to_child_processes(self):
        args = self.bench.parse_args(["--int8-scope", "text+vision"])
        flags = self.bench.passthrough(args)
        self.assertEqual(flags[flags.index("--int8-scope") + 1], "text+vision")

    def test_switching_scope_triggers_requantization(self):
        self._write_weights(self.bench.scheme_for("text"))
        args = self.bench.parse_args(["--variants", "quantized",
                                      "--int8-scope", "text+vision"])
        with patch.object(self.bench.subprocess, "run", return_value=Completed(0)) as run:
            self.run_quiet(self.bench.orchestrate, args)
        self.assertEqual(self.commands(run)[0], ["--prepare", "quantized"])

    def test_rebuild_flag_is_not_forwarded_to_child_processes(self):
        args = self.bench.parse_args(["--rebuild"])
        self.assertNotIn("--rebuild", self.bench.passthrough(args))


if __name__ == "__main__":
    unittest.main()
