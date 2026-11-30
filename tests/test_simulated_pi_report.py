import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def load():
    spec = importlib.util.spec_from_file_location("report14", ROOT / "scripts" / "14_simulated_pi_report.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_select(ram_available_mb, cpu_cores, priority):
    if ram_available_mb < 500:
        return {"selected": None, "explanation": "nothing fits"}
    return {"selected": "quantized", "fallback_used": priority == "memory",
            "profile": {"display_name": f"INT8 for {priority}"},
            "explanation": f"RAM {ram_available_mb:.0f} MB"}


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.mod = load()
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def write(self, name, data):
        (self.dir / name).write_text(json.dumps(data))

    def report(self, **kw):
        return self.mod.build_report(self.dir, select_fn=fake_select, today="2026-01-01", **kw)

    def test_fit_verdicts(self):
        self.assertIn("FITS (headroom 100 MB)", self.mod.fit_verdict(774, 874))
        self.assertIn("DOES NOT FIT (needs 126 MB more)", self.mod.fit_verdict(1000, 874))
        self.assertEqual(self.mod.fit_verdict(None, 874), "no measurement")

    def test_report_labels_everything_as_simulated_or_measured_on_pc(self):
        self.write("baseline.json", {"isolated_footprint_mb": 1250, "mean_latency_ms": 5000,
                                     "bleu4": 0.2, "invalid_caption_rate": 0.0})
        text = self.report()
        self.assertIn("simulation, not a hardware measurement", text)
        self.assertIn("MEASURED ON THIS PC", text)
        self.assertIn("No Raspberry Pi hardware was used", text)
        self.assertIn("Latency is NOT reported for the Pi", text)

    def test_memory_fit_uses_isolated_footprint_and_flags_old_values(self):
        self.write("baseline.json", {"isolated_footprint_mb": 1250})
        self.write("quantized_dynamic.json", {"model_footprint_mb": 1845})      # old format
        text = self.report()
        self.assertIn("DOES NOT FIT (needs 376 MB more)", text)               # 1250 - 874
        self.assertIn("OLD measurement, not isolated", text)

    def test_gguf_memory_adds_the_runner_allowance(self):
        self.write("gguf_q8_0.json", {"name": "q8_0", "server_peak_rss_mb": 420,
                                      "mean_latency_ms": 3000, "invalid_caption_rate": 0.05})
        text = self.report(runner_mb=60)
        self.assertIn("480 MB", text)
        self.assertIn("FITS (headroom 394 MB)", text)                          # 874 - 480
        self.assertIn("llama-server peak 420 MB + 60 MB", text)

    def test_gguf_without_server_measurement_is_flagged_not_guessed(self):
        self.write("gguf_q4.json", {"name": "q4", "server_peak_rss_mb": None})
        text = self.report()
        self.assertIn("no measurement", text)
        self.assertIn("server memory was not measured", text)

    def test_selector_is_run_for_every_priority_with_the_simulated_budget(self):
        self.write("baseline.json", {"isolated_footprint_mb": 1250})
        text = self.report(ram_total=1024, os_reserve=150)
        for priority in ("fast", "balanced", "accuracy", "memory", "auto"):
            self.assertIn(f"| {priority} |", text)
        self.assertIn("RAM 874 MB", text)
        self.assertIn("(smallest available; nothing fits comfortably)", text)

    def test_selector_reporting_when_nothing_fits(self):
        text = self.report(ram_total=600, os_reserve=300)
        self.assertIn("| fast | none | nothing fits |", text)

    def test_empty_results_directory_gives_helpful_text(self):
        text = self.report()
        self.assertIn("scripts/12_benchmark_variants.py", text)
        self.assertIn("No measurements found.", text)

    def test_main_writes_the_report_file(self):
        self.write("baseline.json", {"isolated_footprint_mb": 1250})
        out = self.dir / "r.md"
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            self.mod.main(["--results", str(self.dir), "--out", str(out)])
        self.assertTrue(out.exists())
        self.assertIn("Simulated Raspberry Pi 3 evaluation", out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
