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


def load():
    spec = importlib.util.spec_from_file_location("bench_detector", ROOT / "scripts" / "pi" / "bench_detector.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class BenchDetectorTests(unittest.TestCase):
    def setUp(self):
        self.bench = load()

    def run_main(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            result = self.bench.main(["--frames", "60", *args])
        return result, out.getvalue()

    def test_reports_the_whole_detector_and_its_parts(self):
        result, text = self.run_main()
        for key in ("analyze_frame", "convert_resize_blur", "occupancy_tracker"):
            for stat in ("mean_ms", "median_ms", "p95_ms", "max_ms"):
                self.assertGreater(result[key][stat], 0, (key, stat))
        self.assertIn("whole detector", text)
        self.assertIn("occupancy tracker", text)

    def test_the_budget_decides_pass_or_fail(self):
        passing, text = self.run_main("--budget-ms", "10000")
        self.assertTrue(passing["within_budget"])
        self.assertIn("PASS", text)
        failing, text = self.run_main("--budget-ms", "0.0001")
        self.assertFalse(failing["within_budget"])
        self.assertIn("FAIL", text)

    def test_json_output_is_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "bench.json"
            self.run_main("--json", str(target))
            saved = json.loads(target.read_text())
        self.assertIn("analyze_frame", saved)
        self.assertEqual(saved["budget_ms"], 37.0)

    def test_the_synthetic_scene_exercises_every_occupancy_state(self):
        from utils.presence import PresenceTracker
        from utils.video_pipeline import VideoSession
        tracker, seen, t = PresenceTracker(), [], 0.0
        for frame in self.bench.synthetic_frames(120):
            result = tracker.update(VideoSession._small_grayscale(frame), t)
            if result["event"]:
                seen.append(result["event"])
            t += 0.5
        self.assertTrue({"entered", "stationary", "left"} <= set(seen), seen)

    def test_live_mode_uses_the_camera_factory(self):
        bench = self.bench

        class Cam:
            name = "fake"
            closed = False

            def capture(self):
                return bench.room(None)

            def close(self):
                self.closed = True

        cam = Cam()
        import utils.cameras as cameras
        with patch.object(cameras, "make_camera", return_value=cam):
            result, text = self.run_main("--camera")
        self.assertIn("live (fake)", result["source"])
        self.assertTrue(cam.closed)


if __name__ == "__main__":
    unittest.main()
