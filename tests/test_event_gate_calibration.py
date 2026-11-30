import argparse
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scripts.calibrate_event_gate import (
    calibrate,
    load_manifest,
    match_inferences,
    parse_thresholds,
)


class EventGateCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        Image.new("RGB", (32, 32), (0, 0, 0)).save(self.root / "empty.png")
        Image.new("RGB", (32, 32), (16, 16, 16)).save(
            self.root / "changed.png"
        )
        Image.new("RGB", (32, 32), (0, 0, 0)).save(
            self.root / "holdout-start.png"
        )
        Image.new("RGB", (32, 32), (0, 0, 0)).save(
            self.root / "holdout-end.png"
        )

    def write_manifest(self, filename, events, frames=None, video_id=None):
        payload = {
            "event_timestamp_tolerance_seconds": 0.25,
            "videos": [{
                "id": video_id or filename,
                "frames": frames or [
                    {"image": "empty.png", "timestamp_seconds": 0.0},
                    {"image": "changed.png", "timestamp_seconds": 0.5},
                ],
                "event_timestamps_seconds": events,
            }],
        }
        path = self.root / filename
        path.write_text(json.dumps(payload), encoding="utf-8")
        return load_manifest(path)

    def test_sweep_uses_production_gate_and_selects_recall_constrained_value(self):
        calibration = self.write_manifest("calibration.json", [0.5])
        holdout = self.write_manifest(
            "holdout.json",
            [],
            frames=[
                {"image": "holdout-start.png", "timestamp_seconds": 0.0},
                {"image": "holdout-end.png", "timestamp_seconds": 0.5},
            ],
        )
        report = calibrate(
            calibration,
            thresholds=(0.65, 1.25),
            min_event_recall=1.0,
            test_manifest=holdout,
        )

        self.assertEqual(report["recommended_threshold"], 0.65)
        self.assertEqual(report["recommendation_status"], "selected")
        self.assertEqual(
            report["threshold_sweep"][0]["totals"]["event_recall"],
            1.0,
        )
        self.assertEqual(
            report["threshold_sweep"][1]["totals"]["event_recall"],
            0.0,
        )
        self.assertEqual(
            report["held_out_test"]["recommended_threshold"],
            0.65,
        )
        self.assertEqual(
            report["held_out_test"]["recommended"]["totals"]["annotated_events"],
            0,
        )
        self.assertEqual(
            report["held_out_test"]["default_threshold"],
            1.0,
        )
        self.assertIn("No VLM is loaded", report["method"])

    def test_calibration_rejects_reused_holdout_video_id(self):
        calibration = self.write_manifest(
            "calibration.json", [0.5], video_id="same-video"
        )
        holdout = self.write_manifest(
            "holdout.json",
            [0.5],
            frames=[
                {"image": "holdout-start.png", "timestamp_seconds": 0.0},
                {"image": "holdout-end.png", "timestamp_seconds": 0.5},
            ],
            video_id="same-video",
        )

        with self.assertRaisesRegex(ValueError, "share explicit video IDs"):
            calibrate(calibration, thresholds=(0.65,), test_manifest=holdout)

    def test_calibration_rejects_reused_holdout_frame_paths(self):
        calibration = self.write_manifest("calibration.json", [0.5])
        holdout = self.write_manifest(
            "holdout.json",
            [0.5],
            video_id="different-video",
        )

        with self.assertRaisesRegex(ValueError, "reuse frame image paths"):
            calibrate(calibration, thresholds=(0.65,), test_manifest=holdout)

    def test_inference_matching_is_one_to_one(self):
        scores = match_inferences(
            inference_timestamps=[0.9, 1.0, 2.0],
            event_timestamps=[1.0, 2.0],
            tolerance=0.2,
        )

        self.assertEqual(scores["matched_events"], 2)
        self.assertEqual(scores["missed_events"], 0)
        self.assertEqual(scores["false_positive_inferences"], 1)

    def test_manifest_requires_exhaustive_event_annotation_list(self):
        path = self.root / "invalid.json"
        path.write_text(json.dumps({
            "videos": [{
                "frames": [{"image": "empty.png", "timestamp_seconds": 0}],
            }],
        }), encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "exhaustive"):
            load_manifest(path)

    def test_threshold_parser_rejects_out_of_range_values(self):
        with self.assertRaises(argparse.ArgumentTypeError):
            parse_thresholds("0.5,1.0")


if __name__ == "__main__":
    unittest.main()
