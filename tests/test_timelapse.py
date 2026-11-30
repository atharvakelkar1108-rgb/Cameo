import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts" / "pi"))

from utils import timelapse as tl  # noqa: E402
from utils.timelapse import TimelapseError, TimelapseRecorder  # noqa: E402


def frame(square=None, size=(320, 240)):
    image = Image.new("RGB", size, (110, 110, 110))
    if square:
        ImageDraw.Draw(image).rectangle(square, fill=(20, 40, 160))
    return image


class TimelapseRecorderTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name) / "frames"

    def tearDown(self):
        self._tmp.cleanup()

    def test_interval_mode_saves_on_schedule(self):
        rec = TimelapseRecorder(self.dir, mode="interval", interval_s=10,
                                min_free_mb=0)
        saved = [rec.offer(frame(), now=t) for t in (0, 3, 9.9, 10, 15, 21)]
        self.assertEqual([p is not None for p in saved],
                         [True, False, False, True, False, True])
        self.assertEqual(rec.saved, 3)
        self.assertTrue((self.dir / "frame_000001.jpg").exists())
        self.assertTrue((self.dir / "frame_000003.jpg").exists())

    def test_on_change_saves_only_when_scene_changes(self):
        rec = TimelapseRecorder(self.dir, mode="on_change", min_interval_s=1,
                                max_interval_s=100, min_free_mb=0)
        static = frame()
        moved = frame((100, 60, 220, 180))
        self.assertIsNotNone(rec.offer(static, now=0))       # first frame
        self.assertIsNone(rec.offer(static, now=5))           # nothing changed
        self.assertIsNotNone(rec.offer(moved, now=10))        # change
        self.assertIsNone(rec.offer(moved, now=10.5))         # min interval
        self.assertEqual(rec.reasons, {"first_frame": 1, "change": 1})

    def test_on_change_heartbeat_prevents_long_gaps(self):
        rec = TimelapseRecorder(self.dir, mode="on_change", min_interval_s=1,
                                max_interval_s=30, min_free_mb=0)
        rec.offer(frame(), now=0)
        self.assertIsNone(rec.offer(frame(), now=20))
        self.assertIsNotNone(rec.offer(frame(), now=31))
        self.assertEqual(rec.reasons["max_interval"], 1)

    def test_frames_are_downscaled_and_indexed(self):
        rec = TimelapseRecorder(self.dir, max_width=160, min_free_mb=0)
        path = rec.offer(frame(size=(640, 480)), now=0)
        with Image.open(path) as saved:
            self.assertEqual(saved.size, (160, 120))
        with open(self.dir / "index.csv", newline="") as handle:
            rows = list(csv.reader(handle))
        self.assertEqual(rows[0], ["index", "wall_time", "reason", "bytes"])
        self.assertEqual(rows[1][0], "1")

    def test_resumes_numbering_without_overwriting(self):
        first = TimelapseRecorder(self.dir, interval_s=1, min_free_mb=0)
        first.offer(frame(), now=0)
        first.offer(frame(), now=2)
        second = TimelapseRecorder(self.dir, interval_s=1, min_free_mb=0)
        path = second.offer(frame(), now=0)
        self.assertEqual(path.name, "frame_000003.jpg")

    def test_stops_when_disk_is_low(self):
        rec = TimelapseRecorder(self.dir, min_free_mb=10 ** 9)   # impossible
        self.assertIsNone(rec.offer(frame(), now=0))
        self.assertEqual(rec.stopped_reason, "low_disk")
        self.assertFalse(rec.active)

    def test_stops_at_max_frames(self):
        rec = TimelapseRecorder(self.dir, interval_s=1, max_frames=2,
                                min_free_mb=0)
        for t in (0, 2, 4, 6):
            rec.offer(frame(), now=t)
        self.assertEqual(rec.saved, 2)
        self.assertEqual(rec.stopped_reason, "max_frames")

    def test_invalid_mode_rejected(self):
        with self.assertRaises(ValueError):
            TimelapseRecorder(self.dir, mode="nonsense")


class TimelapseOutputTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        rec = TimelapseRecorder(self.dir, interval_s=1, min_free_mb=0)
        for i in range(5):
            rec.offer(frame((10 * i, 10, 10 * i + 60, 70)), now=i * 2)

    def tearDown(self):
        self._tmp.cleanup()

    def test_gif_is_built(self):
        out = tl.build_gif(self.dir, self.dir / "out.gif", fps=5)
        with Image.open(out) as gif:
            self.assertEqual(gif.n_frames, 5)

    def test_video_command_uses_sequential_pattern(self):
        class Done:
            returncode = 0
            stderr = ""
        with patch.object(tl.shutil, "which", return_value="/usr/bin/ffmpeg"), \
             patch.object(tl.subprocess, "run", return_value=Done()) as run:
            tl.build_video(self.dir, self.dir / "out.mp4", fps=12)
        command = run.call_args[0][0]
        self.assertIn("frame_%06d.jpg", command[command.index("-i") + 1])
        self.assertEqual(command[command.index("-framerate") + 1], "12")

    def test_video_without_ffmpeg_gives_helpful_error(self):
        with patch.object(tl.shutil, "which", return_value=None):
            with self.assertRaises(TimelapseError) as caught:
                tl.build_video(self.dir, self.dir / "out.mp4")
        self.assertIn("ffmpeg", str(caught.exception))

    def test_empty_folder_errors(self):
        with tempfile.TemporaryDirectory() as empty:
            with self.assertRaises(TimelapseError):
                tl.build_gif(empty, Path(empty) / "x.gif")


class TimelapseCliTests(unittest.TestCase):
    def test_synthetic_run_end_to_end(self):
        import timelapse as cli   # scripts/pi/timelapse.py

        with tempfile.TemporaryDirectory() as tmp:
            clock = {"t": 0.0}
            camera = cli.SyntheticCamera(320, 240)
            rec = TimelapseRecorder(Path(tmp) / "run", interval_s=5,
                                    min_free_mb=0)
            stats = cli.run(
                camera, rec, duration=30, poll=1.0,
                clock=lambda: clock["t"],
                sleep=lambda s: clock.__setitem__("t", clock["t"] + s),
            )
        self.assertEqual(stats["frames_saved"], 6)    # t = 0, 5, 10, ... 25


if __name__ == "__main__":
    unittest.main()
