"""Tests for the Pi camera event runner (fake camera, slow fake model, real threads)."""

import importlib.util
import json
import random
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_llamacpp_backend import FakeLlamaServer  # noqa: E402
from utils import video_pipeline  # noqa: E402
from utils.event_runner import (  # noqa: E402
    ActivityTracker, ViewerState, make_viewer_server, render_page,
)
from utils.event_runner import EventRunner as _EventRunner  # noqa: E402


def EventRunner(*args, **kwargs):
    """Per-frame events: the original behaviour, still covered by the tests below."""
    kwargs.setdefault("group_activity", False)
    return _EventRunner(*args, **kwargs)
from utils.llamacpp_backend import LlamaCppError  # noqa: E402

SIZE = (320, 240)
BOX = (225, 70, 305, 170)          # ~10% of the frame


def make_frame(object_present, seed, box=BOX):
    rng = random.Random(seed)
    image = Image.new("RGB", SIZE, (120, 120, 120))
    pixels = image.load()
    for _ in range(800):
        x, y = rng.randrange(SIZE[0]), rng.randrange(SIZE[1])
        pixels[x, y] = (120 + rng.randint(-3, 3),) * 3
    if object_present:
        ImageDraw.Draw(image).rectangle(box, fill=(25, 25, 25))
    return image


class ScriptedCamera:
    """Empty room, with an object visible between two moments (seconds)."""

    name = "scripted"

    def __init__(self, present=(0.7, 1.7), box=BOX):
        self.present, self.box, self.t0, self.n = present, box, None, 0

    def capture(self):
        if self.t0 is None:
            self.t0 = time.monotonic()
        t = time.monotonic() - self.t0
        self.n += 1
        return make_frame(self.present[0] <= t < self.present[1], self.n, self.box)

    def close(self):
        pass


class SlowClient:
    """Describes the frame after a delay (a stand-in for a slow Pi)."""

    def __init__(self, latency=0.3, fail=False, box=BOX):
        self.latency, self.fail, self.calls, self.box = latency, fail, 0, box

    def generate_text(self, image, prompt, max_new_tokens=48):
        self.calls += 1
        time.sleep(self.latency)
        if self.fail:
            raise LlamaCppError("Cannot reach llama-server (test)")
        b = self.box
        center = image.getpixel(((b[0] + b[2]) // 2, (b[1] + b[3]) // 2))[0]
        return "A person stands in the room." if center < 80 else "An empty room."


def collapse(seq):
    return [x for i, x in enumerate(seq) if i == 0 or x != seq[i - 1]]


def run_runner(camera, client, duration, **kwargs):
    logs = []
    runner = EventRunner(camera, client, sample_interval=0.05, log=logs.append,
                         error_backoff=0.05, join_timeout=10, **kwargs)
    stats = runner.run(duration=duration)
    return runner, stats, logs


class EventRunnerTests(unittest.TestCase):
    def test_entry_and_exit_are_captioned_in_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner, stats, _ = run_runner(
                ScriptedCamera(), SlowClient(0.3), 3.2, out_dir=tmp)
            captions = [e["caption"] for e in runner.events]
            self.assertEqual(
                collapse(captions),
                ["An empty room.", "A person stands in the room.", "An empty room."],
                captions)
            self.assertEqual(runner.events[0]["reason"], "initial_frame")
            self.assertEqual(len(captions), len(collapse(captions)), captions)
            # every event has a saved snapshot and a line in detections.jsonl
            lines = (Path(tmp) / "detections.jsonl").read_text().splitlines()
            self.assertEqual(len(lines), stats["events_detected"])
            self.assertGreaterEqual(stats["events_detected"], 3)
            for detection in runner.detection_log:
                self.assertTrue((Path(tmp) / detection["snapshot"]).exists())
            # captions point at the event they describe, and reuse its snapshot
            self.assertTrue(all((Path(tmp) / e["snapshot"]).exists() for e in runner.events))
            self.assertEqual(
                len((Path(tmp) / "events.jsonl").read_text().splitlines()),
                len(runner.events))

    def test_gate_keeps_sampling_while_a_caption_is_running(self):
        _, stats, _ = run_runner(ScriptedCamera(), SlowClient(0.5), 2.0)
        # Captions take 0.5 s, frames are sampled every 0.05 s: the loop must not stall.
        self.assertGreaterEqual(stats["frames_sampled_while_captioning"], 5, stats)
        self.assertGreaterEqual(stats["frames_sampled"], 20, stats)

    def test_every_event_is_detected_but_only_the_newest_is_captioned(self):
        # The object appears and disappears while a slow caption is running. (Events
        # closer together than the detector's 0.35 s cooldown can merge, so the object
        # stays long enough for each change to be its own event.)
        runner, stats, _ = run_runner(
            ScriptedCamera(present=(0.2, 0.8)), SlowClient(1.0), 3.2)
        self.assertGreaterEqual(stats["events_detected"], 3, stats)   # initial, enter, exit
        self.assertEqual(stats["captions"], 2, stats)                  # initial + newest
        self.assertTrue(all(d["strength"] is not None and d["strength"] > 0
                            for d in runner.detection_log), runner.detection_log)
        self.assertGreaterEqual(stats["events_not_captioned_because_busy"], 1, stats)
        self.assertEqual(runner.events[-1]["caption"], "An empty room.")

    def test_events_are_logged_immediately_while_a_caption_is_still_running(self):
        # The first caption takes 0.6 s; the object appears at 0.2 s. The EVENT line
        # must appear BEFORE the first CAPTION line (this is what a user watches for).
        runner, _, logs = run_runner(
            ScriptedCamera(present=(0.2, 99)), SlowClient(0.6), 2.4)
        event_lines = [i for i, l in enumerate(logs) if "EVENT #2" in l]
        caption_lines = [i for i, l in enumerate(logs) if "CAPTION for event" in l]
        self.assertTrue(event_lines and caption_lines, logs)
        self.assertLess(event_lines[0], caption_lines[0], logs)
        self.assertEqual(
            collapse([e["caption"] for e in runner.events]),
            ["An empty room.", "A person stands in the room."])

    def test_detect_only_mode_needs_no_model_and_detects_every_event(self):
        logs = []
        before = threading.active_count()
        runner = EventRunner(ScriptedCamera(), None, sample_interval=0.05,
                             log=logs.append, join_timeout=5)
        stats = runner.run(duration=2.6)
        self.assertEqual(stats["captions"], 0)
        self.assertGreaterEqual(stats["events_detected"], 3, stats)    # initial, enter, exit
        self.assertLessEqual(stats["events_detected"], 5, stats)       # discrete, not a stream
        self.assertTrue(any("detect-only" in l for l in logs))
        self.assertFalse(any("CAPTION" in l for l in logs))
        self.assertEqual(threading.active_count(), before)             # no worker thread

    def test_detect_only_static_scene_gives_exactly_one_event(self):
        with patch.object(video_pipeline, "MAX_INFERENCE_INTERVAL_SECONDS", 0.2):
            runner = EventRunner(ScriptedCamera(present=(99, 100)), None,
                                 sample_interval=0.05, log=lambda *_: None)
            stats = runner.run(duration=1.2)
        self.assertEqual(stats["events_detected"], 1, stats)           # baseline only

    def test_heartbeat_captions_are_off_by_default(self):
        static = ScriptedCamera(present=(99, 100))          # never present
        with patch.object(video_pipeline, "MAX_INFERENCE_INTERVAL_SECONDS", 0.2):
            _, stats_off, _ = run_runner(static, SlowClient(0.05), 1.5)
            _, stats_on, _ = run_runner(ScriptedCamera(present=(99, 100)),
                                        SlowClient(0.05), 1.5,
                                        heartbeat_captions=True)
        self.assertEqual(stats_off["captions"], 1, stats_off)    # initial frame only
        self.assertEqual(stats_off["events_detected"], 1, stats_off)
        self.assertGreater(stats_on["captions"], 1, stats_on)

    def test_model_errors_are_logged_and_do_not_stop_the_run(self):
        runner, stats, logs = run_runner(
            ScriptedCamera(), SlowClient(0.05, fail=True), 1.2)
        self.assertGreaterEqual(stats["errors"], 1)
        self.assertTrue(any("error" in e for e in runner.events))
        self.assertTrue(any("ERROR" in line for line in logs))
        self.assertGreater(stats["frames_sampled"], 5)        # still sampling

    def test_transient_camera_failures_are_survived(self):
        class Flaky(ScriptedCamera):
            def capture(self):
                self.n += 1
                if self.n in (3, 4):
                    raise OSError("camera hiccup")
                return super().capture()

        logs = []
        runner = EventRunner(Flaky(), SlowClient(0.05), sample_interval=0.02,
                             log=logs.append, sleep=lambda s: time.sleep(0.01),
                             join_timeout=5)
        stats = runner.run(duration=0.6)
        self.assertTrue(any("camera capture failed" in l for l in logs))
        self.assertGreaterEqual(stats["captions"], 1)

    def test_persistently_broken_camera_raises(self):
        class Broken:
            name = "broken"
            def capture(self):
                raise OSError("no camera")
        runner = EventRunner(Broken(), SlowClient(), log=lambda *_: None,
                             sleep=lambda s: None, join_timeout=2)
        with self.assertRaises(RuntimeError):
            runner.run(duration=5)

    def test_presence_infer_can_be_disabled(self):
        runner, _, _ = run_runner(ScriptedCamera(), SlowClient(0.05), 2.6,
                                  presence_infer=False)
        self.assertNotIn("presence_entered", [e["reason"] for e in runner.events])


class ViewerTests(unittest.TestCase):
    def setUp(self):
        self.state = ViewerState()
        self.server = make_viewer_server(self.state, port=0)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.addCleanup(self.server.shutdown)
        self.addCleanup(self.server.server_close)

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=5) as response:
            return response.status, response.headers, response.read()

    def test_page_status_events_and_frame(self):
        self.state.set_frame(make_frame(False, 1), now=0.0)
        self.state.set_status(state="watching", presence="empty")
        self.state.add_event({"wall_time": "2026-11-05T10:00:01", "reason": "scene_change",
                              "caption": "A <b>person</b> & dog.", "latency_ms": 9200})
        status, _, page = self.get("/")
        page = page.decode()
        self.assertEqual(status, 200)
        self.assertIn("&lt;b&gt;person&lt;/b&gt; &amp; dog.", page)   # escaped
        self.assertIn("<td>9 s</td>", page)
        _, headers, frame = self.get("/frame.jpg")
        self.assertEqual(headers["Content-Type"], "image/jpeg")
        self.assertTrue(frame.startswith(b"\xff\xd8"))
        self.assertEqual(json.loads(self.get("/status.json")[2])["presence"], "empty")
        self.assertEqual(len(json.loads(self.get("/events.json")[2])), 1)

    def test_detections_are_shown_instantly_and_escaped(self):
        self.state.add_detection({"index": 3, "wall_time": "2026-11-05T10:00:01",
                                  "reason": "presence_entered", "strength": 3.4})
        self.state.add_detection({"index": 4, "wall_time": "2026-11-05T10:00:09",
                                  "reason": "<script>x</script>", "strength": None})
        page = self.get("/")[2].decode()
        self.assertIn("something ENTERED", page)
        self.assertIn("3.4x", page)
        self.assertIn("&lt;script&gt;", page)
        self.assertNotIn("<script>x", page)
        self.assertEqual(len(json.loads(self.get("/detections.json")[2])), 2)

    def test_unknown_path_is_404(self):
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self.get("/nope")
        self.assertEqual(caught.exception.code, 404)

    def test_frame_updates_are_rate_limited(self):
        self.state.set_frame(make_frame(False, 1), now=0.0)
        first = self.state.snapshot()[0]
        self.state.set_frame(make_frame(True, 2), now=0.1, min_interval=0.5)
        self.assertEqual(self.state.snapshot()[0], first)
        self.state.set_frame(make_frame(True, 2), now=0.7, min_interval=0.5)
        self.assertNotEqual(self.state.snapshot()[0], first)

    def test_page_renders_with_no_data(self):
        self.assertIn("Cameo camera events", render_page(ViewerState()))


class CameraEventsCliTests(unittest.TestCase):
    def load(self):
        spec = importlib.util.spec_from_file_location(
            "camera_events", ROOT / "scripts" / "pi" / "camera_events.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_check_mode_captures_and_captions(self):
        cli = self.load()
        body = {"choices": [{"message": {"content": "A moving blue square."}}]}
        with FakeLlamaServer(chat_body=body) as server, tempfile.TemporaryDirectory() as tmp:
            import contextlib, io
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                result = cli.main(["--check", "--source", "synthetic", "--url", server.url,
                                   "--out", tmp, "--viewer-port", "0"])
            self.assertTrue((Path(tmp) / "check.jpg").exists())
        self.assertIn("A moving blue square.", out.getvalue())
        self.assertIn("capture_ms", result)

    def test_check_repeat_reports_each_run_and_steady_state(self):
        cli = self.load()
        body = {"choices": [{"message": {"content": "A moving blue square."}}]}
        with FakeLlamaServer(chat_body=body) as server, tempfile.TemporaryDirectory() as tmp:
            import contextlib, io
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                result = cli.main(["--check", "--check-repeat", "3", "--source", "synthetic",
                                   "--url", server.url, "--out", tmp, "--viewer-port", "0"])
            names = sorted(p.name for p in Path(tmp).glob("check_*.jpg"))
        text = out.getvalue()
        self.assertEqual(names, ["check_1.jpg", "check_2.jpg", "check_3.jpg"])
        self.assertEqual(len(result["runs"]), 3)
        self.assertIn("includes cold start", text)
        self.assertIn("Steady-state caption time (runs 2..3)", text)

    def test_full_run_with_synthetic_camera(self):
        cli = self.load()
        body = {"choices": [{"message": {"content": "A blue square moves."}}]}
        with FakeLlamaServer(chat_body=body) as server, tempfile.TemporaryDirectory() as tmp:
            import contextlib, io
            with contextlib.redirect_stdout(io.StringIO()):
                stats = cli.main(["--source", "synthetic", "--url", server.url,
                                  "--duration", "1.2", "--interval", "0.05",
                                  "--viewer-port", "0", "--out", tmp])
            self.assertTrue((Path(tmp) / "events.jsonl").exists())
        self.assertGreaterEqual(stats["captions"], 1)

    def test_detect_only_runs_without_any_server(self):
        cli = self.load()
        with tempfile.TemporaryDirectory() as tmp:
            import contextlib, io
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                stats = cli.main(["--detect-only", "--source", "synthetic",
                                  "--url", "http://127.0.0.1:9",      # nothing listens here
                                  "--duration", "1.0", "--interval", "0.05",
                                  "--viewer-port", "0", "--out", tmp])
            self.assertTrue((Path(tmp) / "detections.jsonl").exists())
        self.assertGreaterEqual(stats["events_detected"], 1)
        self.assertEqual(stats["captions"], 0)
        self.assertIn("DETECT-ONLY", out.getvalue())

    def test_detect_only_cannot_be_combined_with_check(self):
        cli = self.load()
        with self.assertRaises(SystemExit) as caught:
            cli.main(["--detect-only", "--check", "--source", "synthetic", "--viewer-port", "0"])
        self.assertIn("--check", str(caught.exception))

    def test_missing_server_exits_with_help(self):
        cli = self.load()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "should_not_exist"
            with self.assertRaises(SystemExit) as caught:
                cli.main(["--check", "--source", "synthetic", "--url", "http://127.0.0.1:9",
                          "--ready-timeout", "0.2", "--viewer-port", "0", "--out", str(out)])
            # Regression: a failed start must not leave an empty output folder behind.
            self.assertFalse(out.exists())
        self.assertIn("run_camera.sh", str(caught.exception))


class ClaimsEvidenceTests(unittest.TestCase):
    """Each test backs a sentence of the project's claims with something enforceable."""

    def run_caption_run(self, tmp, **kw):
        runner = EventRunner(ScriptedCamera(), SlowClient(0.1), out_dir=tmp,
                             sample_interval=0.05, log=lambda *_: None, join_timeout=10, **kw)
        runner.run(duration=2.6)
        return runner

    def test_privacy_mode_writes_no_images_to_disk(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = self.run_caption_run(tmp, save_snapshots=False)
            images = [p.name for p in Path(tmp).rglob("*")
                      if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
            self.assertEqual(images, [])
            self.assertTrue((Path(tmp) / "detections.jsonl").exists())    # text is kept
            self.assertTrue((Path(tmp) / "timeline.md").exists())
            self.assertTrue(all(d["snapshot"] is None for d in runner.detection_log))
            self.assertFalse(runner.summary()["snapshots_saved_to_disk"])

    def test_default_mode_saves_event_snapshots(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = self.run_caption_run(tmp)
            self.assertTrue(list(Path(tmp).glob("detection_*.jpg")))
            self.assertTrue(runner.summary()["snapshots_saved_to_disk"])

    def test_privacy_viewer_never_keeps_or_serves_the_live_frame(self):
        state = ViewerState(show_frame=False)
        state.set_frame(make_frame(True, 1), now=0.0)
        self.assertIsNone(state.snapshot()[0])
        self.assertIn("privacy mode", render_page(state))
        self.assertNotIn("/frame.jpg", render_page(state))
        server = make_viewer_server(state, port=0)
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        with self.assertRaises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(f"http://127.0.0.1:{server.server_address[1]}/frame.jpg", timeout=5)
        self.assertEqual(caught.exception.code, 404)

    def test_viewer_binds_to_loopback_only(self):
        server = make_viewer_server(ViewerState(), port=0)
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        self.assertEqual(server.server_address[0], "127.0.0.1")

    def test_a_full_run_opens_no_connection_except_to_this_machine(self):
        import contextlib, io, socket
        destinations = []
        original = socket.socket.connect

        def recording_connect(sock, address, *args, **kwargs):
            destinations.append(address)
            return original(sock, address, *args, **kwargs)

        spec = importlib.util.spec_from_file_location(
            "camera_events_net", ROOT / "scripts" / "pi" / "camera_events.py")
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        body = {"choices": [{"message": {"content": "A blue square moves."}}]}
        with FakeLlamaServer(chat_body=body) as server, tempfile.TemporaryDirectory() as tmp:
            with patch.object(socket.socket, "connect", recording_connect), \
                 contextlib.redirect_stdout(io.StringIO()):
                cli.main(["--source", "synthetic", "--url", server.url, "--duration", "1.2",
                          "--interval", "0.05", "--viewer-port", "0", "--out", tmp])
        self.assertTrue(destinations, "expected at least the connection to llama-server")
        hosts = {a[0] for a in destinations if isinstance(a, tuple)}
        self.assertTrue(hosts <= {"127.0.0.1", "::1", "localhost"}, hosts)

    def test_cli_refuses_a_remote_model_server_unless_allowed(self):
        spec = importlib.util.spec_from_file_location(
            "camera_events_remote", ROOT / "scripts" / "pi" / "camera_events.py")
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        with self.assertRaises(SystemExit) as caught:
            cli.main(["--check", "--source", "synthetic", "--url", "http://203.0.113.5:8080",
                      "--viewer-port", "0"])
        self.assertIn("not this machine", str(caught.exception))

    def test_cli_privacy_mode_check_saves_no_image(self):
        spec = importlib.util.spec_from_file_location(
            "camera_events_priv", ROOT / "scripts" / "pi" / "camera_events.py")
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        import contextlib, io
        body = {"choices": [{"message": {"content": "A blue square."}}]}
        with FakeLlamaServer(chat_body=body) as server, tempfile.TemporaryDirectory() as tmp:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                cli.main(["--check", "--privacy", "--source", "synthetic", "--url", server.url,
                          "--out", tmp, "--viewer-port", "0"])
            self.assertEqual(list(Path(tmp).glob("*.jpg")), [])
        self.assertIn("not saved: privacy mode", out.getvalue())

    def test_detector_timing_is_measured_and_is_milliseconds(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = self.run_caption_run(tmp)
            stats = runner.stats()
        self.assertGreater(stats["detector_ms_mean"], 0)
        self.assertLess(stats["detector_ms_mean"], 200, stats)      # comfortably real-time here

    def test_summary_quantifies_model_work_saved(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = self.run_caption_run(tmp)
            summary = json.loads((Path(tmp) / "run_summary.json").read_text())
        self.assertEqual(summary["mode"], "detect+caption")
        self.assertGreater(summary["frames_sampled"], summary["captions"])
        self.assertEqual(summary["model_calls_avoided_vs_every_sample"],
                         summary["frames_sampled"] - summary["captions"])
        self.assertGreater(summary["reduction_vs_every_sample_pct"], 50)
        self.assertGreaterEqual(summary["model_busy_fraction"], 0)
        self.assertLess(summary["model_busy_fraction"], 1)

    def test_timeline_is_a_readable_natural_language_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = self.run_caption_run(tmp)
            text = (Path(tmp) / "timeline.md").read_text()
        self.assertIn("# Event timeline", text)
        self.assertIn("A person stands in the room.", text)
        self.assertIn("baseline frame", text)

    def test_timeline_marks_events_that_were_not_described(self):
        runner = EventRunner(ScriptedCamera(present=(0.2, 0.8)), SlowClient(1.0),
                             sample_interval=0.05, log=lambda *_: None, join_timeout=10)
        runner.run(duration=3.2)
        text = runner.timeline_markdown()
        self.assertIn("not described: a newer event was described instead", text)

    def test_detect_only_timeline_says_no_descriptions(self):
        runner = EventRunner(ScriptedCamera(), None, sample_interval=0.05, log=lambda *_: None)
        runner.run(duration=2.0)
        self.assertIn("detect-only", runner.timeline_markdown())
        self.assertEqual(runner.summary()["mode"], "detect-only")


# ------------------------------------------------------------------ activities
def object_visible(image):
    """True if a dark object (value < 60) covers more than ~0.5% of the frame."""
    return sum(image.convert("L").histogram()[:60]) > 400


class MovingCamera:
    """An object that MOVES every frame while visible (continuous motion)."""

    name = "moving"

    def __init__(self, present=(0.3, 2.0)):
        self.present, self.t0, self.n = present, None, 0

    def capture(self):
        if self.t0 is None:
            self.t0 = time.monotonic()
        t = time.monotonic() - self.t0
        self.n += 1
        if self.present[0] <= t < self.present[1]:
            x = 30 + (self.n * 37) % 180               # jumps around the frame
            return make_frame(True, self.n, (x, 60, x + 80, 160))
        return make_frame(False, self.n)


class ScenePerceiver:
    def __init__(self, latency=0.05):
        self.latency, self.calls = latency, []

    def generate_text(self, image, prompt, max_new_tokens=48):
        time.sleep(self.latency)
        text = "Someone is moving around." if object_visible(image) else "An empty room."
        self.calls.append(text)
        return text


def run_grouped(camera, client, duration, **kw):
    logs = []
    kw.setdefault("quiet_seconds", 0.6)
    runner = _EventRunner(camera, client, sample_interval=0.05, log=logs.append,
                          join_timeout=10, error_backoff=0.05, **kw)
    return runner, runner.run(duration=duration), logs


class ActivityTrackerTests(unittest.TestCase):
    def test_burst_becomes_one_activity_that_ends_after_the_quiet_period(self):
        tracker = ActivityTracker(quiet_seconds=3.0, max_seconds=60)
        started = tracker.on_detection(0.0, 5.0, "scene_change")
        self.assertEqual((started["event"], started["index"]), ("started", 1))
        for t in (0.5, 1.0, 1.5, 2.0):
            self.assertIsNone(tracker.on_detection(t, 2.0, "scene_change"))
            self.assertIsNone(tracker.tick(t + 0.1))
        self.assertIsNone(tracker.tick(4.9))                 # only 2.9 s of quiet
        ended = tracker.tick(5.0)
        self.assertEqual(ended["event"], "ended")
        self.assertEqual((ended["changes"], ended["peak"]), (5, 5.0))
        self.assertAlmostEqual(ended["duration"], 2.0)
        self.assertIsNone(tracker.tick(6.0))                 # nothing left to end

    def test_next_change_after_the_quiet_period_is_a_new_activity(self):
        tracker = ActivityTracker(quiet_seconds=1.0)
        tracker.on_detection(0.0, 1.0, "scene_change")
        tracker.tick(1.5)
        again = tracker.on_detection(5.0, 1.0, "scene_change")
        self.assertEqual(again["index"], 2)

    def test_long_activity_is_reported_as_ongoing(self):
        tracker = ActivityTracker(quiet_seconds=5.0, max_seconds=10.0)
        tracker.on_detection(0.0, 1.0, "scene_change")
        for t in range(1, 12):
            tracker.on_detection(float(t), 1.0, "scene_change")
        update = tracker.tick(11.0)
        self.assertEqual(update["event"], "ongoing")
        self.assertIsNone(tracker.tick(12.0))                # not again until another max_seconds

    def test_presence_events_are_remembered_and_close_ends_an_open_activity(self):
        tracker = ActivityTracker()
        tracker.on_detection(0.0, 1.0, "presence_entered")
        record = tracker.close()
        self.assertTrue(record["stopped"])
        self.assertEqual(record["presence_events"], ["presence_entered"])
        self.assertIsNone(tracker.close())


class ActivityGroupingTests(unittest.TestCase):
    def test_continuous_motion_is_ONE_activity_not_a_stream_of_events(self):
        # The situation from the real Pi run: 100 'events' for about a minute of motion.
        runner, stats, logs = run_grouped(MovingCamera((0.3, 2.3)), ScenePerceiver(), 4.0)
        self.assertEqual(stats["activities"], 1, stats)
        self.assertGreaterEqual(stats["events_detected"], 5, stats)       # many raw changes
        started = [l for l in logs if "ACTIVITY #1 started" in l]
        ended = [l for l in logs if "ACTIVITY #1 ended" in l]
        self.assertEqual((len(started), len(ended)), (1, 1), logs)
        self.assertFalse([l for l in logs if "EVENT #" in l and "baseline" not in l], logs)

    def test_the_settled_scene_is_what_gets_described(self):
        class MovesThenStaysPut(MovingCamera):
            def capture(self):
                frame = super().capture()
                if self.t0 is not None and time.monotonic() - self.t0 >= self.present[1]:
                    return make_frame(True, self.n, (120, 60, 200, 160))     # now sits still
                return frame

        runner, _, logs = run_grouped(MovesThenStaysPut((0.3, 1.6)), ScenePerceiver(), 4.0)
        activity_captions = [e for e in runner.events if e["kind"] == "activity"]
        self.assertEqual(len(activity_captions), 1, runner.events)
        self.assertEqual(activity_captions[0]["caption"], "Someone is moving around.")  # settled scene
        self.assertEqual(activity_captions[0]["reason"], "activity_end")
        # the baseline is described separately and logged as an EVENT
        self.assertEqual(runner.events[0]["kind"], "baseline")

    def test_two_separate_bursts_are_two_activities(self):
        class TwoBursts(MovingCamera):
            def capture(self):
                if self.t0 is None:
                    self.t0 = time.monotonic()
                t = time.monotonic() - self.t0
                self.present = (0.3, 0.9) if t < 2.0 else (3.0, 3.6)
                return super().capture()

        runner, stats, _ = run_grouped(TwoBursts(), ScenePerceiver(), 5.5, quiet_seconds=0.8)
        self.assertEqual(stats["activities"], 2, stats)
        self.assertEqual([a["index"] for a in runner.activity_log], [1, 2])

    def test_activity_log_has_duration_changes_and_peak(self):
        runner, _, _ = run_grouped(MovingCamera((0.3, 2.0)), ScenePerceiver(), 4.0)
        entry = runner.activity_log[0]
        self.assertGreater(entry["duration"], 1.0)
        self.assertGreaterEqual(entry["changes"], 3)
        self.assertGreater(entry["peak"], 1.0)

    def test_very_long_activity_gets_an_ongoing_description(self):
        runner, _, logs = run_grouped(MovingCamera((0.3, 99)), ScenePerceiver(), 3.5,
                                      max_activity_seconds=1.0, quiet_seconds=5.0)
        self.assertTrue(any("still going after" in l for l in logs), logs)
        self.assertTrue(any(e["reason"] == "activity_ongoing" for e in runner.events))

    def test_stopping_during_an_activity_closes_it_and_marks_the_timeline(self):
        runner, stats, logs = run_grouped(MovingCamera((0.3, 99)), ScenePerceiver(), 2.0,
                                          quiet_seconds=5.0)
        self.assertTrue(any("(run stopped)" in l for l in logs), logs)
        self.assertIn("[run stopped]", runner.timeline_markdown())
        self.assertEqual(len(runner.activity_log), 1)

    def test_caption_at_start_describes_when_the_activity_begins(self):
        runner, _, _ = run_grouped(MovingCamera((0.3, 1.5)), ScenePerceiver(), 3.5,
                                   caption_at="start")
        reasons = [e["reason"] for e in runner.events]
        self.assertIn("activity_start", reasons)
        self.assertNotIn("activity_end", reasons)

    def test_caption_at_both_describes_start_and_end(self):
        runner, _, _ = run_grouped(MovingCamera((0.3, 1.5)), ScenePerceiver(0.02), 4.0,
                                   caption_at="both")
        self.assertTrue({"activity_start", "activity_end"} <= {e["reason"] for e in runner.events})

    def test_invalid_caption_at_is_rejected(self):
        with self.assertRaises(ValueError):
            _EventRunner(MovingCamera(), None, caption_at="sometimes")

    def test_detect_only_groups_activities_without_any_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = _EventRunner(MovingCamera((0.3, 1.6)), None, out_dir=tmp,
                                  sample_interval=0.05, log=lambda *_: None,
                                  quiet_seconds=0.6)
            stats = runner.run(duration=3.5)
            lines = (Path(tmp) / "activities.jsonl").read_text().splitlines()
        self.assertEqual(stats["activities"], 1)
        self.assertEqual(stats["captions"], 0)
        self.assertEqual([json.loads(l)["phase"] for l in lines], ["started", "ended"])

    def test_verbose_events_prints_each_change_inside_an_activity(self):
        _, _, quiet = run_grouped(MovingCamera((0.3, 1.6)), ScenePerceiver(), 3.0)
        _, _, loud = run_grouped(MovingCamera((0.3, 1.6)), ScenePerceiver(), 3.0,
                                 verbose_events=True)
        self.assertFalse(any("change #" in l for l in quiet))
        self.assertGreaterEqual(sum("change #" in l for l in loud), 3)

    def test_grouped_mode_saves_only_start_and_end_images_not_one_per_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = _EventRunner(MovingCamera((0.3, 2.0)), ScenePerceiver(0.02), out_dir=tmp,
                                  sample_interval=0.05, log=lambda *_: None, quiet_seconds=0.6,
                                  join_timeout=10)
            stats = runner.run(duration=4.0)
            images = sorted(p.name for p in Path(tmp).glob("*.jpg"))
        self.assertGreaterEqual(stats["events_detected"], 4)
        self.assertEqual(images, ["activity_0001_end.jpg", "activity_0001_start.jpg",
                                  "detection_0001.jpg"], images)       # baseline + start + end

    def test_timeline_lists_activities_with_descriptions(self):
        runner, _, _ = run_grouped(MovingCamera((0.3, 1.6)), ScenePerceiver(), 4.0)
        text = runner.timeline_markdown()
        self.assertIn("baseline frame (watching started)", text)
        self.assertIn("activity:", text)
        self.assertIn("An empty room.", text)

    def test_privacy_mode_saves_no_images_in_grouped_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = _EventRunner(MovingCamera((0.3, 1.6)), ScenePerceiver(0.02), out_dir=tmp,
                                  sample_interval=0.05, log=lambda *_: None, quiet_seconds=0.6,
                                  save_snapshots=False, join_timeout=10)
            runner.run(duration=3.5)
            self.assertEqual(list(Path(tmp).glob("*.jpg")), [])
            self.assertTrue((Path(tmp) / "activities.jsonl").exists())


# ------------------------------------------------------ occupancy states in the runner
sys.path.insert(0, str(ROOT / "tests"))
from test_occupancy import BIG, SIT, WALK_IN, WALK_OUT, room as occupancy_room  # noqa: E402


class FrameSequenceCamera:
    """Plays a fixed list of frames, one per capture (deterministic motion)."""

    name = "frames"

    def __init__(self, frames):
        self.frames, self.i = list(frames), 0

    def capture(self):
        frame = self.frames[min(self.i, len(self.frames) - 1)]
        self.i += 1
        return frame.copy()


def user_sequence():
    """enter -> sit -> stay seated -> stand up (fills the frame) -> leave -> empty."""
    boxes = [None] * 6 + WALK_IN + [SIT] * 40 + [BIG] + WALK_OUT + [None] * 30
    return [occupancy_room(box) for box in boxes]


def run_states(client=None, duration=6.0, **kw):
    logs = []
    kw.setdefault("presence_kwargs", {"still_seconds": 0.5})
    kw.setdefault("quiet_seconds", 0.8)       # must exceed the 0.35 s gap between detections
    runner = _EventRunner(FrameSequenceCamera(user_sequence()), client, sample_interval=0.05,
                          log=logs.append, join_timeout=10, error_backoff=0.05, **kw)
    stats = runner.run(duration=duration)
    return runner, stats, logs


class OccupancyStatesInRunnerTests(unittest.TestCase):
    def test_the_reported_sequence_gets_the_right_labels(self):
        runner, stats, logs = run_states(client=None)
        self.assertEqual([r["event"] for r in runner.state_log if r["event"] != "background_reset"],
                         ["entered", "stationary", "moving_again", "left"], logs)
        self.assertEqual(runner.state_log[1]["posture"], "seated")

    def test_state_lines_are_logged_with_clear_labels(self):
        _, _, logs = run_states(client=None)
        text = "\n".join(logs)
        self.assertEqual(text.count("STATE ENTERED"), 1, text)      # not twice (the reported bug)
        self.assertIn("STATE SEATED", text)
        self.assertIn("STATE GOT UP / MOVING AGAIN", text)
        self.assertIn("STATE EXITED", text)

    def test_activity_lines_are_neutral_and_never_claim_entered(self):
        _, _, logs = run_states(client=None)
        activity_lines = [l for l in logs if "ACTIVITY #" in l and "started" in l]
        self.assertGreaterEqual(len(activity_lines), 2, logs)
        for line in activity_lines:
            self.assertIn("movement or change detected", line)
            self.assertNotIn("ENTERED", line)

    def test_each_activity_lists_the_states_that_happened_in_it(self):
        runner, stats, _ = run_states(client=None)
        self.assertEqual(stats["activities"], 2, stats)
        first = runner._states_during(runner.activity_log[0]["start_t"], runner.activity_log[0]["end_t"])
        second = runner._states_during(runner.activity_log[1]["start_t"], runner.activity_log[1]["end_t"])
        self.assertEqual(first, ["ENTERED", "SEATED"])
        self.assertEqual(second, ["MOVING AGAIN", "EXITED"])
        self.assertIn("ENTERED -> SEATED", runner.timeline_markdown())
        self.assertIn("MOVING AGAIN -> EXITED", runner.timeline_markdown())

    def test_timeline_has_an_occupancy_section_in_order(self):
        runner, _, _ = run_states(client=None)
        text = runner.timeline_markdown()
        self.assertIn("## Occupancy timeline (inferred states)", text)
        self.assertLess(text.index("ENTERED ("), text.index("SEATED ("))
        self.assertLess(text.index("SEATED ("), text.index("GOT UP"))
        self.assertLess(text.index("GOT UP"), text.index("EXITED ("))
        self.assertIn("inferred from the size and motion", text)

    def test_states_are_saved_as_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner, _, _ = run_states(client=None, out_dir=tmp)
            lines = (Path(tmp) / "states.jsonl").read_text().splitlines()
            summary = json.loads((Path(tmp) / "run_summary.json").read_text())
        events = [json.loads(l)["event"] for l in lines]
        self.assertEqual([e for e in events if e != "background_reset"],
                         ["entered", "stationary", "moving_again", "left"])
        self.assertEqual(summary["state_events"], len(lines))

    def test_detect_only_reports_states_without_any_model(self):
        runner, stats, logs = run_states(client=None)
        self.assertEqual(stats["captions"], 0)
        self.assertTrue(any("STATE SEATED" in l for l in logs))

    def test_the_settled_seated_scene_is_described_once_not_twice(self):
        runner, stats, logs = run_states(client=ScenePerceiver(0.02))
        descriptions = [e["caption"] for e in runner.events]
        # baseline (empty), the seated scene (once), then the empty room after leaving
        self.assertEqual(descriptions.count("Someone is moving around."), 1, descriptions)
        self.assertGreaterEqual(stats["descriptions_skipped_as_unchanged"], 1, stats)
        self.assertTrue(any("not describing" in l and "again" in l for l in logs), logs)

    def test_an_activity_that_ends_in_the_same_scene_is_not_described_again(self):
        # empty room -> someone passes through -> empty room: nothing new to say
        boxes = [None] * 6 + WALK_IN + WALK_OUT + [None] * 30
        logs = []
        runner = _EventRunner(FrameSequenceCamera([occupancy_room(b) for b in boxes]),
                              ScenePerceiver(0.02), sample_interval=0.05, log=logs.append,
                              quiet_seconds=0.8, join_timeout=10,
                              presence_kwargs={"still_seconds": 0.5})
        runner.run(duration=4.5)
        self.assertEqual([e["kind"] for e in runner.events], ["baseline"], runner.events)
        self.assertGreaterEqual(runner.skipped_similar, 1)
        self.assertIn("not described again: same scene as the previous description request",
                      runner.timeline_markdown())

    def test_a_too_short_quiet_period_is_warned_about(self):
        logs = []
        runner = _EventRunner(FrameSequenceCamera([occupancy_room()]), None, sample_interval=0.05,
                              log=logs.append, quiet_seconds=0.3)
        runner.run(duration=0.2)
        self.assertTrue(any("WARNING" in l and "--quiet-seconds" in l for l in logs), logs)

    def test_the_default_quiet_period_gives_no_warning(self):
        logs = []
        runner = _EventRunner(FrameSequenceCamera([occupancy_room()]), None, sample_interval=0.05,
                              log=logs.append)
        runner.run(duration=0.2)
        self.assertFalse(any("WARNING" in l for l in logs), logs)

    def test_presence_settings_reach_the_tracker(self):
        runner = _EventRunner(FrameSequenceCamera([occupancy_room()]), None,
                              presence_kwargs={"still_seconds": 9.0, "seated_ratio": 0.5})
        self.assertEqual(runner.session.presence.still_seconds, 9.0)
        self.assertEqual(runner.session.presence.seated_ratio, 0.5)

    def test_privacy_mode_still_reports_states_and_saves_no_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner, _, _ = run_states(client=ScenePerceiver(0.02), out_dir=tmp, save_snapshots=False)
            self.assertEqual(list(Path(tmp).glob("*.jpg")), [])
            self.assertTrue((Path(tmp) / "states.jsonl").exists())

    def test_viewer_shows_state_labels(self):
        state = ViewerState()
        runner, _, _ = run_states(client=None, viewer=state)
        page = render_page(state)
        self.assertIn("SEATED", page)
        self.assertIn("EXITED", page)



if __name__ == "__main__":
    unittest.main()
