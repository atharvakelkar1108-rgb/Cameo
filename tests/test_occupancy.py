"""Occupancy states (ENTERED / STATIONARY / SEATED / MOVING AGAIN / LEFT) from silhouettes."""

import statistics
import sys
import time
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.presence import PresenceTracker  # noqa: E402
from utils.video_pipeline import VideoSession  # noqa: E402


def room(person=None, extra=None):
    """640x480 room with some furniture, optionally a dark 'person' box."""
    image = Image.new("RGB", (640, 480), (120, 120, 122))
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 380, 640, 480], fill=(95, 90, 85))
    draw.rectangle([450, 40, 600, 160], fill=(150, 150, 140))
    if extra:
        draw.rectangle(extra, fill=(70, 50, 40))
    if person:
        draw.rectangle(person, fill=(35, 40, 55))
    return image


WALK_IN = [(x, 100, x + 170, 470) for x in range(0, 300, 60)]       # tall, moving right
WALK_OUT = [(x, 100, x + 170, 470) for x in range(300, 640, 80)]
STAND = (300, 100, 470, 470)                                         # same height as walking
SIT = (300, 260, 520, 470)                                           # lower silhouette
BIG = (60, 0, 640, 480)                                              # covers ~90% of the frame


def run(script, step=0.5, tracker=None):
    """script: list of (image_or_box, frames). Returns (events, last_result, tracker)."""
    tracker = tracker or PresenceTracker()
    events, t, last = [], 0.0, None
    for item, frames in script:
        for _ in range(frames):
            image = item if isinstance(item, Image.Image) else room(item)
            last = tracker.update(image, t)
            if last["event"]:
                events.append((t, last["event"], last))
            t += step
    return events, last, tracker


def names(events):
    return [name for _, name, _ in events]


def walk(boxes):
    return [(box, 1) for box in boxes]


class OccupancyStatesTests(unittest.TestCase):
    def test_the_reported_sequence_enter_sit_stay_leave(self):
        # The exact case that was mislabelled "ENTERED" twice.
        events, last, _ = run([
            (room(), 6), *walk(WALK_IN), (SIT, 24), (BIG, 1), *walk(WALK_OUT), (room(), 10)])
        self.assertEqual(names(events), ["entered", "stationary", "moving_again", "left"])
        stationary = events[1][2]
        self.assertEqual(stationary["posture"], "seated")
        self.assertLess(stationary["height_ratio"], 0.75)
        self.assertEqual(events[2][2]["from_posture"], "seated")
        self.assertEqual(last["state"], "empty")

    def test_standing_still_is_upright_not_seated(self):
        events, _, _ = run([(room(), 6), *walk(WALK_IN), (STAND, 16), *walk(WALK_OUT), (room(), 10)])
        self.assertEqual(names(events), ["entered", "stationary", "moving_again", "left"])
        self.assertEqual(events[1][2]["posture"], "upright")

    def test_entering_already_still_gives_unknown_posture(self):
        # never seen moving -> not enough information to compare heights
        events, _, _ = run([(room(), 6), (SIT, 16)])
        self.assertEqual(names(events)[0], "entered")
        stationary = [e for e in events if e[1] == "stationary"]
        if stationary:
            self.assertEqual(stationary[0][2]["posture"], "unknown")

    def test_a_short_pause_is_not_stationary(self):
        events, _, _ = run([(room(), 6), *walk(WALK_IN), (STAND, 4), *walk(WALK_OUT), (room(), 10)])
        self.assertNotIn("stationary", names(events))           # only 2 s still (< 4 s)

    def test_stationary_after_the_configured_still_time(self):
        events, _, _ = run([(room(), 6), *walk(WALK_IN), (STAND, 16)],
                           tracker=PresenceTracker(still_seconds=2.0))
        entered_at = events[0][0]
        stationary_at = [t for t, n, _ in events if n == "stationary"][0]
        self.assertLess(stationary_at - entered_at, 8)

    def test_fidgeting_while_seated_does_not_break_the_stationary_state(self):
        small_moves = [(300 + (i % 2) * 6, 262, 520 + (i % 2) * 6, 470) for i in range(30)]
        events, last, _ = run([(room(), 6), *walk(WALK_IN), (SIT, 12), *walk(small_moves)])
        self.assertEqual(names(events), ["entered", "stationary"])
        self.assertEqual(last["activity"], "stationary")

    def test_sitting_for_a_long_time_stays_present_and_leaves_exactly_once(self):
        events, last, _ = run([
            (room(), 6), *walk(WALK_IN), (SIT, 400), *walk(WALK_OUT), (room(), 10)])
        self.assertEqual(names(events).count("entered"), 1)
        self.assertEqual(names(events).count("left"), 1)
        self.assertEqual(names(events)[-1], "left")

    def test_person_covering_most_of_the_frame_is_not_mistaken_for_lighting(self):
        events, _, _ = run([(room(), 6), *walk(WALK_IN), (BIG, 6), *walk(WALK_OUT), (room(), 10)])
        self.assertNotIn("background_reset", names(events))
        self.assertEqual(names(events).count("entered"), 1)
        self.assertEqual(names(events)[-1], "left")

    def test_no_phantom_entered_when_the_person_leaves(self):
        # the old tracker reported ENTERED again while the person walked OUT
        events, _, _ = run([
            (room(), 6), *walk(WALK_IN), (SIT, 20), (BIG, 1), *walk(WALK_OUT), (room(), 10)])
        self.assertEqual(names(events).count("entered"), 1)

    def test_moved_chair_residue_still_ends_the_occupancy(self):
        moved_chair = room(extra=(380, 300, 470, 470))
        events, last, _ = run([
            (room(), 6), *walk(WALK_IN), (SIT, 14), (BIG, 1), *walk(WALK_OUT), (moved_chair, 14)])
        self.assertEqual(names(events)[-1], "left")
        self.assertTrue(events[-1][2]["residual"])
        self.assertEqual(last["state"], "empty")

    def test_after_a_residual_exit_the_new_room_is_the_baseline(self):
        moved_chair = room(extra=(380, 300, 470, 470))
        events, _, _ = run([
            (room(), 6), *walk(WALK_IN), (SIT, 14), (BIG, 1), *walk(WALK_OUT),
            (moved_chair, 20), (moved_chair, 20)])
        self.assertEqual(names(events).count("left"), 1)
        self.assertEqual(names(events).count("entered"), 1)    # no phantom entry afterwards

    def test_lights_changing_in_an_empty_room_is_a_reset_not_an_entry(self):
        dark = Image.eval(room(), lambda v: int(v * 0.45))
        events, last, _ = run([(room(), 6), (dark, 6)])
        self.assertEqual(names(events), ["background_reset"])
        self.assertEqual(last["state"], "empty")

    def test_a_moving_person_near_the_camera_never_resets_the_background(self):
        zigzag = [(40 + (i * 53) % 150, 0, 640 - (i * 31) % 60, 480) for i in range(14)]
        events, _, _ = run([(room(), 6), *walk(WALK_IN), *walk(zigzag), (SIT, 8)])
        self.assertNotIn("background_reset", names(events))
        self.assertNotIn("left", names(events))

    def test_seated_ratio_is_configurable(self):
        strict = PresenceTracker(seated_ratio=0.5)       # only a very low profile counts
        events, _, _ = run([(room(), 6), *walk(WALK_IN), (SIT, 16)], tracker=strict)
        stationary = [e for e in events if e[1] == "stationary"][0]
        self.assertEqual(stationary[2]["posture"], "upright")

    def test_result_keeps_the_old_keys_and_adds_the_new_ones(self):
        _, last, _ = run([(room(), 6), *walk(WALK_IN), (SIT, 14)])
        for key in ("state", "occupied", "event", "event_since", "foreground_fraction",
                    "state_seconds", "activity", "posture", "motion_fraction", "height_fraction"):
            self.assertIn(key, last)
        self.assertEqual(last["state"], "occupied")      # public state stays occupied/empty

    def test_reset_returns_to_a_clean_empty_state(self):
        _, _, tracker = run([(room(), 6), *walk(WALK_IN), (SIT, 14)])
        tracker.reset()
        self.assertEqual(tracker.public_state, "empty")
        self.assertIsNone(tracker.background)


class OccupancyInSessionTests(unittest.TestCase):
    def test_session_exposes_the_new_activity_and_posture_fields(self):
        session = VideoSession()
        t, last = 0.0, None
        for item, frames in [(room(), 6), *walk(WALK_IN), (SIT, 14)]:
            for _ in range(frames):
                image = item if isinstance(item, Image.Image) else room(item)
                last = session.analyze_frame(image, now=100 + t, timestamp_seconds=t)
                t += 0.5
        self.assertEqual(last["presence"]["activity"], "stationary")
        self.assertEqual(last["presence"]["posture"], "seated")

    def test_stationary_and_moving_again_do_not_trigger_captions_by_themselves(self):
        # they are state information; only entered/left feed the caption trigger
        session = VideoSession()
        reasons, t = set(), 0.0
        for item, frames in [(room(), 6), *walk(WALK_IN), (SIT, 14), *walk(WALK_OUT), (room(), 8)]:
            for _ in range(frames):
                image = item if isinstance(item, Image.Image) else room(item)
                decision = session.analyze_frame(image, now=100 + t, timestamp_seconds=t)
                if decision["should_infer"]:
                    reasons.add(decision["reason"])
                    session.record_inference(image, 100 + t, 10, "m", "x", None, t)
                t += 0.5
        self.assertNotIn("presence_stationary", reasons)
        self.assertNotIn("presence_moving_again", reasons)


class DetectorLatencyTests(unittest.TestCase):
    """The occupancy layer must not make the detector slower than what it replaced."""

    def _frames(self):
        script = [(room(), 8), *walk(WALK_IN), (SIT, 20), *walk(WALK_OUT), (room(), 8)]
        return [item if isinstance(item, Image.Image) else room(item)
                for item, n in script for _ in range(n)]

    def test_tracker_update_is_fast_and_not_slower_than_the_old_implementation(self):
        import importlib.util
        old_path = Path(__file__).resolve().parent / "legacy_presence.py"
        spec = importlib.util.spec_from_file_location("legacy_presence", old_path)
        legacy = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(legacy)
        frames = [VideoSession._small_grayscale(f) for f in self._frames()]

        def per_frame_ms(factory, repeats=12):
            samples = []
            for _ in range(repeats):
                tracker, t = factory(), 0.0
                started = time.perf_counter()
                for frame in frames:
                    tracker.update(frame, t)
                    t += 0.5
                samples.append((time.perf_counter() - started) / len(frames) * 1000)
            return statistics.median(samples)

        new_ms = per_frame_ms(PresenceTracker)
        old_ms = per_frame_ms(legacy.PresenceTracker)
        print(f"\n  tracker update: new {new_ms:.3f} ms vs old {old_ms:.3f} ms per frame")
        self.assertLess(new_ms, old_ms * 1.1, (new_ms, old_ms))   # not slower than before
        self.assertLess(new_ms, 3.0)                              # sanity bound on any machine


class GatePreparationTests(unittest.TestCase):
    """The shared 64x64 preparation step must stay faithful to the original definition."""

    @staticmethod
    def exact(image, blur=1.0):
        from PIL import ImageFilter
        small = image.convert("L").resize((64, 64), Image.Resampling.BILINEAR)
        return small.filter(ImageFilter.GaussianBlur(blur)) if blur > 0 else small

    def test_output_is_a_64x64_grayscale_image(self):
        from utils.presence import prepare_gate_image
        out = prepare_gate_image(room())
        self.assertEqual((out.size, out.mode), ((64, 64), "L"))

    def test_small_frames_are_processed_exactly_as_before(self):
        from PIL import ImageChops
        from utils.presence import prepare_gate_image
        small = room().resize((100, 80))
        diff = ImageChops.difference(prepare_gate_image(small), self.exact(small))
        self.assertEqual(diff.getextrema(), (0, 0))

    def test_large_frames_differ_from_the_exact_result_by_almost_nothing(self):
        from PIL import ImageChops, ImageStat
        from utils.presence import prepare_gate_image
        for size in ((640, 480), (1280, 720), (1920, 1080)):
            frame = room(SIT).resize(size)          # includes sharp silhouette edges
            diff = ImageChops.difference(prepare_gate_image(frame), self.exact(frame))
            self.assertLessEqual(diff.getextrema()[1], 6, size)      # << the 24-level threshold
            self.assertLess(ImageStat.Stat(diff).mean[0], 0.4, size)

    def test_the_gate_and_the_tracker_share_one_implementation(self):
        from PIL import ImageChops
        from utils.presence import prepare_gate_image
        frame = room(SIT)
        diff = ImageChops.difference(VideoSession._small_grayscale(frame), prepare_gate_image(frame))
        self.assertEqual(diff.getextrema(), (0, 0))

    def test_the_blur_setting_is_honoured(self):
        from PIL import ImageChops
        from utils import video_pipeline
        from unittest.mock import patch
        frame = room(SIT)
        blurred = VideoSession._small_grayscale(frame)
        with patch.object(video_pipeline, "GATE_BLUR_RADIUS", 0):
            sharp = VideoSession._small_grayscale(frame)
        self.assertNotEqual(ImageChops.difference(blurred, sharp).getextrema(), (0, 0))
        # with blur off the result matches the unblurred exact conversion (within the tiny
        # difference of the fast pre-shrink), so the setting really reached the function
        self.assertLessEqual(ImageChops.difference(sharp, self.exact(frame, blur=0)).getextrema()[1], 10)


if __name__ == "__main__":
    unittest.main()
