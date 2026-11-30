import random
import sys
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.presence import PresenceTracker  # noqa: E402
from utils.video_pipeline import VideoSession  # noqa: E402


def scene(object_fraction=0.0, seed=0, noise=3, gray=120):
    rng = random.Random(seed)
    image = Image.new("RGB", (640, 480), (gray,) * 3)
    pixels = image.load()
    for _ in range(6000):
        x, y = rng.randrange(640), rng.randrange(480)
        value = gray + rng.randint(-noise, noise)
        pixels[x, y] = (value,) * 3
    if object_fraction:
        side = (object_fraction * 640 * 480) ** 0.5
        ImageDraw.Draw(image).rectangle(
            [640 - side - 20, 240 - side / 2, 620, 240 + side / 2],
            fill=(30, 30, 30),
        )
    return image


def feed(tracker, frames, start=0.0, step=0.5):
    events, last = [], None
    for index, frame in enumerate(frames):
        last = tracker.update(frame, start + index * step)
        if last["event"]:
            events.append((index, last["event"]))
    return events, last


class PresenceTrackerTests(unittest.TestCase):
    def test_empty_scene_with_noise_stays_empty(self):
        tracker = PresenceTracker()
        events, last = feed(tracker, [scene(0, seed=i, noise=6) for i in range(20)])
        self.assertEqual(events, [])
        self.assertEqual(last["state"], "empty")

    def test_entry_then_exit_emits_one_event_each(self):
        tracker = PresenceTracker()
        frames = (
            [scene(0, seed=i) for i in range(5)]
            + [scene(0.06, seed=10 + i) for i in range(8)]
            + [scene(0, seed=30 + i) for i in range(8)]
        )
        events, last = feed(tracker, frames)
        self.assertEqual([name for _, name in events], ["entered", "left"])
        # entered needs 2 confirming frames, left needs 4 quiet frames
        self.assertEqual(events[0][0], 6)
        self.assertEqual(events[1][0], 16)
        self.assertEqual(last["state"], "empty")

    def test_small_object_is_detected(self):
        tracker = PresenceTracker()
        frames = [scene(0, seed=i) for i in range(4)] + [
            scene(0.03, seed=20 + i) for i in range(4)
        ]
        events, _ = feed(tracker, frames)
        self.assertEqual([name for _, name in events], ["entered"])

    def test_single_noisy_frame_does_not_trigger(self):
        tracker = PresenceTracker()
        frames = (
            [scene(0, seed=i) for i in range(4)]
            + [scene(0.06, seed=50)]            # one-frame blip
            + [scene(0, seed=60 + i) for i in range(6)]
        )
        events, _ = feed(tracker, frames)
        self.assertEqual(events, [])

    def test_stationary_person_stays_present(self):
        tracker = PresenceTracker()
        frames = [scene(0, seed=i) for i in range(4)] + [
            scene(0.08, seed=20 + i) for i in range(120)
        ]
        events, last = feed(tracker, frames)
        # present the whole time; settling is reported once as "stationary"
        self.assertEqual([name for _, name in events], ["entered", "stationary"])
        self.assertEqual(last["state"], "occupied")
        self.assertEqual(last["activity"], "stationary")

    def test_lights_switching_resets_background_without_false_entry(self):
        tracker = PresenceTracker()
        frames = (
            [scene(0, seed=i, gray=120) for i in range(5)]
            + [scene(0, seed=20 + i, gray=200) for i in range(8)]   # lights on
        )
        events, last = feed(tracker, frames)
        names = [name for _, name in events]
        self.assertIn("background_reset", names)
        self.assertNotIn("entered", names)
        self.assertEqual(last["state"], "empty")

    def test_slow_lighting_drift_is_followed(self):
        tracker = PresenceTracker()
        frames = [scene(0, seed=i, gray=100 + i // 2) for i in range(60)]
        events, last = feed(tracker, frames)
        self.assertEqual(events, [])
        self.assertEqual(last["state"], "empty")

    def test_left_behind_object_is_eventually_absorbed(self):
        tracker = PresenceTracker(static_adapt_seconds=20.0)
        frames = [scene(0, seed=i) for i in range(4)] + [
            scene(0.08, seed=20 + i) for i in range(400)
        ]
        events, last = feed(tracker, frames, step=0.5)
        names = [name for _, name in events]
        self.assertEqual(names[:3], ["entered", "stationary", "left"])
        self.assertEqual(last["state"], "empty")


class PresenceInSessionTests(unittest.TestCase):
    def test_entry_triggers_inference_even_for_small_object(self):
        # A small, low-change object: the frame-difference gate alone may stay
        # below threshold, but presence must still request a caption.
        session = VideoSession()
        empty = scene(0, seed=1)
        session.analyze_frame(empty, now=100.0, timestamp_seconds=0.0)
        session.record_inference(empty, 100.0, 1000, "quantized",
                                 "An empty room.", None, 0.0)
        reasons = []
        for index in range(1, 6):
            decision = session.analyze_frame(
                scene(0.03, seed=40 + index),
                now=100.0 + index * 0.5,
                timestamp_seconds=index * 0.5,
            )
            reasons.append((decision["reason"], decision["presence"]["event"]))
            if decision["should_infer"]:
                break
        self.assertTrue(
            any(r in ("presence_entered", "scene_change", "uncertain_event")
                for r, _ in reasons),
            reasons,
        )

    def test_presence_inference_can_be_disabled(self):
        session = VideoSession(settings={"presence_infer": False})
        empty = scene(0, seed=1)
        session.analyze_frame(empty, now=100.0, timestamp_seconds=0.0)
        session.record_inference(empty, 100.0, 1000, "quantized", "x", None, 0.0)
        reasons = set()
        for index in range(1, 6):
            decision = session.analyze_frame(
                scene(0.03, seed=40 + index), now=100.0 + index * 0.5,
                timestamp_seconds=index * 0.5,
            )
            reasons.add(decision["reason"])
        self.assertNotIn("presence_entered", reasons)

    def test_decisions_carry_presence_info(self):
        session = VideoSession()
        first = session.analyze_frame(scene(0, seed=1), now=1.0)
        second = session.analyze_frame(scene(0, seed=2), now=2.0)
        self.assertIn("presence", first)
        self.assertIn("presence", second)
        self.assertEqual(second["presence"]["state"], "empty")


if __name__ == "__main__":
    unittest.main()


class PresenceRecoveryTests(unittest.TestCase):
    def _session_with_buffered_frame(self):
        session = VideoSession()
        empty = scene(0, seed=1)
        session.analyze_frame(empty, now=100.0, timestamp_seconds=0.0)
        session.record_inference(empty, 100.0, 1000, "quantized", "x", None, 0.0)
        # A small, gate-missed change gets buffered as a possible missed event.
        session._buffer_skipped_frame(
            scene(0.03, seed=3),
            1.5,
            101.5,
            {"event_value": 0.9, "effective_threshold": 1.0,
             "audio_visual_verified": False, "query_relevance": 0.0},
            None,
        )
        return session

    def test_presence_caption_discards_buffered_duplicates(self):
        session = self._session_with_buffered_frame()
        self.assertEqual(len(session.buffered_frames), 1)
        self.assertIsNone(
            session.recovery_candidate_for("presence_entered", now=102.0,
                                           current_timestamp_seconds=2.0)
        )
        self.assertEqual(len(session.buffered_frames), 0)

    def test_other_reasons_still_recover_buffered_frames(self):
        session = self._session_with_buffered_frame()
        recovered = session.recovery_candidate_for(
            "scene_change", now=102.0, current_timestamp_seconds=2.0
        )
        self.assertIsNotNone(recovered)

    def test_entry_already_captioned_by_the_gate_is_not_captioned_twice(self):
        session = VideoSession()
        empty = scene(0, seed=1)
        session.analyze_frame(empty, now=100.0, timestamp_seconds=0.0)
        session.record_inference(empty, 100.0, 1000, "quantized", "x", None, 0.0)
        inferred = []
        for index in range(1, 9):
            ts = index * 0.5
            frame = scene(0.06, seed=50 + index)
            decision = session.analyze_frame(frame, now=100.0 + ts,
                                             timestamp_seconds=ts)
            if decision["should_infer"]:
                inferred.append(decision["reason"])
                session.record_inference(frame, 100.0 + ts, 1000, "quantized",
                                         "A person stands there.", None, ts)
        # One caption for the entry (from the gate), not a second one from presence.
        self.assertEqual(len(inferred), 1, inferred)
        self.assertNotIn("presence_entered", inferred)


class ChangeFromReferenceTests(unittest.TestCase):
    def test_without_reference_everything_counts_as_change(self):
        self.assertTrue(VideoSession().is_change_from_reference(scene(0, seed=1)))

    def test_same_scene_is_not_a_change_but_a_new_object_is(self):
        session = VideoSession()
        empty = scene(0, seed=1)
        session.record_inference(empty, 1.0, 100, "m", "An empty room.", None, 0.0)
        self.assertFalse(session.is_change_from_reference(scene(0, seed=2)))
        self.assertTrue(session.is_change_from_reference(scene(0.10, seed=3)))
