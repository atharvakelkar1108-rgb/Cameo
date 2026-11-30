# Frozen copy of the PRE-occupancy presence tracker, used only to benchmark the new one against.
"""Presence detection (empty <-> occupied) with enter / leave events.

The event gate in video_pipeline.py answers "did the scene change since the
last caption?". Presence answers a different question: "is something in the
scene that is not part of the empty background?". It keeps a slowly adapting
background model of a 64x64 grayscale view and runs in about a millisecond,
with no neural network, so it is cheap enough for a Raspberry Pi.

Design notes
  * Hysteresis: ``enter_frames`` consecutive foreground frames are needed to
    become occupied and ``exit_frames`` consecutive quiet frames to become
    empty, so a single noisy frame does not flip the state.
  * Selective background update: pixels flagged as foreground are not
    absorbed while occupied, so a person who stands still stays "present".
  * A global change (``global_change_fraction`` of the frame, e.g. a light
    switched on, or the camera bumped) re-seeds the background and emits a
    ``background_reset`` event instead of a false "entered".
  * After ``static_adapt_seconds`` of continuous occupancy the foreground
    starts to be absorbed, so an object that was simply left in the scene
    eventually becomes background (and a "left" event fires). Set it to None
    to disable.
"""

import time

from PIL import Image, ImageFilter

GATE_SIZE = (64, 64)


def _gate_bytes(image):
    if not (image.mode == "L" and image.size == GATE_SIZE):
        image = (
            image.convert("L")
            .resize(GATE_SIZE, Image.Resampling.BILINEAR)
            .filter(ImageFilter.GaussianBlur(1.0))
        )
    return image.tobytes()


class PresenceTracker:
    def __init__(
        self,
        enter_fraction=0.02,
        exit_fraction=0.01,
        enter_frames=2,
        exit_frames=4,
        pixel_level=24,
        alpha_empty=0.05,
        alpha_occupied=0.01,
        alpha_foreground_empty=0.01,
        global_change_fraction=0.6,
        static_adapt_seconds=300.0,
    ):
        self.enter_fraction = enter_fraction
        self.exit_fraction = exit_fraction
        self.enter_frames = enter_frames
        self.exit_frames = exit_frames
        self.pixel_level = pixel_level
        self.alpha_empty = alpha_empty
        self.alpha_occupied = alpha_occupied
        self.alpha_foreground_empty = alpha_foreground_empty
        self.global_change_fraction = global_change_fraction
        self.static_adapt_seconds = static_adapt_seconds
        self.reset()

    def reset(self):
        self.background = None
        self.state = "empty"
        self.since = None
        self._enter_count = 0
        self._exit_count = 0
        self._run_start = None

    @property
    def occupied(self):
        return self.state == "occupied"

    def _result(self, fraction, event, now, event_since=None):
        return {
            "state": self.state,
            "occupied": self.occupied,
            "event": event,
            # When the entry / exit that produced this event began (the
            # first confirming frame), in the same time units as `now`.
            "event_since": event_since,
            "foreground_fraction": round(fraction, 4),
            "state_seconds": (
                round(now - self.since, 3) if self.since is not None else 0.0
            ),
        }

    def update(self, image, timestamp=None):
        now = time.monotonic() if timestamp is None else float(timestamp)
        pixels = _gate_bytes(image)

        if self.background is None:
            self.background = [float(p) for p in pixels]
            self.since = now
            return self._result(0.0, None, now)

        level = self.pixel_level
        background = self.background
        flags = [abs(p - b) >= level for p, b in zip(pixels, background)]
        fraction = sum(flags) / len(flags)

        if fraction >= self.global_change_fraction:
            self.background = [float(p) for p in pixels]
            self._enter_count = 0
            self._exit_count = 0
            if self.state == "occupied":
                self.state = "empty"
                self.since = now
            return self._result(fraction, "background_reset", now)

        event = None
        event_since = None
        if self.state == "empty":
            if fraction >= self.enter_fraction:
                if self._enter_count == 0:
                    self._run_start = now
                self._enter_count += 1
            else:
                self._enter_count = 0
            if self._enter_count >= self.enter_frames:
                self.state = "occupied"
                self.since = now
                self._enter_count = 0
                self._exit_count = 0
                event = "entered"
                event_since = self._run_start
        else:
            if fraction < self.exit_fraction:
                if self._exit_count == 0:
                    self._run_start = now
                self._exit_count += 1
            else:
                self._exit_count = 0
            if self._exit_count >= self.exit_frames:
                self.state = "empty"
                self.since = now
                self._exit_count = 0
                event = "left"
                event_since = self._run_start

        if self.state == "occupied":
            alpha_background = self.alpha_occupied
            adapt = (
                self.static_adapt_seconds is not None
                and now - self.since >= self.static_adapt_seconds
            )
            alpha_foreground = self.alpha_empty * 0.2 if adapt else 0.0
        else:
            alpha_background = self.alpha_empty
            alpha_foreground = self.alpha_foreground_empty

        self.background = [
            b + (alpha_foreground if flag else alpha_background) * (p - b)
            for p, b, flag in zip(pixels, background, flags)
        ]
        return self._result(fraction, event, now, event_since)
