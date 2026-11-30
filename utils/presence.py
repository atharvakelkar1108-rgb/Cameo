"""Occupancy tracking from a 64x64 grayscale view: no object detector needed.

States and the events emitted when they change
    empty --entered--> moving --stationary--> stationary --moving_again--> moving
    moving / stationary --left--> empty
plus ``background_reset`` when the room's lighting changed (the occupancy state is kept).

"Stationary" is occupied-but-still. When the occupant's silhouette is clearly shorter than it
was while moving (they were upright, now low), the ``stationary`` event carries
``posture="seated"``; otherwise ``"upright"`` (standing still) or ``"unknown"`` (not enough
information). This is an inference from the silhouette's height only: it does not recognise
people, chairs or poses, and it depends on the camera angle.

How it works (all at 64x64, using image operations in C, about 1/3 the cost of the pixel loops
this replaces)
  * a persistent EMPTY-ROOM background, never updated while someone is present, so a
    person who sits still stays "present" (the old design absorbed or forgot them);
  * foreground = pixels that differ from that background; motion = pixels that changed
    since the previous frame; the silhouette's height comes from row projections of the mask;
  * a lighting change is recognised only if a uniform brightness offset explains the whole
    difference on two consecutive still frames. A person who fills the frame is NOT mistaken
    for a lighting change;
  * leaving is detected when the foreground disappears, or when someone who had settled and
    then got up leaves only a small, still residue (for example a chair that was pulled out
    of place).

Assumptions and limits: the scene must be empty when the tracker starts; a lighting change
while someone is present can confuse it; it counts pixels, so a large pet or a moved object
looks like an occupant.
"""

import time
from collections import deque

from PIL import Image, ImageChops, ImageFilter, ImageStat

GATE_SIZE = (64, 64)
PIXELS = GATE_SIZE[0] * GATE_SIZE[1]
_ROW_THRESHOLD = int(255 * 0.05)         # a row/column counts as "occupied" above ~3 pixels


def _threshold_lut(level):
    return [255 if v >= level else 0 for v in range(256)]


def _shift_lut(offset):
    return [min(255, max(0, v + offset)) for v in range(256)]


def prepare_gate_image(image, blur_radius=1.0):
    """The 64x64 blurred grayscale view used by BOTH the frame-difference gate and the
    occupancy tracker (one implementation, so they cannot drift apart).

    Large frames are first shrunk with a fast integer box average while still in colour
    (3x fewer pixels to convert): about twice as fast as converting the full frame, and it
    changes the 64x64 result by about 0.2 gray levels on average (up to ~4 at sharp edges,
    ~8 with the blur switched off), far below the 24-level change threshold. Frames smaller
    than 256 px are processed exactly as before.
    """
    width, height = image.size
    factor = min(width, height) // 128
    if factor >= 2:
        image = image.reduce(factor)
    small = image.convert("L").resize(GATE_SIZE, Image.Resampling.BILINEAR)
    if blur_radius > 0:
        small = small.filter(ImageFilter.GaussianBlur(blur_radius))
    return small


def _prepare(image):
    if image.mode == "L" and image.size == GATE_SIZE:
        return image
    return prepare_gate_image(image)


def _extent(profile):
    """(first, last, centre) of the entries of a 64-value projection above the threshold."""
    hits = [i for i, v in enumerate(profile) if v >= _ROW_THRESHOLD]
    if not hits:
        return None
    return hits[0], hits[-1], sum(hits) / len(hits)


def _median(values):
    ordered = sorted(values)
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2


class PresenceTracker:
    def __init__(
        self,
        enter_fraction=0.02,
        exit_fraction=0.01,
        enter_frames=2,
        exit_frames=4,
        pixel_level=24,
        still_motion_fraction=0.01,
        move_motion_fraction=0.03,
        still_seconds=4.0,
        resume_frames=2,
        seated_ratio=0.75,
        residual_drop_ratio=0.4,
        residual_seconds=3.0,
        rebaseline_seconds=10.0,
        global_change_fraction=0.5,
        static_adapt_seconds=None,
        **_legacy,
    ):
        self.enter_fraction = enter_fraction
        self.exit_fraction = exit_fraction
        self.enter_frames = enter_frames
        self.exit_frames = exit_frames
        self.still_motion_fraction = still_motion_fraction
        self.move_motion_fraction = move_motion_fraction
        self.still_seconds = still_seconds
        self.resume_frames = resume_frames
        self.seated_ratio = seated_ratio
        self.residual_drop_ratio = residual_drop_ratio
        self.residual_seconds = residual_seconds
        self.rebaseline_seconds = rebaseline_seconds
        self.global_change_fraction = global_change_fraction
        self.static_adapt_seconds = static_adapt_seconds   # None: a stationary occupant stays
        self._lut = _threshold_lut(pixel_level)
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        self.background = None
        self.prev = None
        self.state = "empty"            # "empty" | "moving" | "stationary"
        self.since = None
        self.posture = None
        self._enter_count = self._exit_count = self._resume_count = 0
        self._run_start = self._exit_run_start = self._resume_start = None
        self._residual_since = None
        self._last_motion_t = None
        self._peak_area = 0.0
        self._occupant_area = None        # silhouette area when the occupant last settled
        self._moving_heights = deque(maxlen=60)
        self._recent_heights = deque(maxlen=16)        # (time, height) while occupied
        self._stationary_since = None
        self._last_refresh = None
        self._lighting_candidate = False

    @property
    def occupied(self):
        return self.state != "empty"

    @property
    def public_state(self):
        return "occupied" if self.occupied else "empty"

    def _result(self, now, area, motion, height, event=None, event_since=None, **extra):
        return {
            "state": self.public_state,
            "occupied": self.occupied,
            "activity": {"moving": "moving", "stationary": "stationary"}.get(self.state),
            "posture": self.posture if self.state == "stationary" else None,
            "event": event,
            "event_since": event_since,
            "foreground_fraction": round(area, 4),
            "motion_fraction": round(motion, 4),
            "height_fraction": None if height is None else round(height, 3),
            "state_seconds": round(now - self.since, 3) if self.since is not None else 0.0,
            **extra,
        }

    # --------------------------------------------------------------- features
    def _silhouette_height(self, mask, fg_pixels):
        if fg_pixels < self.enter_fraction * PIXELS * 0.5:
            return None
        rows = mask.resize((1, GATE_SIZE[1]), Image.Resampling.BOX).tobytes()
        extent = _extent(rows)
        if extent is None:
            return None
        return (extent[1] - extent[0] + 1) / GATE_SIZE[1]

    def _uniform_shift_explains(self, cur):
        """If a uniform brightness offset explains the difference, return it, else None."""
        offset = round(ImageStat.Stat(cur).mean[0] - ImageStat.Stat(self.background).mean[0])
        shifted = cur.point(_shift_lut(-offset))
        residual = ImageChops.difference(shifted, self.background).point(self._lut).histogram()[255]
        return offset if residual / PIXELS < self.enter_fraction else None

    def _maintain_background(self, cur, area, motion, now):
        """Keep the EMPTY-room model fresh. Called only while nothing is present."""
        if area >= self.exit_fraction:
            return
        offset = round(ImageStat.Stat(cur).mean[0] - ImageStat.Stat(self.background).mean[0])
        if offset and abs(offset) <= 20:                 # slow lighting drift
            self.background = self.background.point(_shift_lut(offset))
        if (motion < self.still_motion_fraction and self._last_refresh is not None
                and now - self._last_refresh >= self.rebaseline_seconds):
            self.background = cur                        # periodic refresh of the empty room
            self._last_refresh = now

    # ----------------------------------------------------------------- update
    def update(self, image, timestamp=None):
        now = time.monotonic() if timestamp is None else float(timestamp)
        cur = _prepare(image)
        if self.background is None:
            self.background, self.prev = cur, cur
            self.since = self._last_refresh = now
            return self._result(now, 0.0, 0.0, None)

        mask = ImageChops.difference(cur, self.background).point(self._lut)
        fg_pixels = mask.histogram()[255]
        area = fg_pixels / PIXELS
        motion = ImageChops.difference(cur, self.prev).point(self._lut).histogram()[255] / PIXELS
        self.prev = cur

        # A whole-frame change might be the lights, or a person who fills the frame. It is
        # accepted as a lighting change only if a uniform brightness offset explains the whole
        # difference on TWO consecutive frames with no movement in between: a person moving
        # in front of the camera never satisfies that.
        if area >= self.global_change_fraction:
            offset = self._uniform_shift_explains(cur)
            if offset is None:
                self._lighting_candidate = False
            elif self._lighting_candidate and motion < self.still_motion_fraction:
                self._lighting_candidate = False
                self.background = cur
                self._last_refresh = now
                self._enter_count = self._exit_count = 0
                return self._result(now, area, motion, None, "background_reset", None,
                                    lighting_offset=offset)
            else:
                self._lighting_candidate = True
        else:
            self._lighting_candidate = False

        height = self._silhouette_height(mask, fg_pixels)
        if self.state == "empty":
            return self._update_empty(cur, area, motion, height, now)
        return self._update_occupied(cur, area, motion, height, now)

    # ------------------------------------------------------------------ empty
    def _update_empty(self, cur, area, motion, height, now):
        if area >= self.enter_fraction:
            if self._enter_count == 0:
                self._run_start = now
            self._enter_count += 1
        else:
            self._enter_count = 0
        if self._enter_count >= self.enter_frames:
            self.state, self.since, self.posture = "moving", now, None
            self._enter_count = self._exit_count = self._resume_count = 0
            self._exit_run_start = self._residual_since = self._stationary_since = None
            self._last_motion_t = now
            self._peak_area = area
            self._occupant_area = None
            self._moving_heights.clear()
            self._recent_heights.clear()
            if height is not None:
                self._moving_heights.append(height)
            return self._result(now, area, motion, height, "entered", self._run_start)
        self._maintain_background(cur, area, motion, now)
        return self._result(now, area, motion, height)

    # --------------------------------------------------------------- occupied
    def _leave(self, cur, area, motion, height, now, since, residual):
        self.state, self.since, self.posture = "empty", now, None
        self._exit_count = self._enter_count = 0
        self._residual_since = self._stationary_since = None
        self._occupant_area = None
        if residual:
            self.background = cur           # what is left (a moved chair...) is the new normal
        self._last_refresh = now
        return self._result(now, area, motion, height, "left", since, residual=residual)

    def _update_occupied(self, cur, area, motion, height, now):
        self._peak_area = max(self._peak_area, area)
        if motion >= self.still_motion_fraction:
            self._last_motion_t = now

        # --- leaving: nothing left in view for a few frames ...
        if area < self.exit_fraction:
            if self._exit_count == 0:
                self._exit_run_start = now
            self._exit_count += 1
            if self._exit_count >= self.exit_frames:
                return self._leave(cur, area, motion, height, now, self._exit_run_start, False)
        else:
            self._exit_count = 0
            # ... or the occupant is gone and only a small, still residue remains (a chair
            # that was pulled out). This applies only to someone who had settled and then got
            # up: measured against THEIR silhouette, not against a transient peak such as
            # walking right up to the camera and then stepping back.
            if (self.state == "moving" and self._occupant_area is not None
                    and area < self.residual_drop_ratio * self._occupant_area
                    and motion < self.still_motion_fraction):
                if self._residual_since is None:
                    self._residual_since = now
                elif now - self._residual_since >= self.residual_seconds:
                    return self._leave(cur, area, motion, height, now, self._residual_since, True)
            else:
                self._residual_since = None

        if height is not None:
            self._recent_heights.append((now, height))
            if self.state == "moving" and motion >= self.still_motion_fraction:
                self._moving_heights.append(height)

        if self.state == "moving":
            if now - self._last_motion_t >= self.still_seconds and area >= self.exit_fraction:
                return self._become_stationary(area, motion, height, now)
        else:                                            # stationary
            if (self.static_adapt_seconds is not None and self._stationary_since is not None
                    and now - self._stationary_since >= self.static_adapt_seconds):
                return self._leave(cur, area, motion, height, now, self._stationary_since, True)
            if motion >= self.move_motion_fraction:
                if self._resume_count == 0:
                    self._resume_start = now
                self._resume_count += 1
                if self._resume_count >= self.resume_frames:
                    previous = self.posture
                    self.state, self.since, self.posture = "moving", now, None
                    self._resume_count = 0
                    self._last_motion_t = now
                    self._stationary_since = None
                    return self._result(now, area, motion, height, "moving_again",
                                        self._resume_start, from_posture=previous)
            else:
                self._resume_count = 0
        return self._result(now, area, motion, height)

    def _become_stationary(self, area, motion, height, now):
        window_start = self._last_motion_t
        still_heights = [h for t, h in self._recent_heights if t >= window_start]
        still_height = _median(still_heights) if still_heights else height
        posture, ratio = "unknown", None
        if still_height is not None and len(self._moving_heights) >= 3:
            reference = _median(sorted(self._moving_heights)[-5:])      # typical height while moving
            if reference > 0:
                ratio = still_height / reference
                posture = "seated" if ratio <= self.seated_ratio else "upright"
        self.state, self.since, self.posture = "stationary", now, posture
        self._stationary_since = now
        self._occupant_area = area
        self._resume_count = 0
        return self._result(now, area, motion, height, "stationary", window_start,
                            height_ratio=None if ratio is None else round(ratio, 2))
