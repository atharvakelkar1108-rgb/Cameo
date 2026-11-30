"""Camera -> event detection -> captions, for the Raspberry Pi camera module.

The web app takes frames from the *browser's* webcam, which cannot see the
ribbon-cable camera module. This runner reads the camera directly and uses the
same event logic as the app (frame-difference gate + presence detection in
``VideoSession``).

Two stages with very different speeds:

1. DETECTION (milliseconds): every sampled frame goes through the gate. When
   something changes (a person enters or leaves, an object appears, the lights
   change) an EVENT is logged immediately, with a snapshot, and the detector's
   reference frame advances, so the next change is a separate event.
2. CAPTIONING (seconds to minutes on a Pi 3): the newest event frame is sent to
   llama-server in a background thread. If more events arrive while a caption is
   running, they are all still detected and logged; only the newest one is
   captioned (one-slot queue).

``client=None`` (detect-only mode) runs stage 1 alone: instant event detection
with no model, no llama-server and almost no memory.

Periodic "heartbeat" events are off by default.
"""

import html
import json
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from typing import Optional

from PIL import Image, ImageChops, ImageStat

from utils.captioning import (
    CAPTION_PROMPT,
    CAPTION_RETRY_PROMPT,
    FALLBACK_CAPTION,
    clean_caption,
    is_caption,
)
from utils.llamacpp_backend import LlamaCppError
from utils.presence import PresenceTracker
from utils.video_pipeline import VideoSession


@dataclass
class Job:
    image: Image.Image
    timestamp: float
    reason: str
    detection_index: int
    snapshot: Optional[str] = None
    presence_state: str = ""
    kind: str = "event"          # "baseline" | "event" | "activity"


REASON_TEXT = {
    "initial_frame": "baseline frame (watching started)",
    "scene_change": "scene change",
    "uncertain_event": "possible change",
    "presence_entered": "something ENTERED",
    "presence_left": "something LEFT",
    "audio_visual_event": "audio-visual event",
    "heartbeat": "periodic check",
    "activity_started": "ACTIVITY started",
    "activity_ended": "ACTIVITY ended",
}


# ------------------------------------------------------------------- viewer
class ViewerState:
    """Thread-safe data shown by the status page."""

    def __init__(self, max_events=50, show_frame=True):
        self.show_frame = show_frame
        self._lock = threading.Lock()
        self._events = deque(maxlen=max_events)
        self._detections = deque(maxlen=max_events)
        self._frame = None
        self._frame_at = -1e9
        self._status = {"state": "starting"}

    def set_frame(self, image, now, min_interval=0.5, max_side=480):
        if not self.show_frame or now - self._frame_at < min_interval:
            return          # privacy mode: the live frame is never kept or served
        small = image.copy()
        small.thumbnail((max_side, max_side))
        buffer = BytesIO()
        small.convert("RGB").save(buffer, format="JPEG", quality=70)
        with self._lock:
            self._frame, self._frame_at = buffer.getvalue(), now

    def add_event(self, event):
        with self._lock:
            self._events.appendleft(event)

    def add_detection(self, detection):
        with self._lock:
            self._detections.appendleft(detection)

    def detections_snapshot(self):
        with self._lock:
            return list(self._detections)

    def set_status(self, **values):
        with self._lock:
            self._status.update(values)

    def snapshot(self):
        with self._lock:
            return self._frame, list(self._events), dict(self._status)


def render_page(state):
    _, events, status = state.snapshot()
    detections = state.detections_snapshot()
    detection_rows = "".join(
        "<tr><td>{n}</td><td>{t}</td><td>{what}</td><td>{strength}</td></tr>".format(
            n=html.escape(str(d.get("index", ""))),
            t=html.escape(str(d.get("wall_time", ""))[-8:]),
            what=html.escape(d.get("label") or REASON_TEXT.get(d.get("reason"), str(d.get("reason", "")))),
            strength=html.escape(
                f"{d['strength']:.1f}x" if d.get("strength") is not None else ""
            ),
        )
        for d in detections[:25]
    )
    caption_rows = "".join(
        "<tr><td>{n}</td><td>{t}</td><td>{caption}</td><td>{lat}</td></tr>".format(
            n=html.escape(str(e.get("detection", ""))),
            t=html.escape(str(e.get("wall_time", ""))[-8:]),
            caption=html.escape(str(e.get("error") or e.get("caption", ""))),
            lat=html.escape(
                f"{e['latency_ms'] / 1000:.0f} s" if e.get("latency_ms") else ""
            ),
        )
        for e in events[:25]
    )
    status_text = html.escape(
        " | ".join(f"{k}: {v}" for k, v in status.items())
    )
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<meta http-equiv='refresh' content='2'>"
        "<title>Cameo camera events</title>"
        "<style>body{font-family:sans-serif;margin:16px;max-width:900px}"
        "img{max-width:100%;border:1px solid #888}"
        "td,th{padding:4px 10px;text-align:left;border-bottom:1px solid #ddd}"
        "</style></head><body><h2>Cameo camera events</h2>"
        f"<p>{status_text}</p>"
        + ("<img src='/frame.jpg' alt='latest frame'>" if state.snapshot()[0]
           else "<p><i>(live frame not shown: privacy mode or no frame yet)</i></p>")
        + 
        "<h3>Events detected (instant)</h3><table><tr><th>#</th><th>time</th>"
        f"<th>what</th><th>strength</th></tr>{detection_rows}</table>"
        "<h3>Captions (arrive later)</h3><table><tr><th>event #</th><th>time</th>"
        f"<th>caption</th><th>took</th></tr>{caption_rows}</table></body></html>"
    )


def make_viewer_server(state, host="127.0.0.1", port=8000):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, status, content_type, body):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            frame, events, status = state.snapshot()
            if path in ("/", "/index.html"):
                self._send(200, "text/html; charset=utf-8", render_page(state).encode())
            elif path == "/frame.jpg" and frame:
                self._send(200, "image/jpeg", frame)
            elif path == "/events.json":
                self._send(200, "application/json", json.dumps(events).encode())
            elif path == "/detections.json":
                self._send(200, "application/json",
                           json.dumps(state.detections_snapshot()).encode())
            elif path == "/status.json":
                self._send(200, "application/json", json.dumps(status).encode())
            else:
                self._send(404, "text/plain", b"not found")

    server = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


STATE_EVENTS = ("entered", "stationary", "moving_again", "left", "background_reset")


def state_label(event, presence):
    """Human-readable label for an occupancy event. SEATED is an inference from the
    silhouette's height only (see utils/presence.py)."""
    if event == "entered":
        return "ENTERED (someone or something came into view)"
    if event == "stationary":
        posture, ratio = presence.get("posture"), presence.get("height_ratio")
        if posture == "seated":
            detail = f"silhouette {ratio:.0%} of its height while moving" if ratio else "lower profile"
            return f"SEATED (stationary; {detail})"
        if posture == "upright":
            return "STATIONARY (standing still)"
        return "STATIONARY (not moving)"
    if event == "moving_again":
        return ("GOT UP / MOVING AGAIN" if presence.get("from_posture") == "seated"
                else "MOVING AGAIN")
    if event == "left":
        return ("EXITED (occupant gone; something in the scene was moved)"
                if presence.get("residual") else "EXITED (room is empty again)")
    if event == "background_reset":
        return "LIGHTING CHANGE (background re-learned)"
    return event


def short_state(record):
    """Short name of a logged state record, for activity summaries."""
    event = record["event"]
    if event == "stationary":
        return "SEATED" if record.get("posture") == "seated" else "STATIONARY"
    return {"entered": "ENTERED", "moving_again": "MOVING AGAIN", "left": "EXITED",
            "background_reset": "LIGHTING CHANGE"}.get(event, event.upper())


# ---------------------------------------------------------------- activity
class ActivityTracker:
    """Groups a burst of detected changes into ONE activity episode.

    A person walking about produces a detected change every half second. Logging each
    one buries the useful information, so consecutive changes are merged: an activity
    starts at the first change and ends when nothing has changed for ``quiet_seconds``.
    A very long activity is reported as "ongoing" every ``max_seconds``.
    """

    def __init__(self, quiet_seconds=3.0, max_seconds=60.0):
        self.quiet_seconds = quiet_seconds
        self.max_seconds = max_seconds
        self.active = False
        self.count = 0
        self.index = 0

    def on_detection(self, t, strength, reason):
        """Feed one detected change. Returns a 'started' record for the first one."""
        strength = strength or 0.0
        if not self.active:
            self.active = True
            self.count += 1
            self.index = self.count
            self.start_t = self.last_t = t
            self.changes = 1
            self.peak = strength
            self.reasons = [reason]
            self.described_at = None
            return {"event": "started", "index": self.index, "t": t,
                    "strength": strength, "reason": reason}
        self.last_t = t
        self.changes += 1
        self.peak = max(self.peak, strength)
        self.reasons.append(reason)
        return None

    def _record(self, event):
        return {
            "event": event, "index": self.index, "start_t": self.start_t,
            "end_t": self.last_t, "duration": self.last_t - self.start_t,
            "changes": self.changes, "peak": self.peak,
            "presence_events": [r for r in self.reasons if r.startswith("presence_")],
        }

    def tick(self, t):
        """Call every frame. Returns an 'ended' or 'ongoing' record when due."""
        if not self.active:
            return None
        if t - self.last_t >= self.quiet_seconds:
            self.active = False
            return self._record("ended")
        since = self.described_at if self.described_at is not None else self.start_t
        if t - since >= self.max_seconds:
            self.described_at = t
            return self._record("ongoing")
        return None

    def close(self):
        """End any open activity (when the run is stopped)."""
        if not self.active:
            return None
        self.active = False
        record = self._record("ended")
        record["stopped"] = True
        return record


# ------------------------------------------------------------------- runner
class EventRunner:
    def __init__(
        self,
        camera,
        client=None,
        out_dir=None,
        sample_interval=0.5,
        heartbeat_captions=False,
        presence_infer=True,
        max_new_tokens=48,
        viewer=None,
        session=None,
        clock=time.monotonic,
        sleep=time.sleep,
        log=print,
        error_backoff=3.0,
        join_timeout=120.0,
        save_snapshots=True,
        group_activity=True,
        quiet_seconds=3.0,
        max_activity_seconds=60.0,
        caption_at="end",
        verbose_events=False,
        presence_kwargs=None,
        dedupe_fraction=0.02,
    ):
        if caption_at not in ("end", "start", "both"):
            raise ValueError("caption_at must be 'end', 'start' or 'both'")
        self.camera = camera
        self.group_activity = group_activity
        self.caption_at = caption_at
        self.verbose_events = verbose_events
        self.tracker = ActivityTracker(quiet_seconds, max_activity_seconds)
        self.activity_log = []      # finished activity episodes
        self._activity_start_wall = {}
        self.save_snapshots = save_snapshots
        self.client = client
        self.captioning = client is not None
        self.out_dir = Path(out_dir) if out_dir else None
        if self.out_dir:
            self.out_dir.mkdir(parents=True, exist_ok=True)
        self.sample_interval = sample_interval
        self.heartbeat_captions = heartbeat_captions
        self.max_new_tokens = max_new_tokens
        self.viewer = viewer
        self.clock, self.sleep, self.log = clock, sleep, log
        self.error_backoff = error_backoff
        self.join_timeout = join_timeout
        self.session = session or VideoSession(
            settings={"task": "caption", "presence_infer": presence_infer}
        )
        if presence_kwargs and session is None:
            self.session.presence = PresenceTracker(**presence_kwargs)
        self.dedupe_fraction = dedupe_fraction
        self.state_log = []         # occupancy events: entered / stationary / moving_again / left
        self._last_submitted_gray = None
        self._skipped = {}          # (kind, index) -> why it was not described
        self.skipped_similar = 0

        self._session_lock = threading.Lock()
        self._cond = threading.Condition()
        self._pending: Optional[Job] = None
        self._busy = False
        self._stop = False
        self._caption_started_at = None

        self.events = []            # finished captions
        self.detection_log = []     # every detected event
        self.frames = 0
        self.frames_while_busy = 0
        self.captions = 0
        self.errors = 0
        self.dropped_pending = 0
        self._dropped_since_caption = 0
        self._latencies = []
        self._start = None
        self._end = None
        self._detector_total_ms = 0.0
        self._detector_max_ms = 0.0
        self._last_frame = None
        self._last_presence = {}

    # ----------------------------------------------------------- captioning
    def _caption(self, image):
        raw = self.client.generate_text(image, CAPTION_PROMPT, self.max_new_tokens)
        answer = clean_caption(raw)
        if not is_caption(answer):
            raw = self.client.generate_text(
                image, CAPTION_RETRY_PROMPT, self.max_new_tokens
            )
            answer = clean_caption(raw)
            if not is_caption(answer):
                answer = FALLBACK_CAPTION
        return answer

    def _process(self, job):
        self._caption_started_at = self.clock()
        started = time.perf_counter()
        try:
            answer = self._caption(job.image)
        except LlamaCppError as error:
            self.errors += 1
            self._emit_caption(job, None, None, error=str(error))
            time.sleep(self.error_backoff)
            return
        finally:
            self._caption_started_at = None
        latency_ms = (time.perf_counter() - started) * 1000
        self.captions += 1
        self._latencies.append(latency_ms)
        self._emit_caption(job, answer, latency_ms)

    def _emit_caption(self, job, answer, latency_ms, error=None):
        event = {
            "index": len(self.events) + 1,
            "detection": job.detection_index,
            "kind": job.kind,
            "wall_time": datetime.now().isoformat(timespec="seconds"),
            "t_seconds": round(job.timestamp, 2),
            "reason": job.reason,
            "presence": job.presence_state,
            "caption": answer,
            "latency_ms": round(latency_ms, 1) if latency_ms else None,
            "events_skipped_before": self._dropped_since_caption,
            "snapshot": job.snapshot,
        }
        if error:
            event["error"] = error
        self._dropped_since_caption = 0
        self.events.append(event)
        if self.out_dir:
            with open(self.out_dir / "events.jsonl", "a", encoding="utf-8") as handle:
                handle.write(json.dumps(event) + "\n")
        if self.viewer:
            self.viewer.add_event(event)
        took = f", took {latency_ms / 1000:.0f} s" if latency_ms else ""
        skipped = (f", {event['events_skipped_before']} newer/older event(s) skipped"
                   if event["events_skipped_before"] else "")
        self.log(
            f"[{event['wall_time'][-8:]}] CAPTION for "
            f"{'activity' if job.kind == 'activity' else 'event'} #{job.detection_index} "
            f"(frame at t={job.timestamp:.1f}s{took}{skipped}): "
            + (f"ERROR: {error}" if error else answer)
        )

    # ------------------------------------------------------------ detection
    def _save_snapshot(self, frame, name):
        if not (self.out_dir and self.save_snapshots):
            return None
        small = frame.copy()
        small.thumbnail((640, 640))
        small.convert("RGB").save(self.out_dir / name, quality=85)
        return name

    def _append_jsonl(self, filename, record):
        if self.out_dir:
            with open(self.out_dir / filename, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")

    def _follow_up_text(self, busy):
        if not self.captioning:
            return "detect-only: no caption"
        return ("caption busy - the newest one will be captioned next" if busy
                else "caption started")

    def _on_detection(self, frame, timestamp, reason, decision, presence, busy):
        index = len(self.detection_log) + 1
        baseline = reason == "initial_frame"
        grouped = self.group_activity and not baseline
        # Grouped mode keeps raw per-frame detections as data but does not save an image
        # or print a line for each one (a walking person produces one every half second).
        snapshot = None if grouped else self._save_snapshot(
            frame, f"detection_{index:04d}.jpg")
        # How strong the change was: the larger of the difference from the last
        # event frame and the motion since the previous frame (in threshold units).
        values = [decision.get(k) for k in ("event_value", "motion_value")]
        values = [v for v in values if isinstance(v, (int, float))]
        strength = max(values) if values else None
        detection = {
            "index": index,
            "wall_time": datetime.now().isoformat(timespec="seconds"),
            "t_seconds": round(timestamp, 2),
            "reason": reason,
            "strength": round(strength, 2) if isinstance(strength, (int, float)) else None,
            "presence": presence.get("state"),
            "snapshot": snapshot,
            "follow_up": self._follow_up_text(busy),
        }
        self.detection_log.append(detection)
        self._append_jsonl("detections.jsonl", detection)
        strength_text = (f"  strength {detection['strength']:.1f}x"
                         if detection["strength"] is not None else "")
        if not grouped:
            if self.viewer:
                self.viewer.add_detection(detection)
            self.log(
                f"[{detection['wall_time'][-8:]}] EVENT #{index} at t={timestamp:.1f}s: "
                f"{REASON_TEXT.get(reason, reason)}{strength_text}  -> {detection['follow_up']}"
            )
            if self.captioning:
                self._submit(Job(frame, timestamp, reason, index, snapshot,
                                 presence.get("state", ""),
                                 kind="baseline" if baseline else "event"))
            return
        if self.verbose_events:
            self.log(f"[{detection['wall_time'][-8:]}]   change #{index} at t={timestamp:.1f}s: "
                     f"{REASON_TEXT.get(reason, reason)}{strength_text}")
        started = self.tracker.on_detection(timestamp, strength, reason)
        if started:
            self._on_activity_started(frame, timestamp, reason, strength, presence, busy, started)

    def _on_activity_started(self, frame, timestamp, reason, strength, presence, busy, record):
        n = record["index"]
        snapshot = self._save_snapshot(frame, f"activity_{n:04d}_start.jpg")
        entry = {
            "index": n, "phase": "started",
            "wall_time": datetime.now().isoformat(timespec="seconds"),
            "t_seconds": round(timestamp, 2), "reason": reason,
            "strength": round(strength, 2) if strength is not None else None,
            "presence": presence.get("state"), "snapshot": snapshot,
        }
        self._activity_start_wall[n] = entry["wall_time"]
        self._append_jsonl("activities.jsonl", entry)
        if self.viewer:
            self.viewer.add_detection({**entry, "reason": "activity_started"})
        strength_text = f"  strength {strength:.1f}x" if strength is not None else ""
        wait = ("" if self.caption_at == "start" else
                f"  (will describe it when things settle: {self.tracker.quiet_seconds:g} s quiet)")
        if not self.captioning:
            wait = ""
        # The first change says nothing reliable about WHAT happened; the STATE lines
        # (ENTERED / SEATED / EXITED ...) do. So the wording here is deliberately neutral.
        self.log(f"[{entry['wall_time'][-8:]}] ACTIVITY #{n} started at t={timestamp:.1f}s: "
                 f"movement or change detected{strength_text}{wait}")
        if self.captioning and self.caption_at in ("start", "both"):
            self._submit(Job(frame, timestamp, "activity_start", n, snapshot,
                             presence.get("state", ""), kind="activity"))

    def _states_during(self, start_t, end_t):
        """Short names of the occupancy events inside an activity (and just after it)."""
        window_end = end_t + self.session.presence.still_seconds + 1.0
        return [short_state(r) for r in self.state_log
                if start_t - 1.0 <= r["t_seconds"] <= window_end
                and r["event"] != "background_reset"]

    def _on_state_event(self, frame, timestamp, presence, busy):
        event = presence["event"]
        label = state_label(event, presence)
        record = {
            "index": len(self.state_log) + 1,
            "wall_time": datetime.now().isoformat(timespec="seconds"),
            "t_seconds": round(timestamp, 2),
            "event": event,
            "label": label,
            "posture": presence.get("posture"),
            "height_ratio": presence.get("height_ratio"),
            "area": presence.get("foreground_fraction"),
            "since": presence.get("event_since"),
            "residual": presence.get("residual"),
        }
        self.state_log.append(record)
        self._append_jsonl("states.jsonl", record)
        if self.viewer:
            self.viewer.add_detection({**record, "reason": f"state_{event}", "strength": None})
        self.log(f"[{record['wall_time'][-8:]}] STATE {label}   (t={timestamp:.1f}s)")
        # The settled scene is the best moment to describe an occupant ("a person is
        # sitting on a chair"). Grouped mode only, so per-frame behaviour is unchanged.
        if event == "stationary" and self.captioning and self.group_activity:
            snapshot = self._save_snapshot(frame, f"state_{record['index']:04d}_{event}.jpg")
            self._submit(Job(frame, timestamp, "presence_stationary", record["index"],
                             snapshot, presence.get("state", ""), kind="state"))

    def _tick_activity(self, frame, timestamp, presence, busy):
        record = self.tracker.tick(timestamp)
        if record:
            self._finish_activity(frame, timestamp, presence, busy, record)

    def _finish_activity(self, frame, timestamp, presence, busy, record, stopped=False):
        n = record["index"]
        ongoing = record["event"] == "ongoing"
        suffix = f"ongoing_{int(timestamp)}" if ongoing else "end"
        snapshot = self._save_snapshot(frame, f"activity_{n:04d}_{suffix}.jpg")
        entry = {
            "index": n, "phase": "ongoing" if ongoing else "ended",
            "wall_time": datetime.now().isoformat(timespec="seconds"),
            "t_seconds": round(timestamp, 2),
            "start_t": round(record["start_t"], 2), "end_t": round(record["end_t"], 2),
            "duration": round(record["duration"], 1), "changes": record["changes"],
            "peak": round(record["peak"], 2),
            "presence_events": record["presence_events"],
            "presence_now": presence.get("state"), "snapshot": snapshot,
            "stopped": stopped,
        }
        if not ongoing:
            self.activity_log.append(entry)
        self._append_jsonl("activities.jsonl", entry)
        if self.viewer:
            self.viewer.add_detection({**entry, "reason": "activity_ended" if not ongoing else "activity_started",
                                       "strength": entry["peak"]})
        if stopped:
            tail = "  (run stopped)"
        elif not self.captioning:
            tail = "  -> detect-only: no caption"
        elif self.caption_at == "start" and not ongoing:
            tail = ""
        else:
            tail = f"  -> {self._follow_up_text(busy)}"
        what = (f"still going after {record['end_t'] - record['start_t']:.0f} s; describing the "
                f"current scene" if ongoing else
                f"lasted {record['duration']:.1f} s, {record['changes']} changes, "
                f"peak {record['peak']:.1f}x")
        seen = self._states_during(record["start_t"], record["end_t"])
        presence_text = (f"; states: {' -> '.join(seen)}" if seen else "") + (
            f"; room now: {presence.get('state')}" if presence.get("state") else "")
        verb = "update" if ongoing else "ended"
        self.log(f"[{entry['wall_time'][-8:]}] ACTIVITY #{n} {verb} at t={timestamp:.1f}s: "
                 f"{what}{presence_text}{tail}")
        if (self.captioning and not stopped
                and not (self.caption_at == "start" and not ongoing)):
            self._submit(Job(frame, timestamp,
                             "activity_ongoing" if ongoing else "activity_end", n, snapshot,
                             presence.get("state", ""), kind="activity"))

    # --------------------------------------------------------------- worker
    def _worker(self):
        while True:
            with self._cond:
                while self._pending is None and not self._stop:
                    self._cond.wait()
                if self._pending is None:
                    return                      # stopped, nothing pending
                job, self._pending = self._pending, None
                self._busy = True
            try:
                self._process(job)
            finally:
                with self._cond:
                    self._busy = False
                    self._cond.notify_all()

    def _is_busy(self):
        with self._cond:
            return self._busy or self._pending is not None

    def _small_gray(self, image):
        return VideoSession._small_grayscale(image)

    def _is_duplicate_scene(self, image):
        """True if ``image`` looks the same as the last frame sent for description."""
        if self._last_submitted_gray is None:
            return False
        difference = ImageChops.difference(self._small_gray(image), self._last_submitted_gray)
        return ImageStat.Stat(difference).mean[0] / 255 < self.dedupe_fraction

    def _submit(self, job):
        # An activity and the state it settles into (for example "ended" and "SEATED") are
        # about the same moment; describing the same scene twice would cost a second
        # model call (minutes on a Pi 3) for nothing.
        if job.kind in ("activity", "state") and self._is_duplicate_scene(job.image):
            self.skipped_similar += 1
            self._skipped[(job.kind, job.detection_index)] = (
                "same scene as the previous description request")
            self.log(f"   (scene unchanged since the last description request: not describing "
                     f"{job.kind} #{job.detection_index} again)")
            return
        self._last_submitted_gray = self._small_gray(job.image)
        with self._cond:
            if self._pending is not None:
                self.dropped_pending += 1
                self._dropped_since_caption += 1
            self._pending = job
            self._cond.notify()

    # ------------------------------------------------------------ main loop
    def _step(self, frame, now, timestamp):
        self.frames += 1
        busy = self._is_busy()
        with self._session_lock:
            started = time.perf_counter()
            decision = self.session.analyze_frame(
                frame, now=now, timestamp_seconds=timestamp
            )
            elapsed_ms = (time.perf_counter() - started) * 1000
            self._detector_total_ms += elapsed_ms
            self._detector_max_ms = max(self._detector_max_ms, elapsed_ms)
            reason = decision["reason"]
            detected = decision["should_infer"]
            if reason == "heartbeat" and not (
                self.captioning and self.heartbeat_captions and not busy
            ):
                detected = False        # periodic events only when idle and requested
            if detected:
                # Advance the detector's reference to this frame right away, so the
                # next change is a separate event no matter how slow captioning is.
                self.session.record_inference(
                    frame, self.clock(), 0.0, "detector", "", None, timestamp,
                    reason=reason,
                )
                self.session.buffered_frames.clear()
        if busy:
            self.frames_while_busy += 1
        presence = decision.get("presence") or {}
        if detected:
            self._on_detection(frame, timestamp, reason, decision, presence, busy)
        if self.group_activity:
            self._tick_activity(frame, timestamp, presence, busy)
        if presence.get("event") in STATE_EVENTS:
            self._on_state_event(frame, timestamp, presence, busy)
        self._last_frame, self._last_presence = frame, presence
        if self.viewer:
            self.viewer.set_frame(frame, now)
            caption_started = self._caption_started_at
            if not self.captioning:
                state = "watching (detect-only)"
            elif caption_started is not None:
                state = f"captioning for {int(self.clock() - caption_started)} s"
            else:
                state = "watching"
            self.viewer.set_status(
                state=state,
                presence=presence.get("state"),
                frames=self.frames,
                events=len(self.detection_log),
                captions=self.captions,
                uptime_s=int(timestamp),
            )

    def run(self, duration=None, max_captions=None, max_events=None):
        self._start = start = self.clock()
        if self.group_activity and self.tracker.quiet_seconds < 1.0:
            self.log(f"WARNING: --quiet-seconds {self.tracker.quiet_seconds:g} is shorter than about "
                     "1 s. The detector reports a change at most every 0.35 s, so continuous "
                     "movement can be split into several activities.")
        worker = None
        if self.captioning:
            worker = threading.Thread(target=self._worker, daemon=True)
            worker.start()
        failures = 0
        try:
            while True:
                loop_start = self.clock()
                if duration is not None and loop_start - start >= duration:
                    break
                if max_captions is not None and self.captions >= max_captions:
                    break
                if max_events is not None and len(self.detection_log) >= max_events:
                    break
                try:
                    frame = self.camera.capture()
                    failures = 0
                except Exception as error:  # noqa: BLE001
                    failures += 1
                    self.log(f"camera capture failed ({failures}/10): {error}")
                    if failures >= 10:
                        raise RuntimeError("camera keeps failing") from error
                    self.sleep(1.0)
                    continue
                now = self.clock()
                self._step(frame, now, now - start)
                remaining = self.sample_interval - (self.clock() - loop_start)
                if remaining > 0:
                    self.sleep(remaining)
        except KeyboardInterrupt:
            self.log("Stopped by user.")
        finally:
            self._end = self.clock()
            if self.group_activity and self._last_frame is not None:
                record = self.tracker.close()
                if record:
                    self._finish_activity(self._last_frame, self._end - self._start,
                                          self._last_presence, False, record, stopped=True)
            self._shutdown(worker)
            self._write_outputs()
        return self.stats()

    def _shutdown(self, worker):
        with self._cond:
            self._stop = True
            self._pending = None      # an uncaptioned event is dropped at exit
            self._cond.notify_all()
        if worker is not None:
            worker.join(timeout=self.join_timeout)
        if self.viewer:
            self.viewer.set_status(state="stopped")

    def stats(self):
        mean = sum(self._latencies) / len(self._latencies) if self._latencies else 0.0
        return {
            "frames_sampled": self.frames,
            "frames_sampled_while_captioning": self.frames_while_busy,
            "events_detected": len(self.detection_log),
            "activities": self.tracker.count if self.group_activity else None,
            "state_events": len(self.state_log),
            "descriptions_skipped_as_unchanged": self.skipped_similar,
            "captions": self.captions,
            "errors": self.errors,
            "events_not_captioned_because_busy": self.dropped_pending,
            "mean_caption_seconds": round(mean / 1000, 2),
            "detector_ms_mean": round(self._detector_total_ms / self.frames, 2) if self.frames else 0.0,
            "detector_ms_max": round(self._detector_max_ms, 2),
            "out_dir": str(self.out_dir) if self.out_dir else None,
        }

    def summary(self):
        """Numbers for the report: how much model work the event trigger saved."""
        duration = max(0.0, (self._end or self.clock()) - (self._start or self.clock()))
        busy_s = sum(self._latencies) / 1000
        every_sample = self.frames
        return {
            **self.stats(),
            "duration_s": round(duration, 1),
            "model_busy_seconds": round(busy_s, 1),
            "model_busy_fraction": round(busy_s / duration, 3) if duration else 0.0,
            "model_calls_if_every_sample_were_captioned": every_sample,
            "model_calls_avoided_vs_every_sample": max(0, every_sample - self.captions),
            "reduction_vs_every_sample_pct": (
                round(100 * (1 - self.captions / every_sample), 1) if every_sample else 0.0
            ),
            "mode": "detect-only" if not self.captioning else "detect+caption",
            "snapshots_saved_to_disk": bool(self.out_dir and self.save_snapshots),
            "live_frame_served": bool(self.viewer and self.viewer.show_frame),
        }

    def _timeline_grouped(self):
        described = {}
        for event in self.events:                       # latest caption per item wins
            described[(event.get("kind"), event["detection"])] = event
        newest_activity = max((i for (k, i) in described if k == "activity"), default=0)
        lines = [
            "# Event timeline",
            "",
            f"{len(self.activity_log)} activities detected on-device"
            + (f" ({self.captions} natural-language descriptions)." if self.captioning
               else " (detect-only mode: no descriptions)."),
            "",
            "| # | Time | What happened | Description |",
            "|---|---|---|---|",
        ]

        def text_for(event, index, kind, newest):
            if not self.captioning:
                return "(detect-only: no description)"
            if event and event.get("error"):
                return f"(description failed: {event['error']})"
            if event:
                return event["caption"]
            skipped = self._skipped.get((kind, index))
            if skipped:
                return f"(not described again: {skipped})"
            if index < newest:
                return "(not described: a newer activity was described instead)"
            return "(description pending / not finished when stopped)"

        for d in self.detection_log:
            if d["reason"] == "initial_frame":
                event = described.get(("baseline", d["index"]))
                lines.append(f"| - | {d['wall_time'][-8:]} | baseline frame (watching started) | "
                             + str(text_for(event, d["index"], "baseline", d["index"])).replace("|", "/") + " |")
        for a in self.activity_log:
            event = described.get(("activity", a["index"]))
            start = self._activity_start_wall.get(a["index"], a["wall_time"])
            moved = (", ".join(sorted({REASON_TEXT.get(r, r) for r in a["presence_events"]}))
                     if a["presence_events"] else "")
            states = self._states_during(a["start_t"], a["end_t"])
            what = (f"activity: {a['duration']:.0f} s, {a['changes']} changes"
                    + (f"; {' -> '.join(states)}" if states else "")
                    + (" [run stopped]" if a.get("stopped") else ""))
            lines.append(
                f"| {a['index']} | {start[-8:]} - {a['wall_time'][-8:]} | {what} | "
                + str(text_for(event, a["index"], "activity", newest_activity)).replace("|", "/") + " |")
        return "\n".join(lines) + "\n"

    def _timeline_per_frame(self):
        by_detection = {e["detection"]: e for e in self.events}
        lines = [
            "# Event timeline",
            "",
            f"{len(self.detection_log)} events detected on-device"
            + (f", {len(self.events)} described in natural language." if self.captioning
               else " (detect-only mode: no descriptions)."),
            "",
            "| # | Time | What happened | Description |",
            "|---|---|---|---|",
        ]
        captioned_up_to = max(by_detection) if by_detection else 0
        for d in self.detection_log:
            event = by_detection.get(d["index"])
            if not self.captioning:
                text = "(detect-only: no description)"
            elif event and event.get("error"):
                text = f"(description failed: {event['error']})"
            elif event:
                text = event["caption"]
            elif d["index"] < captioned_up_to:
                text = "(not described: a newer event was described instead)"
            else:
                text = "(description pending / not finished when stopped)"
            what = REASON_TEXT.get(d["reason"], d["reason"])
            lines.append(
                f"| {d['index']} | {d['wall_time'][-8:]} | {what} | "
                + str(text).replace("|", "/") + " |"
            )
        return "\n".join(lines) + "\n"

    def _occupancy_lines(self):
        records = [r for r in self.state_log]
        if not records:
            return []
        end_t = ((self._end or 0) - (self._start or 0)) if self._end is not None else records[-1]["t_seconds"]
        described = {}
        for event in self.events:
            described[(event.get("kind"), event["detection"])] = event
        lines = ["", "## Occupancy timeline (inferred states)", "",
                 "| Time | State | Lasted | Description |", "|---|---|---|---|"]
        for i, r in enumerate(records):
            nxt = records[i + 1]["t_seconds"] if i + 1 < len(records) else end_t
            lasted = f"{max(0.0, nxt - r['t_seconds']):.0f} s"
            event = described.get(("state", r["index"]))
            note = ""
            if r["event"] == "stationary":
                if event and not event.get("error"):
                    note = event["caption"]
                elif self._skipped.get(("state", r["index"])):
                    note = f"(see the activity description: {self._skipped[('state', r['index'])]})"
            lines.append(f"| {r['wall_time'][-8:]} | {r['label']} | {lasted} | "
                         + str(note).replace("|", "/") + " |")
        lines += ["", "*States are inferred from the size and motion of what changed in the "
                      "picture, not recognised: SEATED means the silhouette became clearly "
                      "shorter than it was while moving.*"]
        return lines

    def timeline_markdown(self):
        body = self._timeline_grouped() if self.group_activity else self._timeline_per_frame()
        extra = self._occupancy_lines()
        return body + ("\n".join(extra) + "\n" if extra else "")

    def _write_outputs(self):
        if not self.out_dir:
            return
        (self.out_dir / "run_summary.json").write_text(
            json.dumps(self.summary(), indent=2), encoding="utf-8")
        if self.detection_log:
            (self.out_dir / "timeline.md").write_text(
                self.timeline_markdown(), encoding="utf-8")
