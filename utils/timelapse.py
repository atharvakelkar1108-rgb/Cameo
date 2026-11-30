"""Time-lapse recording: interval or change-triggered frame capture.

Pure logic (no camera code), so it can be tested without hardware. The Pi
command-line tool scripts/pi/timelapse.py feeds it frames.

Modes
  interval   save one frame every ``interval_s`` seconds.
  on_change  save when the scene changed noticeably (and at least
             ``min_interval_s`` since the last save), plus a frame at least
             every ``max_interval_s`` so the timeline never has long gaps.

Frames are saved as sequentially numbered JPEGs (frame_000001.jpg, ...), which
is what ffmpeg's ``%06d`` pattern expects, and described in index.csv. Frames
are downscaled to ``max_width`` and stored at ``jpeg_quality`` to spare the SD
card, and recording stops cleanly when free disk space runs low.
"""

import csv
import re
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageFilter

FRAME_PATTERN = re.compile(r"^frame_(\d{6})\.jpg$")
GATE_SIZE = (64, 64)


class TimelapseError(RuntimeError):
    pass


def _gate_bytes(image):
    return (
        image.convert("L")
        .resize(GATE_SIZE, Image.Resampling.BILINEAR)
        .filter(ImageFilter.GaussianBlur(1.0))
        .tobytes()
    )


class TimelapseRecorder:
    def __init__(
        self,
        out_dir,
        mode="interval",
        interval_s=10.0,
        min_interval_s=2.0,
        max_interval_s=60.0,
        change_fraction=0.02,
        pixel_level=24,
        max_width=1280,
        jpeg_quality=80,
        min_free_mb=500,
        max_frames=None,
    ):
        if mode not in ("interval", "on_change"):
            raise ValueError("mode must be 'interval' or 'on_change'")
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.mode = mode
        self.interval_s = interval_s
        self.min_interval_s = min_interval_s
        self.max_interval_s = max_interval_s
        self.change_fraction = change_fraction
        self.pixel_level = pixel_level
        self.max_width = max_width
        self.jpeg_quality = jpeg_quality
        self.min_free_mb = min_free_mb
        self.max_frames = max_frames

        self.index = self._last_index() + 1       # resume without overwriting
        self.last_saved_at = None
        self._last_gate = None
        self.saved = 0
        self.bytes_written = 0
        self.reasons = {}
        self.stopped_reason = None

    # ------------------------------------------------------------- helpers
    def _last_index(self):
        indices = [
            int(m.group(1))
            for p in self.out_dir.iterdir()
            if (m := FRAME_PATTERN.match(p.name))
        ]
        return max(indices) if indices else 0

    def _changed(self, gate):
        if self._last_gate is None:
            return True
        differing = sum(
            1
            for a, b in zip(gate, self._last_gate)
            if abs(a - b) >= self.pixel_level
        )
        return differing / len(gate) >= self.change_fraction

    def _disk_ok(self):
        free_mb = shutil.disk_usage(self.out_dir).free / (1024 * 1024)
        return free_mb >= self.min_free_mb

    @property
    def active(self):
        return self.stopped_reason is None

    # ---------------------------------------------------------------- main
    def offer(self, image, now=None):
        """Maybe save ``image``. Returns the saved Path, or None."""
        if not self.active:
            return None
        now = time.monotonic() if now is None else now

        if self.max_frames is not None and self.saved >= self.max_frames:
            self.stopped_reason = "max_frames"
            return None
        if not self._disk_ok():
            self.stopped_reason = "low_disk"
            return None

        gate = None
        if self.last_saved_at is None:
            reason = "first_frame"
        else:
            elapsed = now - self.last_saved_at
            if self.mode == "interval":
                if elapsed < self.interval_s:
                    return None
                reason = "interval"
            else:
                if elapsed < self.min_interval_s:
                    return None
                gate = _gate_bytes(image)
                if self._changed(gate):
                    reason = "change"
                elif elapsed >= self.max_interval_s:
                    reason = "max_interval"
                else:
                    return None
        return self._save(image, now, reason, gate)

    def _save(self, image, now, reason, gate):
        image = image.convert("RGB")
        if image.width > self.max_width:
            height = round(image.height * self.max_width / image.width)
            image = image.resize(
                (self.max_width, height), Image.Resampling.LANCZOS
            )
        path = self.out_dir / f"frame_{self.index:06d}.jpg"
        image.save(path, format="JPEG", quality=self.jpeg_quality)
        size = path.stat().st_size

        index_file = self.out_dir / "index.csv"
        new_file = not index_file.exists()
        with open(index_file, "a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            if new_file:
                writer.writerow(["index", "wall_time", "reason", "bytes"])
            writer.writerow(
                [self.index, datetime.now().isoformat(timespec="seconds"),
                 reason, size]
            )

        self._last_gate = gate if gate is not None else _gate_bytes(image)
        self.last_saved_at = now
        self.index += 1
        self.saved += 1
        self.bytes_written += size
        self.reasons[reason] = self.reasons.get(reason, 0) + 1
        return path

    def stats(self):
        return {
            "mode": self.mode,
            "frames_saved": self.saved,
            "megabytes_written": round(self.bytes_written / (1024 * 1024), 2),
            "reasons": dict(self.reasons),
            "stopped_reason": self.stopped_reason,
            "out_dir": str(self.out_dir),
        }


# ------------------------------------------------------------------ outputs
def list_frames(frames_dir):
    return sorted(
        p for p in Path(frames_dir).iterdir() if FRAME_PATTERN.match(p.name)
    )


def build_video(frames_dir, output, fps=24, ffmpeg="ffmpeg"):
    """Encode the frames to an H.264 MP4 with ffmpeg."""
    if not list_frames(frames_dir):
        raise TimelapseError(f"No frames found in {frames_dir}")
    executable = shutil.which(ffmpeg)
    if executable is None:
        raise TimelapseError(
            "ffmpeg not found (sudo apt install ffmpeg). "
            "Use build_gif() as a fallback."
        )
    command = [
        executable, "-y", "-framerate", str(fps),
        "-i", str(Path(frames_dir) / "frame_%06d.jpg"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(output),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise TimelapseError(f"ffmpeg failed: {result.stderr[-500:]}")
    return Path(output)


def build_gif(frames_dir, output, fps=10, max_frames=300, max_width=480):
    """Pillow-only fallback; evenly subsamples to at most ``max_frames``."""
    frames = list_frames(frames_dir)
    if not frames:
        raise TimelapseError(f"No frames found in {frames_dir}")
    if len(frames) > max_frames:
        step = len(frames) / max_frames
        frames = [frames[int(i * step)] for i in range(max_frames)]
    images = []
    for path in frames:
        with Image.open(path) as source:
            image = source.convert("RGB")
        if image.width > max_width:
            height = round(image.height * max_width / image.width)
            image = image.resize((max_width, height), Image.Resampling.LANCZOS)
        images.append(image)
    images[0].save(
        output, save_all=True, append_images=images[1:],
        duration=int(1000 / fps), loop=0,
    )
    return Path(output)
