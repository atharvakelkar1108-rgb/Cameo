"""Camera sources for the Raspberry Pi (and a synthetic one for testing).

Every camera has ``name``, ``capture() -> PIL.Image (RGB)`` and ``close()``.

* Picamera2Camera   python3-picamera2 (the normal choice on Raspberry Pi OS).
                    ``continuous=True`` uses a preview stream, which is much
                    faster per frame than a still capture.
* RpicamStillCamera shells out to rpicam-still / libcamera-still. Works without
                    Python bindings but takes 1-2 s per frame.
* WebcamCamera      a laptop / USB webcam through OpenCV (pip install opencv-python):
                    lets you rehearse the whole camera pipeline on a PC.
* SyntheticCamera   a moving square, for trying things without hardware.
"""

import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageDraw


class Picamera2Camera:
    name = "picamera2"

    def __init__(self, width, height, continuous=False):
        from picamera2 import Picamera2  # ImportError if not installed

        self.camera = Picamera2()
        size = {"size": (width, height)}
        config = (
            self.camera.create_preview_configuration(main=size)
            if continuous
            else self.camera.create_still_configuration(main=size)
        )
        self.camera.configure(config)
        self.camera.start()
        time.sleep(2)  # let exposure / white balance settle

    def capture(self):
        return self.camera.capture_image().convert("RGB")

    def close(self):
        self.camera.close()


class RpicamStillCamera:
    def __init__(self, width, height):
        self.binary = shutil.which("rpicam-still") or shutil.which("libcamera-still")
        if not self.binary:
            raise RuntimeError("rpicam-still / libcamera-still not found")
        self.name = Path(self.binary).name
        self.width, self.height = width, height

    def capture(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "frame.jpg"
            subprocess.run(
                [self.binary, "-n", "-t", "500", "--width", str(self.width),
                 "--height", str(self.height), "-o", str(out)],
                check=True, capture_output=True,
            )
            with Image.open(out) as image:
                return image.convert("RGB")

    def close(self):
        pass


class WebcamCamera:
    """A laptop or USB webcam (OpenCV). For rehearsing on a PC."""

    def __init__(self, width, height, index=0, warmup_frames=5):
        import cv2  # ImportError if opencv-python is not installed

        self._cv2 = cv2
        capture = None
        if sys.platform == "win32":
            # DirectShow opens webcams faster and more reliably than the default
            capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if capture is None or not capture.isOpened():
            capture = cv2.VideoCapture(index)
        if not capture.isOpened():
            raise RuntimeError(
                f"Could not open webcam {index} (is another app using it?)"
            )
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.capture_device = capture
        self.name = f"webcam {index}"
        for _ in range(warmup_frames):      # let auto-exposure settle
            capture.read()

    def capture(self):
        ok, frame = self.capture_device.read()
        if not ok or frame is None:
            raise RuntimeError("webcam read failed")
        rgb = self._cv2.cvtColor(frame, self._cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)

    def close(self):
        self.capture_device.release()


class SyntheticCamera:
    """A moving square on a gray background, for testing without a camera."""

    name = "synthetic"

    def __init__(self, width, height):
        self.width, self.height, self.tick = width, height, 0

    def capture(self):
        image = Image.new("RGB", (self.width, self.height), (120, 120, 120))
        x = (self.tick * 40) % max(1, self.width - 80)
        ImageDraw.Draw(image).rectangle(
            [x, self.height // 3, x + 80, self.height // 3 + 80], fill=(30, 60, 160)
        )
        self.tick += 1
        return image

    def close(self):
        pass


def make_camera(source, width, height, continuous=False, webcam_index=0):
    """Create a camera. ``source``: auto | picamera2 | rpicam | webcam | synthetic.

    ``auto`` tries the Pi camera first and falls back to synthetic frames; it
    never picks a webcam on its own (ask for ``webcam`` explicitly).
    """
    order = {
        "auto": ("picamera2", "rpicam", "synthetic"),
        "picamera2": ("picamera2",),
        "rpicam": ("rpicam",),
        "webcam": ("webcam",),
        "synthetic": ("synthetic",),
    }[source]
    errors = []
    for kind in order:
        try:
            if kind == "picamera2":
                return Picamera2Camera(width, height, continuous=continuous)
            if kind == "rpicam":
                return RpicamStillCamera(width, height)
            if kind == "webcam":
                return WebcamCamera(width, height, index=webcam_index)
            return SyntheticCamera(width, height)
        except Exception as error:  # noqa: BLE001 - report and try the next one
            errors.append(f"{kind}: {error}")
    raise SystemExit("No camera available:\n  " + "\n  ".join(errors))
