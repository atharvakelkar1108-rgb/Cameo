import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils import cameras  # noqa: E402


def fake_cv2(opens=True, frames=None):
    """A stand-in for OpenCV with a controllable VideoCapture."""
    module = types.ModuleType("cv2")
    module.CAP_DSHOW = 700
    module.CAP_PROP_FRAME_WIDTH, module.CAP_PROP_FRAME_HEIGHT = 3, 4
    module.COLOR_BGR2RGB = 4
    module.cvtColor = lambda frame, code: frame[:, :, ::-1].copy()   # BGR -> RGB
    state = {"opened": [], "released": 0, "props": {}}

    class VideoCapture:
        def __init__(self, index, backend=None):
            state["opened"].append((index, backend))
            self._ok = opens
            self._frames = list(frames or [])

        def isOpened(self):
            return self._ok

        def set(self, prop, value):
            state["props"][prop] = value

        def read(self):
            if self._frames:
                return True, self._frames.pop(0)
            return (True, np.zeros((4, 6, 3), dtype=np.uint8)) if self._ok else (False, None)

        def release(self):
            state["released"] += 1

    module.VideoCapture = VideoCapture
    module.state = state
    return module


class WebcamCameraTests(unittest.TestCase):
    def test_capture_converts_bgr_frames_to_rgb_pil_images(self):
        blue_bgr = np.zeros((4, 6, 3), dtype=np.uint8)
        blue_bgr[:, :, 0] = 255                       # OpenCV order: B, G, R
        cv2 = fake_cv2(frames=[blue_bgr] * 10)
        with patch.dict(sys.modules, {"cv2": cv2}):
            camera = cameras.WebcamCamera(640, 480, index=1)
            image = camera.capture()
            camera.close()
        self.assertIsInstance(image, Image.Image)
        self.assertEqual(image.mode, "RGB")
        self.assertEqual(image.getpixel((0, 0)), (0, 0, 255))     # blue stays blue
        self.assertEqual(camera.name, "webcam 1")
        self.assertEqual(cv2.state["released"], 1)
        self.assertEqual(cv2.state["props"][3], 640)
        self.assertEqual(cv2.state["props"][4], 480)

    def test_unopenable_webcam_gives_helpful_error(self):
        with patch.dict(sys.modules, {"cv2": fake_cv2(opens=False)}):
            with self.assertRaises(RuntimeError) as caught:
                cameras.WebcamCamera(640, 480)
        self.assertIn("Could not open webcam", str(caught.exception))

    def test_make_camera_webcam_passes_index_and_reports_failure(self):
        with patch.dict(sys.modules, {"cv2": fake_cv2()}):
            camera = cameras.make_camera("webcam", 320, 240, webcam_index=2)
        self.assertEqual(camera.name, "webcam 2")
        with patch.dict(sys.modules, {"cv2": None}):    # opencv not installed
            with self.assertRaises(SystemExit) as caught:
                cameras.make_camera("webcam", 320, 240)
        self.assertIn("webcam", str(caught.exception))

    def test_auto_never_picks_a_webcam(self):
        with patch.dict(sys.modules, {"cv2": fake_cv2(), "picamera2": None}), \
             patch.object(cameras.shutil, "which", return_value=None):
            camera = cameras.make_camera("auto", 320, 240)
        self.assertEqual(camera.name, "synthetic")


if __name__ == "__main__":
    unittest.main()
