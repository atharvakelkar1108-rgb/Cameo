import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_llamacpp_backend import FakeLlamaServer  # noqa: E402


def load_script():
    spec = importlib.util.spec_from_file_location(
        "check13", ROOT / "scripts" / "13_check_gguf.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CheckGgufTests(unittest.TestCase):
    def setUp(self):
        self.script = load_script()
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.photos = self.tmp / "photos"
        self.photos.mkdir()
        for i in range(3):
            Image.new("RGB", (320, 240), (i * 40, 90, 160)).save(self.photos / f"p{i}.jpg")
        patcher = patch.object(self.script, "RESULTS_DIR", self.tmp / "results")
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_script(self, server, *extra):
        out = io.StringIO()
        with patch.object(self.script, "find_server_pid", return_value=None), \
             contextlib.redirect_stdout(out):
            result = self.script.main(
                ["--name", "q4", "--url", server.url, "--images", str(self.photos),
                 "--n-samples", "3", *extra])
        return result, out.getvalue()

    def test_reports_latency_and_validity_and_writes_json(self):
        body = {"choices": [{"message": {"content": "A person stands in a room."}}]}
        with FakeLlamaServer(chat_body=body) as server:
            result, output = self.run_script(server)
        self.assertEqual(result["n_samples"], 3)
        self.assertEqual(result["invalid_caption_rate"], 0.0)
        self.assertNotIn("bleu4", result)             # own photos: no references
        saved = json.loads((self.tmp / "results" / "gguf_q4.json").read_text())
        self.assertEqual(saved["name"], "q4")
        self.assertIn("mean_latency_ms", saved)
        self.assertIn("memory will not be reported", output)

    def test_garbage_model_output_shows_up_as_invalid_captions(self):
        body = {"choices": [{"message": {"content": "3"}}]}
        with FakeLlamaServer(chat_body=body) as server:
            result, _ = self.run_script(server)
        self.assertEqual(result["invalid_caption_rate"], 1.0)

    def test_unreachable_server_exits_with_help(self):
        with patch.object(self.script, "find_server_pid", return_value=None):
            with self.assertRaises(SystemExit) as caught:
                self.script.main(["--name", "x", "--url", "http://127.0.0.1:9",
                                  "--images", str(self.photos), "--ready-timeout", "0.2"])
        self.assertIn("Start llama-server", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
