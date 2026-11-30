"""Tests for the llama.cpp client, using a fake llama-server (stdlib only)."""

import base64
import io
import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.llamacpp_backend import LlamaCppClient, LlamaCppError, is_local_url  # noqa: E402


class FakeLlamaServer:
    """Mimics the parts of llama-server the client uses."""

    def __init__(self, loading_polls=0, chat_status=200, chat_body=None):
        self.loading_polls = loading_polls
        self.chat_status = chat_status
        self.chat_body = chat_body or {
            "choices": [{"message": {"content": "  A cat on a sofa.  "}}]
        }
        self.requests = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, status, body):
                raw = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.path == "/health":
                    if outer.loading_polls > 0:
                        outer.loading_polls -= 1
                        self._send(503, {"error": {"message": "Loading model"}})
                    else:
                        self._send(200, {"status": "ok"})
                else:
                    self._send(404, {})

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                outer.requests.append(
                    (self.path, json.loads(self.rfile.read(length)))
                )
                self._send(outer.chat_status, outer.chat_body)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def url(self):
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()


class LlamaCppClientTests(unittest.TestCase):
    def test_generate_text_sends_prompt_and_image_and_trims_reply(self):
        with FakeLlamaServer() as server:
            client = LlamaCppClient(server.url)
            image = Image.new("RGB", (1280, 960), (10, 120, 200))
            answer = client.generate_text(image, "Describe it.", max_new_tokens=33)

        self.assertEqual(answer, "A cat on a sofa.")
        path, payload = server.requests[0]
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(payload["max_tokens"], 33)
        self.assertEqual(payload["temperature"], 0)
        parts = payload["messages"][0]["content"]
        self.assertEqual(parts[0], {"type": "text", "text": "Describe it."})
        url = parts[1]["image_url"]["url"]
        self.assertTrue(url.startswith("data:image/jpeg;base64,"))
        sent = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
        self.assertLessEqual(max(sent.size), 512)  # downscaled before sending

    def test_wait_until_ready_polls_while_model_loads(self):
        with FakeLlamaServer(loading_polls=2) as server:
            client = LlamaCppClient(server.url)
            client.wait_until_ready(timeout=5, poll=0.01)
            self.assertTrue(client.health())

    def test_wait_until_ready_times_out(self):
        with FakeLlamaServer(loading_polls=10_000) as server:
            client = LlamaCppClient(server.url)
            with self.assertRaises(LlamaCppError):
                client.wait_until_ready(timeout=0.2, poll=0.05)

    def test_unreachable_server_raises_helpful_error(self):
        client = LlamaCppClient("http://127.0.0.1:9", timeout=2)
        self.assertFalse(client.health())
        with self.assertRaises(LlamaCppError) as caught:
            client.generate_text(Image.new("RGB", (8, 8)), "hi")
        self.assertIn("Is it running", str(caught.exception))

    def test_http_error_is_reported_with_status_and_message(self):
        body = {"error": {"message": "image decode failed"}}
        with FakeLlamaServer(chat_status=500, chat_body=body) as server:
            client = LlamaCppClient(server.url)
            with self.assertRaises(LlamaCppError) as caught:
                client.generate_text(Image.new("RGB", (8, 8)), "hi")
        self.assertIn("500", str(caught.exception))
        self.assertIn("image decode failed", str(caught.exception))

    def test_unexpected_response_shape_raises(self):
        with FakeLlamaServer(chat_body={"nope": 1}) as server:
            client = LlamaCppClient(server.url)
            with self.assertRaises(LlamaCppError):
                client.generate_text(Image.new("RGB", (8, 8)), "hi")


class LocalOnlyGuardTests(unittest.TestCase):
    def test_loopback_urls_are_local(self):
        for url in ("http://127.0.0.1:8080", "http://localhost:8080",
                    "http://[::1]:8080", "http://127.0.0.1"):
            self.assertTrue(is_local_url(url), url)

    def test_other_machines_are_not_local(self):
        for url in ("http://192.168.1.50:8080", "https://api.example.com/v1",
                    "http://10.0.0.2", "http://localhost.evil.com:8080"):
            self.assertFalse(is_local_url(url), url)

    def test_require_local_refuses_remote_servers(self):
        with self.assertRaises(LlamaCppError) as caught:
            LlamaCppClient("http://192.168.1.50:8080", require_local=True)
        self.assertIn("not this machine", str(caught.exception))
        self.assertIn("--allow-remote-model", str(caught.exception))

    def test_require_local_accepts_localhost_and_default_is_permissive(self):
        LlamaCppClient("http://127.0.0.1:8080", require_local=True)
        LlamaCppClient("http://192.168.1.50:8080")        # web app behaviour unchanged


if __name__ == "__main__":
    unittest.main()
