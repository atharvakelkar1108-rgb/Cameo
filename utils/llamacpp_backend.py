"""Client for a llama.cpp ``llama-server`` running a GGUF vision-language model.

Why this exists: SmolVLM-256M under PyTorch needs well over 1 GB of RAM, which
does not fit a Raspberry Pi 3. The same model as a Q8_0 GGUF is ~175 MB
(+ ~104 MB for the vision projector), runs in llama.cpp, and needs no PyTorch
at all. The web app talks to ``llama-server`` over its OpenAI-compatible HTTP
API; only the standard library and Pillow are required here.

Start the server (see PI_SETUP.md), then run the app with
``CAMEO_BACKEND=llamacpp``.
"""

import base64
import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request

from PIL import Image


class LlamaCppError(RuntimeError):
    """Raised when llama-server is unreachable or returns an error."""


LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def is_local_url(url):
    """True if ``url`` points at this machine (loopback), so no data leaves it."""
    host = urllib.parse.urlparse(url).hostname
    return host in LOCAL_HOSTS


class LlamaCppProcessor:
    """Placeholder for the HF processor, which the GGUF backend does not use."""

    tokenizer = None


class LlamaCppClient:
    """Minimal OpenAI-compatible chat client for llama-server (with images)."""

    backend = "llama.cpp"

    def __init__(
        self,
        base_url="http://127.0.0.1:8080",
        timeout=300.0,
        max_side=512,
        jpeg_quality=85,
        model_name="smolvlm",
        require_local=False,
    ):
        if require_local and not is_local_url(base_url):
            raise LlamaCppError(
                f"Refusing to send images to {base_url}: it is not this machine. "
                "On-device (privacy-preserving) mode only talks to a model server "
                "on localhost. Pass --allow-remote-model to override."
            )
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_side = max_side
        self.jpeg_quality = jpeg_quality
        self.model_name = model_name

    # ------------------------------------------------------------ transport
    def _request(self, path, payload=None, timeout=None):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.base_url + path,
            data=data,
            headers={"Content-Type": "application/json"} if data else {},
            method="POST" if data is not None else "GET",
        )
        try:
            with urllib.request.urlopen(
                request, timeout=timeout or self.timeout
            ) as response:
                status, raw = response.status, response.read()
        except urllib.error.HTTPError as error:
            status, raw = error.code, error.read()
        except (urllib.error.URLError, OSError) as error:
            raise LlamaCppError(
                f"Cannot reach llama-server at {self.base_url} ({error}). "
                "Is it running?"
            ) from error
        try:
            body = json.loads(raw.decode("utf-8", "replace") or "{}")
        except ValueError:
            body = {"raw": raw.decode("utf-8", "replace")[:500]}
        return status, body

    # --------------------------------------------------------------- health
    def health(self):
        """True when the server is up and the model is fully loaded."""
        try:
            status, _ = self._request("/health", timeout=5)
        except LlamaCppError:
            return False
        return status == 200

    def wait_until_ready(self, timeout=60.0, poll=1.0):
        deadline = time.monotonic() + timeout
        while True:
            if self.health():
                return
            if time.monotonic() >= deadline:
                raise LlamaCppError(
                    f"llama-server at {self.base_url} was not ready after "
                    f"{timeout:g}s (not running, or still loading the model). "
                    "Check llama-server.log."
                )
            time.sleep(poll)

    # ------------------------------------------------------------ inference
    def encode_image(self, image):
        image = image.convert("RGB").copy()
        image.thumbnail((self.max_side, self.max_side), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=self.jpeg_quality)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return "data:image/jpeg;base64," + encoded

    def generate_text(self, image, prompt, max_new_tokens=48):
        payload = {
            "model": self.model_name,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": self.encode_image(image)},
                    },
                ],
            }],
            "max_tokens": int(max_new_tokens),
            "temperature": 0,
            "stream": False,
        }
        status, body = self._request("/v1/chat/completions", payload)
        if status != 200:
            detail = body.get("error", body) if isinstance(body, dict) else body
            if isinstance(detail, dict):
                detail = detail.get("message", detail)
            raise LlamaCppError(f"llama-server returned HTTP {status}: {detail}")
        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise LlamaCppError(
                f"Unexpected llama-server response: {str(body)[:300]}"
            ) from error
        return (content or "").strip()
