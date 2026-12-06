"""Ollama REST API Backend for Local VLM Inference."""

import base64
import io
import json
import socket
import urllib.error
import urllib.request

from PIL import Image

from .base import BaseOCRBackend

DEFAULT_OLLAMA_MODEL = "hf.co/AKHtun/wecos-myanmar-ocr-8b-GGUF"

DEFAULT_PROMPT = (
    "Transcribe the Myanmar text in this image accurately into clean Unicode text. "
    "Preserve line breaks, punctuation, and structural layout."
)


def _is_timeout_error(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return True
    if isinstance(exc, urllib.error.URLError) and isinstance(
        exc.reason, (TimeoutError, socket.timeout)
    ):
        return True
    return False


class OllamaBackend(BaseOCRBackend):
    """Backend for Ollama-hosted Vision-Language Models."""

    def __init__(
        self,
        model: str = DEFAULT_OLLAMA_MODEL,
        endpoint: str = "http://127.0.0.1:11434",
        timeout: int = 120,
        retries: int = 1,
    ):
        self.model = model
        self.endpoint = endpoint.rstrip("/")
        self.timeout = timeout
        self.retries = max(0, retries)

    def ocr_image(self, image: Image.Image, prompt: str | None = None) -> str:
        buffered = io.BytesIO()
        image.save(buffered, format="JPEG", quality=95)
        img_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")

        p = prompt or DEFAULT_PROMPT
        payload = json.dumps({
            "model": self.model,
            "prompt": p,
            "images": [img_b64],
            "stream": False,
            "options": {
                "temperature": 0.0,
                "repeat_penalty": 1.1,
            }
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{self.endpoint}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
        )

        attempts = self.retries + 1
        last_exc: BaseException | None = None
        for attempt in range(attempts):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    return data.get("response", "").strip()
            except Exception as exc:
                if not _is_timeout_error(exc):
                    raise
                last_exc = exc
                if attempt + 1 < attempts:
                    continue

        raise TimeoutError(
            f"Ollama request to {self.endpoint}/api/generate timed out after "
            f"{self.timeout}s ({attempts} attempt(s)). Model '{self.model}' may "
            f"still be cold-loading; retry with a larger timeout."
        ) from last_exc
