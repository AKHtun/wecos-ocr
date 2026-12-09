"""Second-pass multimodal VLM proofreader with protected-span abstention.

Reads a page image alongside an initial OCR draft (such as Tesseract output)
to fix glyph errors while soft-failing to the original draft on loop, empty,
or truncated replies and reverting uncertified edits inside protected spans.
"""
from __future__ import annotations

import base64
import io
import json
import logging
import urllib.request
from collections.abc import Callable

from PIL import Image

from .loop import is_repetitive_loop
from .protected_spans import restore_protected_spans

_logger = logging.getLogger("wecos_ocr.proofread")

DEFAULT_PROOFREAD_MODEL = "gemma4:31b"
DEFAULT_PROOFREAD_TIMEOUT = 180
# Reject proofread replies that silently shrink a finished OCR page (num_predict
# truncation, partial decode). Tunable; 0.70 keeps near-parity corrections.
PROOFREAD_MIN_KEEP_RATIO = 0.70

PROOFREAD_SYSTEM = (
    "You are a Myanmar OCR proofreader. The user gives a page image and a noisy "
    "OCR draft. Correct glyph errors so the text matches the image. "
    "Keep the original lineation and meaning. Do not invent new verses. "
    "Do not translate. Output only the corrected Myanmar text."
)


def _accept_proofread(out: str | None, draft: str) -> tuple[bool, str]:
    """Accept only non-empty, non-loop, non-truncating proofread output."""
    cleaned = (out or "").strip()
    if not cleaned:
        return False, "empty or repetitive"
    if is_repetitive_loop(cleaned):
        return False, "empty or repetitive"
    draft_len = len((draft or "").strip())
    if draft_len and len(cleaned) < PROOFREAD_MIN_KEEP_RATIO * draft_len:
        return False, f"truncated ({len(cleaned)}/{draft_len} chars)"
    return True, ""


def proofread_draft(
    image: Image.Image,
    draft: str,
    *,
    model: str = DEFAULT_PROOFREAD_MODEL,
    timeout: int = DEFAULT_PROOFREAD_TIMEOUT,
    fn: Callable[..., str] | None = None,
    guard_protected: bool = True,
) -> str:
    """Return a corrected draft, or the original draft if proofreading is impossible."""
    if not (draft or "").strip():
        return draft
    if fn is not None:
        try:
            out = fn(image, draft)
        except Exception as exc:
            _logger.warning("proofreader raised: %s", exc)
            return draft
        ok, _ = _accept_proofread(out, draft)
        if ok:
            cleaned = (out or "").strip()
            if guard_protected:
                cleaned, abstentions = restore_protected_spans(draft, cleaned)
                if abstentions:
                    _logger.info("proofread abstained on %d protected span(s)", len(abstentions))
            return cleaned
        return draft
    try:
        out = _ollama_proofread(image, draft, model=model, timeout=timeout)
    except Exception as exc:
        _logger.warning("proofreader raised: %s", exc)
        return draft
    ok, _ = _accept_proofread(out, draft)
    if ok:
        cleaned = out.strip()
        if guard_protected:
            cleaned, abstentions = restore_protected_spans(draft, cleaned)
            if abstentions:
                _logger.info("proofread abstained on %d protected span(s)", len(abstentions))
        return cleaned
    return draft


def _ollama_proofread(image: Image.Image, draft: str, *, model: str, timeout: int) -> str:
    if image.mode != "RGB":
        image = image.convert("RGB")
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=95)
    img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": PROOFREAD_SYSTEM},
            {
                "role": "user",
                "content": "Correct this OCR draft to match the image:\n\n" + draft,
                "images": [img_b64],
            },
        ],
        "stream": False,
        "think": False,
        "options": {
            "temperature": 0.2,
            "top_p": 0.9,
            "num_predict": 1024,
        },
    }
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    err = data.get("error")
    if err:
        raise RuntimeError(f"Ollama error: {err}")
    return ((data.get("message") or {}).get("content") or "").strip()
