"""OCR decode guards and short-crop padding diagnostics (MIT).

Never silently repair diplomatic OCR: repetition or length-cap decode failures
must be flagged or rejected cleanly rather than truncated and accepted.
"""
from __future__ import annotations

from html.parser import HTMLParser
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from PIL import Image


class OCRDecodeGuardError(RuntimeError):
    """Raised when an OCR decode output triggers the fail-closed decode guard."""

    def __init__(self, message: str, *, report: dict[str, Any]) -> None:
        super().__init__(message)
        self.report = report


def edit_distance(a: str, b: str) -> int:
    """Compute Levenshtein character edit distance between ``a`` and ``b``."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        nxt = [i]
        for j, y in enumerate(b, 1):
            nxt.append(min(nxt[-1] + 1, row[j] + 1, row[j - 1] + (x != y)))
        row = nxt
    return row[-1]


def cer(reference: str, hypothesis: str) -> dict[str, Any]:
    """Compute character error rate and track empty-reference false positives."""
    if not reference:
        return {
            "distance": len(hypothesis),
            "reference_length": 0,
            "cer": None,
            "empty_reference_false_positive": bool(hypothesis),
        }
    d = edit_distance(reference, hypothesis)
    return {
        "distance": d,
        "reference_length": len(reference),
        "cer": d / len(reference),
    }


def repeated_suffix(text: str, min_repeats: int = 6, max_period: int = 80) -> dict[str, Any] | None:
    """Detect exact trailing repetition cycles (e.g. VLM-OCR decoder loops)."""
    for n in range(1, min(max_period, len(text) // min_repeats) + 1):
        unit = text[-n:]
        if unit.strip() and text.endswith(unit * min_repeats):
            return {"period": n, "unit": unit, "min_repeats": min_repeats}
    return None


def decode_gate(text: str, finish_reason: str | None = None) -> dict[str, Any]:
    """Gate raw OCR output on repetition collapse or token-limit truncation."""
    repeat = repeated_suffix(text)
    truncated = finish_reason in ("length", "max_tokens")
    triggered = bool(repeat or truncated)
    return {
        "status": "RETRY_WITH_CONTEXT_OR_REVIEW" if triggered else "NO_GUARD_TRIGGER",
        "repeat": repeat,
        "truncated": truncated,
        "accepted_text": None if triggered else text,
        "warning": "NO_GUARD_TRIGGER is not an accuracy guarantee.",
    }


def canvas_plan(width: int, height: int, pad_ratio: float = 0.25, minimum_side: int = 512) -> dict[str, Any]:
    """Plan a non-scaling white canvas expansion for sparse/short OCR crops."""
    if min(width, height) <= 0 or pad_ratio < 0 or minimum_side < 1:
        raise ValueError("Invalid geometry")
    xpad = round(width * pad_ratio)
    ypad = round(height * pad_ratio)
    w = max(width + 2 * xpad, minimum_side)
    h = max(height + 2 * ypad, minimum_side)
    x = (w - width) // 2
    y = (h - height) // 2
    return {
        "canvas_width": w,
        "canvas_height": h,
        "crop_box": [x, y, x + width, y + height],
        "scale": 1.0,
        "background": "white",
        "synthetic_text_added": False,
    }


def deproject_box(box: list[int] | tuple[int, int, int, int], plan: dict[str, Any]) -> list[int]:
    """Map canvas-relative coordinates back into original crop coordinates."""
    x, y, _, _ = plan["crop_box"]
    return [box[0] - x, box[1] - y, box[2] - x, box[3] - y]


def pad_image_for_ocr(
    image: Image.Image,
    *,
    pad_ratio: float = 0.25,
    minimum_side: int = 512,
) -> tuple[Image.Image, dict[str, Any]]:
    """Center ``image`` on a white RGB canvas without rescaling glyphs."""
    from PIL import Image as _PILImage

    rgb = image.convert("RGB") if image.mode != "RGB" else image
    plan = canvas_plan(rgb.width, rgb.height, pad_ratio=pad_ratio, minimum_side=minimum_side)
    canvas = _PILImage.new("RGB", (plan["canvas_width"], plan["canvas_height"]), "white")
    x, y, _, _ = plan["crop_box"]
    canvas.paste(rgb, (x, y))
    return canvas, plan


class _Text(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []

    def handle_data(self, data: str) -> None:
        self.out.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag in ("div", "p", "tr"):
            self.out.append("\n")

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "br":
            self.out.append("\n")


def html_text(text: str) -> str:
    """Strip HTML tags cleanly for plain-text comparison without scoring markup."""
    p = _Text()
    p.feed(text)
    p.close()
    return "".join(p.out).strip("\n")


def bucket(reference: str) -> str:
    """Assign character-length evaluation bucket (empty / 1-12 / 13-32 / 33-80 / 81+)."""
    n = len(reference)
    return "empty" if n == 0 else "1-12" if n <= 12 else "13-32" if n <= 32 else "33-80" if n <= 80 else "81+"


__all__ = [
    "OCRDecodeGuardError",
    "bucket",
    "canvas_plan",
    "cer",
    "decode_gate",
    "deproject_box",
    "edit_distance",
    "html_text",
    "pad_image_for_ocr",
    "repeated_suffix",
]
