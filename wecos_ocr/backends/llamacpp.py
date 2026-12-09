"""llama.cpp OpenAI-compatible multimodal OCR backend (e.g. Surya Burmese GGUF)."""
from __future__ import annotations

import base64
import html
import io
import json
import os
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from typing import Optional

from PIL import Image

from ..ocr_guards import OCRDecodeGuardError, decode_gate
from .base import BaseOCRBackend

DEFAULT_SURYA_PROMPT = (
    "OCR this image to HTML. Each block is a div with data-label and "
    "data-bbox (x0 y0 x1 y1, normalized 0-1000)."
)
DEFAULT_LLAMACPP_ENDPOINT = "http://127.0.0.1:8091"

_BLOCK_TAGS = frozenset({
    "article",
    "blockquote",
    "br",
    "div",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "li",
    "p",
    "section",
    "tr",
})
_CELL_TAGS = frozenset({"td", "th"})
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_PROXY_ENV_KEYS = ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY")


class _HTMLTextExtractor(HTMLParser):
    """Extract readable plain text from Surya block HTML output."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in _BLOCK_TAGS:
            if self._chunks and not self._chunks[-1].endswith("\n"):
                self._chunks.append("\n")
        elif t in _CELL_TAGS:
            if self._chunks and not self._chunks[-1].endswith((" ", "\t", "\n")):
                self._chunks.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in _BLOCK_TAGS:
            if self._chunks and not self._chunks[-1].endswith("\n"):
                self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        self._chunks.append(data)

    def text(self) -> str:
        raw = html.unescape("".join(self._chunks))
        lines = [line.strip() for line in raw.splitlines()]
        return "\n".join(line for line in lines if line)


def strip_html_text(text: str) -> str:
    """Strip Surya `<div data-label=... data-bbox=...>` wrappers to plain text."""
    if not text:
        return ""
    parser = _HTMLTextExtractor()
    parser.feed(text)
    parser.close()
    return parser.text()


def _normalize_surya_label(label: str) -> str:
    return "".join(ch for ch in (label or "").lower() if ch.isalnum())


class _SuryaMarkdownParser(HTMLParser):
    """Convert Surya labeled `<div data-label=...>` HTML blocks into structured Markdown."""

    def __init__(self, *, drop_headers_footers: bool = True) -> None:
        super().__init__(convert_charrefs=True)
        self.drop_headers_footers = drop_headers_footers
        self._blocks: list[str] = []
        self._div_stack: list[tuple[str, bool]] = []
        self._block_buf: list[str] = []
        self._in_table = False
        self._table_rows: list[list[str]] = []
        self._cur_row: list[str] | None = None
        self._cell_buf: list[str] | None = None

    def _flush_block(self, label_norm: str) -> None:
        raw = html.unescape("".join(self._block_buf))
        self._block_buf.clear()
        text = "\n".join(line.strip() for line in raw.splitlines() if line.strip()).strip()
        if not text:
            return
        if label_norm in ("pageheader", "pagefooter"):
            if self.drop_headers_footers:
                return
            self._blocks.append(text)
        elif label_norm == "title":
            self._blocks.append(f"# {text}")
        elif label_norm == "sectionheader":
            self._blocks.append(f"## {text}")
        elif label_norm == "listitem":
            if text.startswith(("- ", "* ")) or (
                len(text) > 2 and text[0].isdigit() and text[1:3] in (". ", ") ")
            ):
                self._blocks.append(text)
            else:
                self._blocks.append(f"- {text}")
        elif label_norm == "footnote":
            quoted = "\n".join(f"> {line}" for line in text.splitlines())
            self._blocks.append(quoted)
        else:
            self._blocks.append(text)

    def _flush_table(self) -> None:
        rows = [r for r in self._table_rows if any(c for c in r)]
        self._table_rows.clear()
        if not rows:
            return
        cols = max(len(r) for r in rows)
        padded = [r + [""] * (cols - len(r)) for r in rows]
        header = padded[0]
        sep = ["---"] * cols
        lines = [
            "| " + " | ".join(header) + " |",
            "| " + " | ".join(sep) + " |",
        ]
        for row in padded[1:]:
            lines.append("| " + " | ".join(row) + " |")
        self._blocks.append("\n".join(lines))

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if t == "div":
            label_norm = _normalize_surya_label(attr_map.get("data-label", ""))
            is_top_labeled = bool(label_norm) and not self._div_stack
            if is_top_labeled and self._block_buf:
                self._flush_block("")
            self._div_stack.append((label_norm, is_top_labeled))
            return
        if t == "table":
            if self._block_buf:
                cur_label = self._div_stack[-1][0] if self._div_stack else ""
                self._flush_block(cur_label)
            self._in_table = True
            self._table_rows = []
            return
        if self._in_table:
            if t == "tr":
                self._cur_row = []
            elif t in _CELL_TAGS and self._cur_row is not None:
                self._cell_buf = []
            elif t == "br" and self._cell_buf is not None:
                self._cell_buf.append(" ")
            return
        if t in ("h1", "h2", "h3", "h4", "h5", "h6") and not self._div_stack:
            if self._block_buf:
                self._flush_block("")
        elif t == "br":
            self._block_buf.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "div":
            if self._div_stack:
                label_norm, is_top = self._div_stack.pop()
                if is_top:
                    self._flush_block(label_norm)
            return
        if t == "table" and self._in_table:
            self._in_table = False
            self._cur_row = None
            self._cell_buf = None
            self._flush_table()
            return
        if self._in_table:
            if t in _CELL_TAGS and self._cell_buf is not None and self._cur_row is not None:
                cell = " ".join(html.unescape("".join(self._cell_buf)).split())
                self._cur_row.append(cell.replace("|", "\\|"))
                self._cell_buf = None
            elif t == "tr" and self._cur_row is not None:
                self._table_rows.append(self._cur_row)
                self._cur_row = None
            return
        if t in ("p", "li", "blockquote", "h1", "h2", "h3", "h4", "h5", "h6") and not self._div_stack:
            label = {"h1": "title", "h2": "sectionheader", "li": "listitem", "blockquote": "footnote"}.get(t, "")
            self._flush_block(label)

    def handle_data(self, data: str) -> None:
        if self._in_table:
            if self._cell_buf is not None:
                self._cell_buf.append(data)
            return
        self._block_buf.append(data)

    def markdown(self) -> str:
        if self._in_table:
            self._flush_table()
        if self._block_buf:
            self._flush_block(self._div_stack[-1][0] if self._div_stack else "")
        return "\n\n".join(b for b in self._blocks if b)


def html_to_markdown(text: str, *, drop_headers_footers: bool = True) -> str:
    """Convert Surya `<div data-label=... data-bbox=...>` HTML into structured Markdown."""
    if not text:
        return ""
    parser = _SuryaMarkdownParser(drop_headers_footers=drop_headers_footers)
    parser.feed(text)
    parser.close()
    return parser.markdown()


def _open_url(req: urllib.request.Request, timeout: int):
    """Open loopback llama-server requests without proxy contamination."""
    host = (urllib.parse.urlsplit(req.full_url).hostname or "").lower()
    if host in _LOOPBACK_HOSTS and any(os.environ.get(k) for k in _PROXY_ENV_KEYS):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)


_VALID_OUTPUT_FORMATS = frozenset({"plain", "markdown", "raw"})


class LlamaCppBackend(BaseOCRBackend):
    """OpenAI-compatible `/v1/chat/completions` client for GGUF vision OCR models."""

    def __init__(
        self,
        model: str = "surya-ocr-burmese",
        endpoint: str = DEFAULT_LLAMACPP_ENDPOINT,
        timeout: int = 120,
        strip_html: bool = True,
        output_format: str | None = None,
        drop_headers_footers: bool = True,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        reject_on_guard_trigger: bool = False,
    ) -> None:
        resolved_format = output_format if output_format is not None else ("plain" if strip_html else "raw")
        if resolved_format not in _VALID_OUTPUT_FORMATS:
            raise ValueError(
                f"Unsupported output_format {resolved_format!r}; expected one of {sorted(_VALID_OUTPUT_FORMATS)}"
            )
        self.model = model
        self.endpoint = endpoint.rstrip("/")
        self.timeout = timeout
        self.strip_html = strip_html
        self.output_format = resolved_format
        self.drop_headers_footers = drop_headers_footers
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.reject_on_guard_trigger = reject_on_guard_trigger
        self.last_guard_report: dict | None = None

    def _format_raw_text(self, raw_text: str) -> str:
        if self.output_format == "markdown":
            return html_to_markdown(raw_text, drop_headers_footers=self.drop_headers_footers)
        if self.output_format == "plain":
            return strip_html_text(raw_text)
        return raw_text

    def _invoke_completion(self, image: Image.Image, prompt: Optional[str] = None) -> tuple[str, str | None]:
        if image.mode != "RGB":
            image = image.convert("RGB")
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        img_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt or DEFAULT_SURYA_PROMPT},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{img_b64}"},
                        },
                    ],
                }
            ],
            "stream": False,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        req = urllib.request.Request(
            f"{self.endpoint}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with _open_url(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        err = data.get("error")
        if err:
            raise RuntimeError(f"llama.cpp error: {err}")
        choices = data.get("choices") or [{}]
        choice0 = choices[0] or {}
        message = choice0.get("message") or {}
        raw_text = (message.get("content") or "").strip()
        finish_reason = choice0.get("finish_reason")
        return raw_text, finish_reason

    def ocr_image(self, image: Image.Image, prompt: Optional[str] = None) -> str:
        raw_text, finish_reason = self._invoke_completion(image, prompt=prompt)
        guard = decode_gate(raw_text, finish_reason=finish_reason)
        self.last_guard_report = guard
        if self.reject_on_guard_trigger and guard["status"] != "NO_GUARD_TRIGGER":
            raise OCRDecodeGuardError(
                f"OCR decode guard triggered ({guard['status']}); refusing silent repair",
                report=guard,
            )
        return self._format_raw_text(raw_text)

    def ocr_image_guarded(self, image: Image.Image, prompt: Optional[str] = None) -> dict:
        """Run OCR and return formatted text (None on guard trigger) alongside guard metadata."""
        raw_text, finish_reason = self._invoke_completion(image, prompt=prompt)
        guard = decode_gate(raw_text, finish_reason=finish_reason)
        self.last_guard_report = guard
        formatted = self._format_raw_text(raw_text) if guard["status"] == "NO_GUARD_TRIGGER" else None
        return {
            "text": formatted,
            "raw_text": raw_text,
            "guard": guard,
            "finish_reason": finish_reason,
        }
