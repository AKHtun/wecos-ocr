"""Standalone EN <-> MY Markdown & PDF translation pipeline with register and fidelity gates.

Uses standard-library HTTP clients against local Ollama (e.g. ``tencent/Hy-MT3-30B-A3B``),
``llama-server`` / OpenAI-compatible endpoints, or custom callables—zero extra dependencies.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import socket
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from .backends.ollama import DEFAULT_OLLAMA_MODEL
from .epub_export import export_markdown_to_epub
from .linguistics import clean_myanmar_canonical
from .linguistics.register_checker import audit as audit_register
from .linguistics.register_checker import script_flags
from .loop import is_repetitive_loop
from .pipeline import convert_pdf_to_md, transcribe

DEFAULT_TRANSLATE_MODEL = "hf.co/tencent/Hy-MT3-30B-A3B-GGUF:Q4_K_M"
DEFAULT_OLLAMA_ENDPOINT = "http://127.0.0.1:11434"
DEFAULT_OPENAI_ENDPOINT = "http://127.0.0.1:8080"

_REAL_URLOPEN = urllib.request.urlopen
_LOOPBACK_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_PROXY_ENV_KEYS = ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY")

_URL_RE = re.compile(r"https?://[^\s)>\]\"']+")
_PAGE_HEADING_RE = re.compile(r"^##\s+Page\s+\d+\b.*$", re.IGNORECASE)
_HR_RE = re.compile(r"^\s*(?:---+|\*\*\*+|___+)\s*$")
_LANG_NAMES = {
    "auto": "the source language",
    "en": "English",
    "my": "Burmese (Myanmar)",
}


@dataclass
class TranslationResult:
    """Structured output for text, Markdown, or PDF translation runs."""

    text: str
    source_lang: str
    target_lang: str
    backend: str
    model: str
    bilingual: bool = False
    audit: dict[str, Any] = field(default_factory=dict)
    output_path: Path | None = None
    epub_path: Path | None = None


def _is_timeout_error(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return True
    if isinstance(exc, urllib.error.URLError) and isinstance(
        exc.reason, (TimeoutError, socket.timeout)
    ):
        return True
    return False


def _open_url(req: urllib.request.Request, timeout: int):
    """Open loopback HTTP requests without proxy interference unless urlopen is monkeypatched."""
    host = (urllib.parse.urlsplit(req.full_url).hostname or "").lower()
    if (
        urllib.request.urlopen is _REAL_URLOPEN
        and host in _LOOPBACK_HOSTS
        and any(os.environ.get(k) for k in _PROXY_ENV_KEYS)
    ):
        return _LOOPBACK_OPENER.open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)


def _detect_source_lang(text: str) -> str:
    non_ws = [c for c in text if not c.isspace()]
    if not non_ws:
        return "en"
    my_count = sum(1 for c in non_ws if "\u1000" <= c <= "\u109F")
    return "my" if (my_count / len(non_ws)) >= 0.15 else "en"


def build_translation_prompt(
    text: str,
    *,
    source_lang: str = "auto",
    target_lang: str = "my",
    register: str | None = None,
) -> tuple[str, str]:
    """Build (system_prompt, user_prompt) preserving formatting, URLs, numbers, and register."""
    if register not in (None, "formal", "colloquial"):
        raise ValueError(f"Unsupported register {register!r}; expected None, 'formal', or 'colloquial'")
    src_label = _LANG_NAMES.get(source_lang, source_lang)
    tgt_label = _LANG_NAMES.get(target_lang, target_lang)

    register_note = ""
    if target_lang == "my":
        if register == "formal":
            register_note = (
                " Use formal written Burmese literary register (e.g. သည်, ၏, ၍, ၌) "
                "and avoid colloquial sentence endings (တယ်, ရဲ့)."
            )
        elif register == "colloquial":
            register_note = (
                " Use natural spoken Burmese colloquial register (e.g. တယ်, ရဲ့) "
                "consistently without switching to literary သည်/၏."
            )

    system_prompt = (
        f"You are a precise document translator converting {src_label} into {tgt_label}.{register_note} "
        "Preserve all URLs, ISO/ASTM standard identifiers, numbers, units, and Markdown prefixes (#, ##, -, >). "
        "Output ONLY the translated text with no preambles, notes, or commentary."
    )
    user_prompt = f"Translate the following text into {tgt_label}:\n\n{text}"
    return system_prompt, user_prompt


class BaseTranslator(ABC):
    """Abstract interface for document translation backends."""

    @abstractmethod
    def translate(
        self,
        text: str,
        *,
        source_lang: str = "auto",
        target_lang: str = "my",
        register: str | None = None,
    ) -> str:
        """Translate a single text block and return translated text."""


class OllamaTranslator(BaseTranslator):
    """Ollama `/api/chat` client for local translation models (e.g. Hy-MT3-30B-A3B)."""

    def __init__(
        self,
        model: str = DEFAULT_TRANSLATE_MODEL,
        endpoint: str = DEFAULT_OLLAMA_ENDPOINT,
        timeout: int = 180,
        retries: int = 1,
        temperature: float = 0.2,
    ) -> None:
        self.model = model
        self.endpoint = endpoint.rstrip("/")
        self.timeout = timeout
        self.retries = max(0, retries)
        self.temperature = temperature

    def translate(
        self,
        text: str,
        *,
        source_lang: str = "auto",
        target_lang: str = "my",
        register: str | None = None,
    ) -> str:
        system_prompt, user_prompt = build_translation_prompt(
            text, source_lang=source_lang, target_lang=target_lang, register=register
        )
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {"temperature": self.temperature},
        }
        req = urllib.request.Request(
            f"{self.endpoint}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        for attempt in range(self.retries + 1):
            try:
                with _open_url(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                err = data.get("error")
                if err:
                    raise RuntimeError(f"Ollama error: {err}")
                msg = data.get("message") or {}
                return (msg.get("content") or data.get("response") or "").strip()
            except Exception as exc:
                if _is_timeout_error(exc):
                    if attempt < self.retries:
                        continue
                    raise TimeoutError(
                        f"Ollama translation request timed out after {self.timeout}s "
                        "(the model may still be cold-loading); increase timeout or retry."
                    ) from exc
                raise
        return ""


class OpenAICompatibleTranslator(BaseTranslator):
    """OpenAI `/v1/chat/completions` client for llama-server, vLLM, or cloud providers."""

    def __init__(
        self,
        model: str = DEFAULT_TRANSLATE_MODEL,
        endpoint: str = DEFAULT_OPENAI_ENDPOINT,
        api_key: str | None = None,
        timeout: int = 180,
        retries: int = 1,
        temperature: float = 0.2,
    ) -> None:
        self.model = model
        self.endpoint = endpoint.rstrip("/")
        self.api_key = (
            api_key
            or os.environ.get("WECOS_TRANSLATE_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
        )
        self.timeout = timeout
        self.retries = max(0, retries)
        self.temperature = temperature

    def translate(
        self,
        text: str,
        *,
        source_lang: str = "auto",
        target_lang: str = "my",
        register: str | None = None,
    ) -> str:
        system_prompt, user_prompt = build_translation_prompt(
            text, source_lang=source_lang, target_lang=target_lang, register=register
        )
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "temperature": self.temperature,
        }
        req = urllib.request.Request(
            f"{self.endpoint}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
        )
        for attempt in range(self.retries + 1):
            try:
                with _open_url(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                err = data.get("error")
                if err:
                    raise RuntimeError(f"OpenAI-compatible endpoint error: {err}")
                choices = data.get("choices") or [{}]
                msg = (choices[0] or {}).get("message") or {}
                return (msg.get("content") or "").strip()
            except Exception as exc:
                if _is_timeout_error(exc):
                    if attempt < self.retries:
                        continue
                    raise TimeoutError(
                        f"Translation endpoint timed out after {self.timeout}s; increase timeout or retry."
                    ) from exc
                raise
        return ""


def _get_translator(name: str, **kwargs) -> BaseTranslator:
    key = name.lower()
    if key == "ollama":
        return OllamaTranslator(**kwargs)
    if key in ("openai", "openai-compatible"):
        return OpenAICompatibleTranslator(**kwargs)
    raise ValueError(f"Unknown translation backend: {name}. Supported: 'ollama', 'openai'")


def audit_translation_block(
    source: str,
    translated: str,
    *,
    target_lang: str,
    register: str | None = None,
) -> dict[str, Any]:
    """Run non-destructive quality, register, URL, and script-leak checks on one block."""
    src_urls = _URL_RE.findall(source or "")
    missing_urls = [u for u in src_urls if u not in (translated or "")]
    loop_detected = is_repetitive_loop(translated or "")
    report: dict[str, Any] = {
        "missing_urls": missing_urls,
        "loop_detected": loop_detected,
    }
    if target_lang == "my":
        reg = audit_register(translated or "", target=register)
        scr = script_flags(translated or "")
        report["register"] = reg
        report["scripts"] = scr
        report["register_violations"] = reg["target_violations"]
        report["thai_positions"] = scr["thai_positions"]
        report["other_myanmar_script_positions"] = scr["other_myanmar_script_positions"]
    return report


def translate_text(
    text: str,
    *,
    source_lang: str = "auto",
    target_lang: str = "my",
    backend: str | BaseTranslator = "ollama",
    model: str = DEFAULT_TRANSLATE_MODEL,
    register: str | None = None,
    translate_fn: Callable[[str], str] | None = None,
    **backend_kwargs,
) -> TranslationResult:
    """Translate a single string and attach register/fidelity audit metadata."""
    resolved_src = _detect_source_lang(text) if source_lang == "auto" else source_lang

    if translate_fn is not None:
        raw_out = translate_fn(text)
        backend_name = getattr(translate_fn, "__name__", "callable")
        used_model = model
    elif isinstance(backend, BaseTranslator):
        raw_out = backend.translate(
            text, source_lang=resolved_src, target_lang=target_lang, register=register
        )
        backend_name = type(backend).__name__
        used_model = getattr(backend, "model", model)
    else:
        kw = dict(backend_kwargs)
        kw.setdefault("model", model)
        translator = _get_translator(backend, **kw)
        raw_out = translator.translate(
            text, source_lang=resolved_src, target_lang=target_lang, register=register
        )
        backend_name = backend
        used_model = getattr(translator, "model", model)

    out_text = clean_myanmar_canonical(raw_out) if target_lang == "my" else raw_out.strip()
    audit = audit_translation_block(text, out_text, target_lang=target_lang, register=register)
    return TranslationResult(
        text=out_text,
        source_lang=resolved_src,
        target_lang=target_lang,
        backend=backend_name,
        model=used_model,
        bilingual=False,
        audit=audit,
    )


def _split_frontmatter(md_text: str) -> tuple[str, str]:
    """Return (frontmatter_with_trailing_newlines_or_empty, remaining_body)."""
    if not md_text.startswith("---"):
        return "", md_text
    lines = md_text.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        return "", md_text
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            return "".join(lines[: idx + 1]), "".join(lines[idx + 1 :]).lstrip("\r\n")
    return "", md_text


def _tokenize_markdown_blocks(body: str) -> list[tuple[str, str]]:
    """Split Markdown body into [('raw'|'translate', content), ...] preserving structure."""
    if not body:
        return []
    segments: list[tuple[str, str]] = []
    lines = body.splitlines()
    buf: list[str] = []
    in_fence = False
    fence_marker = ""
    fence_buf: list[str] = []

    def _flush_buf() -> None:
        if not buf:
            return
        block = "\n".join(buf).strip()
        buf.clear()
        if not block:
            return
        if _HR_RE.match(block) or _PAGE_HEADING_RE.match(block):
            segments.append(("raw", block))
        else:
            segments.append(("translate", block))

    for line in lines:
        stripped = line.strip()
        if not in_fence and (stripped.startswith("```") or stripped.startswith("~~~")):
            _flush_buf()
            in_fence = True
            fence_marker = stripped[:3]
            fence_buf = [line]
            continue
        if in_fence:
            fence_buf.append(line)
            if stripped.startswith(fence_marker):
                segments.append(("raw", "\n".join(fence_buf)))
                fence_buf.clear()
                in_fence = False
                fence_marker = ""
            continue
        if not stripped:
            _flush_buf()
            continue
        if _PAGE_HEADING_RE.match(stripped):
            _flush_buf()
            segments.append(("raw", stripped))
            continue
        buf.append(line)

    if fence_buf:
        segments.append(("raw", "\n".join(fence_buf)))
    _flush_buf()
    return segments


def _format_bilingual_block(source: str, translated: str) -> str:
    quoted = "\n".join(f"> {ln}" if ln.strip() else ">" for ln in source.splitlines())
    return f"{quoted}\n\n{translated}"


def _translation_cache_identity(
    content: str,
    *,
    source_lang: str,
    target_lang: str,
    register: str | None,
    backend: str | BaseTranslator,
    model: str,
    translate_fn: Callable[[str], str] | None,
    backend_kwargs: dict[str, Any],
) -> dict[str, Any]:
    backend_name = "callable" if translate_fn is not None else backend if isinstance(backend, str) else type(backend).__name__
    resolved_model = model if isinstance(backend, str) or translate_fn is not None else getattr(backend, "model", model)
    if translate_fn is not None:
        endpoint = None
        temperature = None
        timeout = None
        retries = None
        api_key = None
    elif isinstance(backend, str):
        backend_key = backend.lower()
        default_endpoint = (
            DEFAULT_OPENAI_ENDPOINT
            if backend_key in ("openai", "openai-compatible")
            else DEFAULT_OLLAMA_ENDPOINT
        )
        endpoint = backend_kwargs.get("endpoint", default_endpoint)
        temperature = backend_kwargs.get("temperature", 0.2)
        timeout = backend_kwargs.get("timeout", 180)
        retries = backend_kwargs.get("retries", 1)
        api_key = backend_kwargs.get("api_key")
        if backend_key in ("openai", "openai-compatible") and not api_key:
            api_key = os.environ.get("WECOS_TRANSLATE_API_KEY") or os.environ.get("OPENAI_API_KEY")
    else:
        endpoint = getattr(backend, "endpoint", None)
        temperature = getattr(backend, "temperature", None)
        timeout = getattr(backend, "timeout", None)
        retries = getattr(backend, "retries", None)
        api_key = getattr(backend, "api_key", None)
    return {
        "source_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        "source_lang": source_lang,
        "target_lang": target_lang,
        "register": register,
        "backend": backend_name,
        "model": resolved_model,
        "endpoint": endpoint.rstrip("/") if isinstance(endpoint, str) else endpoint,
        "temperature": temperature,
        "timeout": timeout,
        "retries": retries,
        "api_key_sha256": hashlib.sha256(api_key.encode("utf-8")).hexdigest() if api_key else None,
    }


def _valid_cached_audit(audit: dict[str, Any], target_lang: str) -> bool:
    required_types: dict[str, type] = {
        "missing_urls": list,
        "loop_detected": bool,
    }
    if target_lang == "my":
        required_types.update(
            {
                "register": dict,
                "scripts": dict,
                "register_violations": list,
                "thai_positions": list,
                "other_myanmar_script_positions": list,
            }
        )
    if any(key not in audit or not isinstance(audit[key], expected) for key, expected in required_types.items()):
        return False
    if not all(isinstance(url, str) for url in audit["missing_urls"]):
        return False
    if target_lang == "my":
        return all(
            isinstance(violation, dict) for violation in audit["register_violations"]
        ) and all(
            type(position) is int
            for key in ("thai_positions", "other_myanmar_script_positions")
            for position in audit[key]
        )
    return True


def translate_markdown(
    md_text_or_path: str | Path,
    *,
    output_md: str | Path | None = None,
    source_lang: str = "auto",
    target_lang: str = "my",
    backend: str | BaseTranslator = "ollama",
    model: str = DEFAULT_TRANSLATE_MODEL,
    register: str | None = None,
    bilingual: bool = False,
    checkpoint_dir: str | Path | None = None,
    resume: bool = True,
    translate_fn: Callable[[str], str] | None = None,
    **backend_kwargs,
) -> TranslationResult:
    """Translate Markdown text or file block-by-block with optional bilingual output and checkpoints."""
    if isinstance(md_text_or_path, Path):
        if not md_text_or_path.is_file():
            raise FileNotFoundError(f"Markdown file not found: {md_text_or_path}")
        raw_md = md_text_or_path.read_text(encoding="utf-8")
    elif (
        isinstance(md_text_or_path, str)
        and "\n" not in md_text_or_path
        and len(md_text_or_path) < 260
        and Path(md_text_or_path).is_file()
    ):
        raw_md = Path(md_text_or_path).read_text(encoding="utf-8")
    else:
        raw_md = str(md_text_or_path)

    frontmatter, body = _split_frontmatter(raw_md)
    segments = _tokenize_markdown_blocks(body)
    resolved_src = _detect_source_lang(body) if source_lang == "auto" else source_lang

    auto_ckpt = False
    ckpt_path: Path | None = None
    if checkpoint_dir is not None:
        ckpt_path = Path(checkpoint_dir)
    elif output_md is not None:
        out_p = Path(output_md)
        ckpt_path = out_p.parent / f".{out_p.name}.checkpoints"
        auto_ckpt = True
    if ckpt_path is not None:
        ckpt_path.mkdir(parents=True, exist_ok=True)

    rendered_blocks: list[str] = []
    block_warnings: list[dict[str, Any]] = []
    total_blocks = 0
    resumed_blocks = 0
    loop_warnings = 0
    register_violations = 0
    thai_script_leaks = 0
    missing_urls = 0
    used_backend = backend if isinstance(backend, str) else type(backend).__name__
    used_model = model

    for kind, content in segments:
        if kind == "raw":
            rendered_blocks.append(content)
            continue

        total_blocks += 1
        ckpt_file = ckpt_path / f"block_{total_blocks:05d}.json" if ckpt_path is not None else None
        cache_identity = _translation_cache_identity(
            content,
            source_lang=resolved_src,
            target_lang=target_lang,
            register=register,
            backend=backend,
            model=model,
            translate_fn=translate_fn,
            backend_kwargs=backend_kwargs,
        )
        if resume and ckpt_file is not None and ckpt_file.is_file():
            try:
                cached = json.loads(ckpt_file.read_text(encoding="utf-8"))
                if (
                    isinstance(cached, dict)
                    and isinstance(cached.get("translated"), str)
                    and isinstance(cached.get("audit"), dict)
                    and _valid_cached_audit(cached["audit"], target_lang)
                    and all(cached.get(key) == value for key, value in cache_identity.items())
                ):
                    translated = cached["translated"]
                    audit = cached["audit"]
                    resumed_blocks += 1
                else:
                    cached = None
            except (json.JSONDecodeError, KeyError, OSError, UnicodeDecodeError):
                cached = None
        else:
            cached = None

        if cached is None:
            res = translate_text(
                content,
                source_lang=resolved_src,
                target_lang=target_lang,
                backend=backend,
                model=model,
                register=register,
                translate_fn=translate_fn,
                **backend_kwargs,
            )
            translated = res.text
            audit = res.audit
            used_backend = res.backend
            used_model = res.model
            if ckpt_file is not None:
                ckpt_file.write_text(
                    json.dumps(
                        {**cache_identity, "translated": translated, "audit": audit},
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )

        b_missing = len(audit.get("missing_urls") or [])
        b_loop = bool(audit.get("loop_detected"))
        b_reg = len(audit.get("register_violations") or [])
        b_thai = len(audit.get("thai_positions") or [])
        missing_urls += b_missing
        loop_warnings += int(b_loop)
        register_violations += b_reg
        thai_script_leaks += b_thai
        if b_missing or b_loop or b_reg or b_thai:
            block_warnings.append({"block_index": total_blocks, **audit})

        if bilingual:
            rendered_blocks.append(_format_bilingual_block(content, translated))
        else:
            rendered_blocks.append(translated)

    body_out = "\n\n".join(rendered_blocks)
    if frontmatter:
        fm_clean = frontmatter.rstrip("\r\n")
        full_out = f"{fm_clean}\n\n{body_out}\n" if body_out else f"{fm_clean}\n"
    else:
        full_out = f"{body_out}\n" if body_out else ""

    out_path: Path | None = None
    if output_md is not None:
        out_path = Path(output_md)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(full_out, encoding="utf-8")
        if auto_ckpt and ckpt_path is not None and ckpt_path.exists():
            shutil.rmtree(ckpt_path, ignore_errors=True)

    return TranslationResult(
        text=full_out,
        source_lang=resolved_src,
        target_lang=target_lang,
        backend=used_backend,
        model=used_model,
        bilingual=bilingual,
        audit={
            "total_blocks": total_blocks,
            "resumed_blocks": resumed_blocks,
            "loop_warnings": loop_warnings,
            "register_violations": register_violations,
            "thai_script_leaks": thai_script_leaks,
            "missing_urls": missing_urls,
            "block_warnings": block_warnings,
        },
        output_path=out_path,
    )


def translate_pdf(
    pdf_path: str | Path,
    output_path: str | Path | None = None,
    *,
    source_lang: str = "auto",
    target_lang: str = "my",
    use_ocr: bool | None = None,
    dpi: int = 150,
    ocr_backend: str = "ollama",
    ocr_model: str = DEFAULT_OLLAMA_MODEL,
    ocr_kwargs: dict[str, Any] | None = None,
    translate_backend: str | BaseTranslator = "ollama",
    translate_model: str = DEFAULT_TRANSLATE_MODEL,
    translate_kwargs: dict[str, Any] | None = None,
    register: str | None = None,
    bilingual: bool = False,
    also_epub: bool = False,
    font_path: Path | None = None,
    embed_font: bool = True,
    checkpoint_dir: str | Path | None = None,
    resume: bool = True,
    translate_fn: Callable[[str], str] | None = None,
) -> TranslationResult:
    """Extract a PDF (text-layer, OCR, or hybrid auto per page), translate it, and optionally export EPUB 3."""
    try:
        import fitz
    except ImportError as exc:
        raise ImportError(
            "PyMuPDF is required for PDF translation. "
            "Install with: pip install wecos-ocr[pdf] or pip install pymupdf"
        ) from exc

    pdf_p = Path(pdf_path)
    if not pdf_p.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_p}")

    o_kw = dict(ocr_kwargs or {})
    t_kw = dict(translate_kwargs or {})

    if use_ocr is True:
        source_md = convert_pdf_to_md(
            pdf_p,
            backend=ocr_backend,
            model=ocr_model,
            dpi=dpi,
            resume=resume,
            **o_kw,
        )
        ocr_pages = "all"
    else:
        doc = fitz.open(pdf_p)
        pages_md: list[str] = []
        ocr_page_count = 0
        text_page_count = 0
        try:
            for idx, page in enumerate(doc):
                raw_text = (page.get_text("text") or "").strip()
                non_ws = sum(1 for c in raw_text if not c.isspace())
                if use_ocr is False or non_ws >= 40:
                    page_text = raw_text
                    text_page_count += 1
                else:
                    pix = page.get_pixmap(dpi=dpi)
                    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                    page_text = transcribe(
                        img,
                        backend=ocr_backend,
                        model=ocr_model,
                        **o_kw,
                    ).text
                    ocr_page_count += 1
                pages_md.append(f"## Page {idx + 1}\n\n{page_text}")
        finally:
            doc.close()
        source_md = "\n\n---\n\n".join(pages_md)
        ocr_pages = {"text_layer_pages": text_page_count, "ocr_pages": ocr_page_count}

    out_p = Path(output_path) if output_path is not None else None
    is_direct_epub = out_p is not None and out_p.suffix.lower() == ".epub"
    md_target = None if is_direct_epub else out_p

    res = translate_markdown(
        source_md,
        output_md=md_target,
        source_lang=source_lang,
        target_lang=target_lang,
        backend=translate_backend,
        model=translate_model,
        register=register,
        bilingual=bilingual,
        checkpoint_dir=checkpoint_dir,
        resume=resume,
        translate_fn=translate_fn,
        **t_kw,
    )
    res.audit["extraction"] = ocr_pages

    if is_direct_epub and out_p is not None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_md = Path(tmpdir) / f"{pdf_p.stem}_translated.md"
            tmp_md.write_text(res.text, encoding="utf-8")
            export_markdown_to_epub(
                tmp_md,
                out_p,
                title=pdf_p.stem,
                font_path=font_path,
                embed_font=embed_font,
            )
        res.output_path = out_p
        res.epub_path = out_p
    elif also_epub and out_p is not None:
        epub_out = out_p.with_suffix(".epub")
        export_markdown_to_epub(
            out_p,
            epub_out,
            title=pdf_p.stem,
            font_path=font_path,
            embed_font=embed_font,
        )
        res.epub_path = epub_out

    return res


__all__ = [
    "BaseTranslator",
    "DEFAULT_OLLAMA_ENDPOINT",
    "DEFAULT_OPENAI_ENDPOINT",
    "DEFAULT_TRANSLATE_MODEL",
    "OllamaTranslator",
    "OpenAICompatibleTranslator",
    "TranslationResult",
    "audit_translation_block",
    "build_translation_prompt",
    "translate_markdown",
    "translate_pdf",
    "translate_text",
]
