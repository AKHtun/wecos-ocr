"""End-to-End Transcription Pipeline & PDF Document Processing."""
from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from .backends import BaseOCRBackend, LlamaCppBackend, OllamaBackend, TesseractBackend
from .backends.ollama import DEFAULT_OLLAMA_MODEL
from .linguistics import clean_myanmar_canonical, repair_ocr_spelling, segment_syllables
from .vision import enhance_scanned_plate, is_yellowed_or_low_contrast


@dataclass
class OCRResult:
    """Structured OCR transcription result."""

    text: str
    raw_text: str
    engine: str
    telemetry: dict[str, Any] = field(default_factory=dict)
    syllables: list[str] = field(default_factory=list)


def _get_backend(name: str, **kwargs) -> BaseOCRBackend:
    name_lower = name.lower()
    if name_lower == "ollama":
        return OllamaBackend(**kwargs)
    if name_lower == "tesseract":
        return TesseractBackend(**kwargs)
    if name_lower == "llamacpp":
        return LlamaCppBackend(**kwargs)
    raise ValueError(f"Unknown OCR backend: {name}. Supported: 'ollama', 'tesseract', 'llamacpp'")


def transcribe(
    input_source: str | Path | Image.Image,
    backend: str | BaseOCRBackend = "ollama",
    model: str = DEFAULT_OLLAMA_MODEL,
    enhance: bool = True,
    repair: bool = True,
    document_year: int | None = None,
    use_dictionary: bool | None = None,
    prompt: str | None = None,
    lang: str | None = None,
    timeout: int | None = None,
    **backend_kwargs,
) -> OCRResult:
    """Transcribe a single image or image file into clean Myanmar Unicode text.

    `repair` runs the literal OCR ligature table. The dictionary guesser -- which rewrites OOV
    tokens against a modern MLC word list -- runs only when `document_year` >= 1900 or
    `use_dictionary=True`. Leave both unset for anything not modern printed Burmese.
    """
    # 1. Load image
    if isinstance(input_source, (str, Path)):
        img = Image.open(input_source)
    elif isinstance(input_source, Image.Image):
        img = input_source
    else:
        raise TypeError(f"Unsupported input type: {type(input_source)}")

    # 2. Vision pre-processing
    enhanced_applied = False
    if enhance:
        if is_yellowed_or_low_contrast(img):
            img = enhance_scanned_plate(img)
            enhanced_applied = True

    # 3. Model inference
    if isinstance(backend, str):
        backend_lower = backend.lower()
        if backend_lower == "ollama":
            if "model" not in backend_kwargs:
                backend_kwargs["model"] = model
            if timeout is not None and "timeout" not in backend_kwargs:
                backend_kwargs["timeout"] = timeout
        elif backend_lower == "llamacpp":
            if model != DEFAULT_OLLAMA_MODEL and "model" not in backend_kwargs:
                backend_kwargs["model"] = model
            if timeout is not None and "timeout" not in backend_kwargs:
                backend_kwargs["timeout"] = timeout
        elif backend_lower == "tesseract":
            if lang is not None and "lang" not in backend_kwargs:
                backend_kwargs["lang"] = lang
        engine_instance = _get_backend(backend, **backend_kwargs)
        engine_name = backend
    else:
        engine_instance = backend
        engine_name = type(backend).__name__

    raw_text = engine_instance.ocr_image(img, prompt=prompt)

    # 4. Orthographic and syllable repair
    repaired_text = clean_myanmar_canonical(raw_text)
    telemetry: dict[str, Any] = {"enhanced_vision": enhanced_applied}
    guard_report = getattr(engine_instance, "last_guard_report", None)
    if guard_report is not None:
        telemetry["guard_report"] = guard_report

    if repair:
        repaired_text, rep_telem = repair_ocr_spelling(
            repaired_text, document_year=document_year, use_dictionary=use_dictionary
        )
        telemetry.update(rep_telem)

    sylls = segment_syllables(repaired_text)

    return OCRResult(
        text=repaired_text,
        raw_text=raw_text,
        engine=engine_name,
        telemetry=telemetry,
        syllables=sylls,
    )


def convert_pdf_to_md(
    pdf_path: str | Path,
    output_md: str | Path | None = None,
    backend: str = "ollama",
    model: str = DEFAULT_OLLAMA_MODEL,
    dpi: int = 150,
    enhance: bool = True,
    repair: bool = True,
    document_year: int | None = None,
    use_dictionary: bool | None = None,
    lang: str | None = None,
    timeout: int | None = None,
    checkpoint_dir: str | Path | None = None,
    resume: bool = True,
    **backend_kwargs,
) -> str:
    """Convert a multi-page PDF book into clean, assembled Markdown.

    When `output_md` or `checkpoint_dir` is provided, each page is persisted as
    it finishes so interrupted runs resume from the last completed page.
    """
    try:
        import fitz
    except ImportError:
        raise ImportError(
            "PyMuPDF is required for PDF conversion. "
            "Install with: pip install wecos-ocr[pdf] or pip install pymupdf"
        )

    pdf_p = Path(pdf_path)
    if not pdf_p.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_p}")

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

    doc = fitz.open(pdf_p)
    pages_md: list[str] = []

    try:
        for i, page in enumerate(doc):
            page_file = ckpt_path / f"page_{i + 1:05d}.md" if ckpt_path is not None else None
            if resume and page_file is not None and page_file.exists():
                pages_md.append(page_file.read_text(encoding="utf-8"))
                continue

            pix = page.get_pixmap(dpi=dpi)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

            res = transcribe(
                img,
                backend=backend,
                model=model,
                enhance=enhance,
                repair=repair,
                document_year=document_year,
                use_dictionary=use_dictionary,
                lang=lang,
                timeout=timeout,
                **backend_kwargs,
            )
            page_section = f"## Page {i + 1}\n\n{res.text}"
            if page_file is not None:
                page_file.write_text(page_section, encoding="utf-8")
            pages_md.append(page_section)
    finally:
        doc.close()

    full_md = "\n\n---\n\n".join(pages_md)

    if output_md:
        out_p = Path(output_md)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(full_md, encoding="utf-8")
        if auto_ckpt and ckpt_path is not None and ckpt_path.exists():
            shutil.rmtree(ckpt_path, ignore_errors=True)

    return full_md
