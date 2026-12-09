"""wecos_ocr.backends: Multi-backend abstraction for local OCR models."""

from .base import BaseOCRBackend
from .llamacpp import LlamaCppBackend, html_to_markdown, strip_html_text
from .ollama import OllamaBackend
from .tesseract import TesseractBackend

__all__ = [
    "BaseOCRBackend",
    "LlamaCppBackend",
    "OllamaBackend",
    "TesseractBackend",
    "html_to_markdown",
    "strip_html_text",
]
