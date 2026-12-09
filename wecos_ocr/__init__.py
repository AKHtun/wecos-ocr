"""wecos-ocr: Sovereign Myanmar OCR, Epigraphical Decipherment, Segmentation & Translation Suite.

Features:
- Adaptive scanned-plate contrast enhancement & de-yellowing
- Formal 12-category syllable segmentation FSA (Zin Maung Maung & Mikami 2008)
- Myanmar word, stop (။/၊), and paragraph segmentation
- Opt-in MLC 2003 dictionary orthographic repair & protected-span abstention gate
- Multimodal decode guards, second-pass VLM proofreader, and EPUB 3.0 export
- Paragraph-preserving EN <-> MY PDF/Markdown translation with literary/colloquial register audits
- Multi-backend inference (Ollama, llama.cpp / Surya GGUF, Tesseract CPU fallback)
"""

from .epub_export import export_markdown_to_epub
from .linguistics import (
    analyze_myanmar_text,
    audit_register,
    reflow_paragraphs,
    script_flags,
    segment_words,
    split_clauses,
    split_sentences,
)
from .ocr_guards import OCRDecodeGuardError, decode_gate
from .pipeline import OCRResult, convert_pdf_to_md, transcribe
from .proofread import proofread_draft
from .translate import (
    OllamaTranslator,
    OpenAICompatibleTranslator,
    TranslationResult,
    translate_markdown,
    translate_pdf,
    translate_text,
)

__version__ = "0.3.0"
__author__ = "AKHtun"
__license__ = "Apache-2.0"

__all__ = [
    "OCRDecodeGuardError",
    "OCRResult",
    "OllamaTranslator",
    "OpenAICompatibleTranslator",
    "TranslationResult",
    "__version__",
    "analyze_myanmar_text",
    "audit_register",
    "convert_pdf_to_md",
    "decode_gate",
    "export_markdown_to_epub",
    "proofread_draft",
    "reflow_paragraphs",
    "script_flags",
    "segment_words",
    "split_clauses",
    "split_sentences",
    "transcribe",
    "translate_markdown",
    "translate_pdf",
    "translate_text",
]
