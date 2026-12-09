"""wecos_ocr.linguistics: Syllable FSA, canonical normalizers, segmenter, and orthographic repair."""

from .normalizer import clean_myanmar_canonical
from .orthography import MyanmarOrthographyGuard, get_myanmar_orthography_guard, repair_ocr_spelling
from .segmenter import (
    analyze_myanmar_text,
    reflow_paragraphs,
    segment_words,
    split_clauses,
    split_sentences,
)
from .syllable import (
    Category,
    classify_char,
    is_valid_syllable,
    segment_syllables,
    syllable_break,
)

__all__ = [
    "Category",
    "classify_char",
    "clean_myanmar_canonical",
    "is_valid_syllable",
    "segment_syllables",
    "syllable_break",
    "MyanmarOrthographyGuard",
    "get_myanmar_orthography_guard",
    "repair_ocr_spelling",
    "analyze_myanmar_text",
    "reflow_paragraphs",
    "segment_words",
    "split_clauses",
    "split_sentences",
]
