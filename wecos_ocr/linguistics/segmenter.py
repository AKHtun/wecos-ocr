"""Shared Myanmar word, stop (။/၊), and paragraph segmentation utilities.

Provides:
  1. Word segmentation via MaxMatch dictionary lookup (with syllable fallback)
  2. Sentence and clause splitting on Burmese stops ``။`` (U+104B) and ``၊`` (U+104A)
  3. Paragraph reflow that rejoins hard-wrapped PDF lines cleanly without
     injecting spaces inside Myanmar text while preserving structural blocks.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from .orthography import get_myanmar_orthography_guard
from .syllable import segment_syllables

_TOKEN_CHUNK_RE = re.compile(
    r"[\u1000-\u103f\u104c-\u104f]+"
    r"|[။၊]"
    r"|[\u1040-\u1049]+(?:[.,:/%\-][\u1040-\u1049]+)*"
    r"|[0-9]+(?:[.,:/%\-][0-9]+)*"
    r"|[A-Za-z][A-Za-z0-9_.\-']*"
    r"|[^\s]"
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[။?!…])\s*")
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[။၊?!…])\s*")
_MD_HEADING_RE = re.compile(r"^#{1,6}\s+")
_MD_LIST_RE = re.compile(r"^(?:[-*+]|\d+[.)])\s+")


def _is_myanmar_char(ch: str) -> bool:
    return bool(ch) and ("\u1000" <= ch <= "\u109F")


def _is_structural_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    return bool(
        _MD_HEADING_RE.match(s)
        or _MD_LIST_RE.match(s)
        or s.startswith("> ")
        or (s.startswith("|") and "|" in s[1:])
        or s.startswith("```")
    )


def _resolve_guard(guard: Any = None) -> Any:
    if guard is not None:
        return guard if getattr(guard, "is_loaded", True) else None
    loaded = get_myanmar_orthography_guard()
    return loaded if getattr(loaded, "is_loaded", False) else None


def segment_words(text: str, *, guard: Any = None) -> list[str]:
    """Segment text into Myanmar words (MaxMatch, syllable fallback), stops, numbers, and Latin tokens."""
    if not text:
        return []
    resolved = _resolve_guard(guard)
    tokens: list[str] = []
    for m in _TOKEN_CHUNK_RE.finditer(text):
        chunk = m.group()
        if "\u1000" <= chunk[0] <= "\u103f" or "\u104c" <= chunk[0] <= "\u104f":
            if resolved is not None:
                tokens.extend(resolved.segment_maxmatch(chunk))
            else:
                tokens.extend(segment_syllables(chunk))
        else:
            tokens.append(chunk)
    return tokens


def reflow_paragraphs(text: str, *, break_on_stop: bool = False) -> list[str]:
    """Rejoin hard-wrapped lines into clean paragraphs while preserving structure."""
    if not text or not text.strip():
        return []

    paragraphs: list[str] = []
    buf: list[str] = []

    def _flush() -> None:
        if not buf:
            return
        joined = buf[0]
        for nxt in buf[1:]:
            if _is_myanmar_char(joined[-1]) and _is_myanmar_char(nxt[0]):
                joined += nxt
            else:
                joined += " " + nxt
        paragraphs.append(joined.strip())
        buf.clear()

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            _flush()
            continue
        if _is_structural_line(line):
            _flush()
            paragraphs.append(line)
            continue
        buf.append(line)
        if break_on_stop and line.endswith(("။", ".", "?", "!")):
            _flush()

    _flush()
    return paragraphs


def split_sentences(text: str) -> list[str]:
    """Split text into sentences on Burmese full stop ``။`` (and ``?``, ``!``, ``…``)."""
    paragraphs = reflow_paragraphs(text)
    sentences: list[str] = []
    for para in paragraphs:
        for piece in _SENTENCE_SPLIT_RE.split(para):
            s = piece.strip()
            if s:
                sentences.append(s)
    return sentences


def split_clauses(text: str) -> list[str]:
    """Split text into clauses on Burmese stops ``။`` and ``၊`` (plus ``?``, ``!``, ``…``)."""
    paragraphs = reflow_paragraphs(text)
    clauses: list[str] = []
    for para in paragraphs:
        for piece in _CLAUSE_SPLIT_RE.split(para):
            c = piece.strip()
            if c:
                clauses.append(c)
    return clauses


def analyze_myanmar_text(
    text: str,
    *,
    break_on_stop: bool = False,
    guard: Any = None,
) -> dict[str, Any]:
    """Run paragraph reflow, sentence/clause stop splitting, and word segmentation."""
    paragraphs = reflow_paragraphs(text, break_on_stop=break_on_stop)
    reflowed = "\n\n".join(paragraphs)
    sentences = split_sentences(reflowed) if reflowed else []
    clauses = split_clauses(reflowed) if reflowed else []
    words = segment_words(reflowed, guard=guard) if reflowed else []
    return {
        "paragraphs": paragraphs,
        "sentences": sentences,
        "clauses": clauses,
        "words": words,
        "reflowed_text": reflowed,
        "counts": {
            "paragraphs": len(paragraphs),
            "sentences": len(sentences),
            "clauses": len(clauses),
            "words": len(words),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Myanmar word, stop, and paragraph segmenter")
    parser.add_argument("source", help="Input file path or '-' for stdin")
    parser.add_argument(
        "--mode",
        default="all",
        choices=("all", "words", "sentences", "clauses", "paragraphs"),
    )
    parser.add_argument("--break-on-stop", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    raw = sys.stdin.read() if args.source == "-" else Path(args.source).read_text(encoding="utf-8")
    result = analyze_myanmar_text(raw, break_on_stop=args.break_on_stop)

    if args.as_json:
        payload = result if args.mode == "all" else {args.mode: result[args.mode]}
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if args.mode == "words":
        print(" ".join(result["words"]))
    elif args.mode in ("sentences", "clauses"):
        print("\n".join(result[args.mode]))
    elif args.mode == "paragraphs":
        print(result["reflowed_text"])
    else:
        print(result["reflowed_text"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
