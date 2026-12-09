"""Anti-stutter / anti-hallucination repetition detector for Myanmar OCR.

Detects line cycles, numbered-list loops, short-token repeats, vocabulary
collapse, and foreign-script hallucination floods.
"""
from __future__ import annotations

import re

# Indic (non-Myanmar), Arabic, Cyrillic, Thai/Lao — VLM invention signature.
_FOREIGN_RANGES = (
    (0x0900, 0x0FFF),
    (0x0600, 0x06FF),
    (0xFB50, 0xFEFF),
    (0x0400, 0x04FF),
    (0x0E00, 0x0EFF),
)
FOREIGN_SCRIPT_MAX = 10


def has_excessive_foreign_script(text: str) -> bool:
    """True when the text carries more than FOREIGN_SCRIPT_MAX foreign codepoints."""
    if not text:
        return False
    foreign = sum(
        1
        for c in text
        if any(lo <= ord(c) <= hi for lo, hi in _FOREIGN_RANGES)
    )
    return foreign > FOREIGN_SCRIPT_MAX


def is_repetitive_loop(text: str) -> bool:
    """True if the text is stuck repeating a token, line, or short particle.

    Also true for foreign-script hallucination (Devanagari/Arabic/Cyrillic/Thai
    flood) to reject invented non-Burmese output.
    """
    if not text:
        return False
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) >= 8:
        last_8 = lines[-8:]
        if len(set(last_8)) <= 2:
            return True

    for block_len in (1, 2, 3, 4, 5, 6):
        if len(lines) >= block_len * 3:
            for i in range(len(lines) - block_len * 3 + 1):
                block = lines[i : i + block_len]
                next_block = lines[i + block_len : i + block_len * 2]
                third_block = lines[i + block_len * 2 : i + block_len * 3]
                if block == next_block == third_block:
                    return True

    if len(lines) >= 4 and lines[-4:-2] == lines[-2:] and len("".join(lines[-2:])) > 15:
        return True
    if len(lines) >= 6 and lines[-6:-3] == lines[-3:] and len("".join(lines[-3:])) > 25:
        return True

    # Numbered-list / bullet loop after digit normalization
    digit_norm = re.sub(r"[၀-၉\d]", "#", text)
    norm_lines = [line.strip() for line in digit_norm.splitlines() if line.strip()]
    if len(norm_lines) >= 4 and len(set(norm_lines[-8:])) <= 2:
        return True

    stripped_lines = [
        re.sub(r"^(?:[#\d]+|[a-zA-Z]|[က-အ])[\.\)။၊\s\-]+", "", ln).strip() for ln in norm_lines
    ]
    stripped_lines = [ln for ln in stripped_lines if ln]
    if len(stripped_lines) >= 6:
        for block_len in (1, 2, 3, 4):
            if len(stripped_lines) >= block_len * 3:
                for i in range(len(stripped_lines) - block_len * 3 + 1):
                    if (
                        stripped_lines[i : i + block_len]
                        == stripped_lines[i + block_len : i + block_len * 2]
                        == stripped_lines[i + block_len * 2 : i + block_len * 3]
                    ):
                        return True

    # 3-5 word phrase repeated 4+ times
    if re.search(r"((?:\S+\s+){3,5})\1{3,}", digit_norm):
        return True

    # Character / short-token run
    if re.search(r"(\S{1,4})\1{15,}", text):
        return True

    # Token/phrase with spaces or markdown
    if re.search(r"(\S+[\s\*]+)\1{8,}", text):
        return True

    # Vocabulary collapse
    words = text.split()
    if len(words) > 40 and (len(set(words)) / len(words)) < 0.15:
        return True

    return has_excessive_foreign_script(text)
