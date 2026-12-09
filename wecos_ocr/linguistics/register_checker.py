"""Conservative register, script-leak, term, and coherence audit (MIT).

Flags are triage, never semantic-equivalence or translation-adequacy scores.
No automatic register conversion or destructive text repair.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any

FORMAL = ("သည်", "၏", "၍", "၌")
SPOKEN_STRONG = ("တယ်", "ရဲ့")
SHARED_OR_WEAK = ("ပြီး", "မှာ")
QUOTE = re.compile(r'“[^”]*”|‘[^’]*’|"[^"\n]*"|«[^»]*»')


def quoted_ranges(text: str) -> list[tuple[int, int]]:
    """Return character spans enclosed in quotation marks."""
    return [(m.start(), m.end()) for m in QUOTE.finditer(text)]


def audit(
    text: str,
    target: str | None = None,
    protected_ranges: list[tuple[int, int]] | tuple[tuple[int, int], ...] = (),
) -> dict[str, Any]:
    """Audit Burmese prose for formal vs. colloquial register markers outside quotes/protected spans."""
    if target not in (None, "formal", "colloquial"):
        raise ValueError("Unknown target")
    protected = list(protected_ranges) + quoted_ranges(text)
    hits: list[dict[str, Any]] = []
    for kind, markers in (
        ("formal", FORMAL),
        ("colloquial", SPOKEN_STRONG),
        ("weak_shared", SHARED_OR_WEAK),
    ):
        for marker in markers:
            for m in re.finditer(re.escape(marker), text):
                a, b = m.span()
                if any(a < y and b > x for x, y in protected):
                    continue
                # Avoid matching သည် inside သည်း, and any match ending before a combining mark.
                if b < len(text) and unicodedata.category(text[b]).startswith("M"):
                    continue
                hits.append({"start": a, "end": b, "surface": marker, "kind": kind})
    kinds = {h["kind"] for h in hits}
    strong = kinds & {"formal", "colloquial"}
    label = "mixed_candidate" if len(strong) == 2 else next(iter(strong)) if strong else "undetermined"
    violations = [h for h in hits if h["kind"] in {"formal", "colloquial"} and target and h["kind"] != target]
    return {
        "label": label,
        "hits": sorted(hits, key=lambda x: x["start"]),
        "target_violations": violations,
        "needs_review": bool(violations) or len(strong) == 2 or ("weak_shared" in kinds and "formal" in kinds),
        "semantic_fidelity": "NOT_ASSESSED",
        "unbalanced_quotes_possible": text.count("“") != text.count("”"),
    }


def script_flags(text: str) -> dict[str, Any]:
    """Flag Thai characters or Myanmar-script ethnic extensions for human context review."""
    thai: list[int] = []
    shan_extension: list[int] = []
    for i, c in enumerate(text):
        n = ord(c)
        if 0x0E00 <= n <= 0x0E7F:
            thai.append(i)
        if 0x1075 <= n <= 0x109D or 0xAA60 <= n <= 0xAA7F or 0xA9E0 <= n <= 0xA9FF:
            shan_extension.append(i)
    return {
        "thai_positions": thai,
        "other_myanmar_script_positions": shan_extension,
        "action": "REVIEW_CONTEXT_NOT_AUTO_DELETE",
        "pali_leakage": "NOT_DETECTABLE_BY_SCRIPT_ALONE",
    }


def term_score(text: str, item: dict[str, Any]) -> dict[str, Any]:
    """Diagnostic surface match against accepted and forbidden glossary candidates."""
    accepted = item.get("accepted_my", [])
    matches = [t for t in accepted if t and t in text]
    forbidden = [t for t in item.get("forbidden_in_context", []) if t and t in text]
    return {
        "accepted_surface_seen": bool(matches),
        "matches": matches,
        "forbidden_seen": forbidden,
        "scripts": script_flags(text),
        "adequacy": "HUMAN_REVIEW_REQUIRED",
    }


def conversion_score(prediction: str, reference: str, target: str) -> dict[str, Any]:
    """Score register-conversion prediction without claiming meaning equivalence."""
    check = audit(prediction, target)
    return {
        "exact_reference_match": prediction == reference,
        "register_audit": check,
        "meaning_preservation": "HUMAN_REVIEW_REQUIRED",
    }


def coherence_score(text: str, item: dict[str, Any]) -> dict[str, Any]:
    """Evaluate necessary surface entity constraints across multi-sentence passages."""
    constraints = item.get("surface_constraints", {})
    missing = [x for x in constraints.get("must_include", []) if x not in text]
    forbidden = [x for x in constraints.get("must_not_include", []) if x in text]
    return {
        "missing_surface_checks": missing,
        "forbidden_surface_checks": forbidden,
        "automatic_gate": "FAIL" if missing or forbidden else "REVIEW",
        "referent_fidelity": "NOT_AUTOMATICALLY_ASSESSED",
    }


__all__ = [
    "FORMAL",
    "QUOTE",
    "SHARED_OR_WEAK",
    "SPOKEN_STRONG",
    "audit",
    "coherence_score",
    "conversion_score",
    "quoted_ranges",
    "script_flags",
    "term_score",
]
