"""Burmese OCR protected-span and abstention gate (MIT).

Deterministic span protection and proposal-level abstention gate based on the
Burmese OCR correction failure rulebook. Standard library only.

Protects URLs, Latin identifiers, Myanmar/Arabic numerals (including OCR-confused
``ဝ`` inside numeric tokens), and anchored personal honorific spans
(``ဒေါက်တာ``, ``ဒေါ်``, ``ဦး``, ``ဗိုလ်``, standalone ``စော``; excluding
non-personal compounds ``ဦးစီး``, ``ဦးတည်``) from uncertified post-OCR edits.
"""
from __future__ import annotations

import difflib
import re
import unicodedata
from typing import Any

MY = re.compile(r"[\u1000-\u103f]+")
HONORIFICS = ("ဒေါက်တာ", "ဒေါ်", "ဦး", "ဗိုလ်", "စော")
NONPERSONAL_PREFIXES = ("ဦးစီး", "ဦးတည်")


def intersects(a: int, b: int, s: int, e: int) -> bool:
    """Return True if edit span ``[a, b)`` intersects protected span ``[s, e)``."""
    return s <= a <= e if a == b else a < e and b > s


def protected_spans(
    text: str,
    name_spans: tuple[tuple[int, int], ...] | list[tuple[int, int]] = (),
) -> list[tuple[int, int, str]]:
    """Identify protected character spans ``(start, end, reason)`` in ``text``."""
    spans: list[tuple[int, int, str]] = []
    for pat, reason in (
        (r"https?://[^\s]+", "R01:URL"),
        (r"[A-Za-z][A-Za-z0-9_./:@%+\-]*", "R01:Latin"),
        (
            r"[ဝ၀0-9\u1041-\u1049]*[0-9\u1040-\u1049][ဝ၀0-9\u1041-\u1049]*(?:[.,:/%\-][ဝ၀0-9\u1041-\u1049]+)*",
            "R01:numeric_or_wa",
        ),
    ):
        spans.extend((m.start(), m.end(), reason) for m in re.finditer(pat, text))
    for a, b in name_spans:
        spans.append((a, b, "R02:external_name"))
    for m in MY.finditer(text):
        token = m.group()
        if token.startswith(NONPERSONAL_PREFIXES):
            continue
        honorific = next((h for h in HONORIFICS if token.startswith(h)), None)
        if not honorific:
            continue
        if honorific == "စော" and token != honorific:
            continue
        end = m.end()
        if token == honorific:
            nxt = re.match(r" +([\u1000-\u103f]+)", text[end:])
            if nxt:
                end += nxt.end()
        spans.append((m.start(), end, "R02:anchored_honorific"))
    return sorted(set(spans))


def _valid_spans(spans: Any, n: int) -> bool:
    return all(
        isinstance(s, (list, tuple))
        and len(s) == 2
        and all(type(v) is int for v in s)
        and 0 <= s[0] < s[1] <= n
        for s in spans
    )


def _myanmar_atomic_coverage(text: str, spans: Any) -> bool:
    """Require disjoint supplied units to cover each Myanmar run exactly."""
    sorted_spans = sorted(tuple(s) for s in spans)
    if any(a[1] > b[0] for a, b in zip(sorted_spans, sorted_spans[1:])):
        return False
    for m in MY.finditer(text):
        covered = [(a, b) for a, b in sorted_spans if a < m.end() and b > m.start()]
        cursor = m.start()
        for a, b in covered:
            if a != cursor or b > m.end():
                return False
            cursor = b
        if cursor != m.end():
            return False
    return True


def _marks(s: str) -> str:
    return "".join(c for c in s if unicodedata.category(c).startswith("M"))


def gate(
    text: str,
    proposals: list[dict[str, Any]],
    name_spans: tuple[tuple[int, int], ...] | list[tuple[int, int]] = (),
    atomic_spans: tuple[tuple[int, int], ...] | list[tuple[int, int]] = (),
    certified_boundaries: tuple[int, ...] | list[int] = (),
    evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate explicit OCR correction proposals against protected spans and evidence flags."""
    if not isinstance(text, str) or not isinstance(proposals, list):
        raise ValueError("text must be str and proposals must be a list")
    n = len(text)
    if not _valid_spans(name_spans, n) or not _valid_spans(atomic_spans, n):
        raise ValueError("invalid external span")
    if any(type(v) is not int or not 0 <= v <= n for v in certified_boundaries):
        raise ValueError("invalid certified boundary")
    ev = evidence or {}
    flags = ("context_verified", "segmentation_verified", "spacing_verified", "mark_sequence_verified")
    if any(k in ev and type(ev[k]) is not bool for k in flags):
        raise ValueError("evidence flags must be booleans, not scores or strings")
    spans = protected_spans(text, name_spans)
    boundaries = set(certified_boundaries)
    atomic_ok = _myanmar_atomic_coverage(text, atomic_spans)
    decisions: list[dict[str, Any]] = []
    valid: list[bool] = []
    for p in proposals:
        ok = (
            isinstance(p, dict)
            and type(p.get("start")) is int
            and type(p.get("end")) is int
            and 0 <= p["start"] <= p["end"] <= n
            and isinstance(p.get("after"), str)
            and p.get("before") == text[p["start"] : p["end"]]
        )
        valid.append(ok)
    for i, p in enumerate(proposals):
        reasons: list[str] = []
        if not valid[i]:
            decisions.append({"index": i, "action": "abstain", "reasons": ["R00:invalid_or_stale_offset"]})
            continue
        a, b, after = p["start"], p["end"], p["after"]
        before = text[a:b]
        for j, q in enumerate(proposals):
            if j != i and valid[j] and (
                intersects(a, b, q["start"], q["end"]) or intersects(q["start"], q["end"], a, b)
            ):
                reasons.append("R00:conflicting_proposals")
                break
        reasons += [reason for s, e, reason in spans if intersects(a, b, s, e)]
        touching = [m for m in MY.finditer(text) if intersects(a, b, m.start(), m.end())]
        if touching:
            if not atomic_ok or any(s < a < e or s < b < e for s, e in atomic_spans):
                reasons.append("R06:uncertified_or_split_atomic_unit")
            partial = any(a > m.start() or b < m.end() for m in touching)
            if partial and not (ev.get("segmentation_verified") and a in boundaries and b in boundaries):
                reasons.append("R04:unverified_partial_run_boundary")
        if "".join(c for c in before if c.isspace()) != "".join(c for c in after if c.isspace()):
            if not ev.get("spacing_verified"):
                reasons.append("R05:unverified_spacing_change")
        if _marks(before) != _marks(after) and not ev.get("mark_sequence_verified"):
            reasons.append("R06:unverified_mark_sequence")
        if before != after and not ev.get("context_verified"):
            reasons.append("R07:no_independent_context_evidence")
        reasons = sorted(set(reasons))
        decisions.append({"index": i, "action": "abstain" if reasons else "allow", "reasons": reasons})
    output = text
    for d in sorted(
        (d for d in decisions if d["action"] == "allow"),
        key=lambda d: proposals[d["index"]]["start"],
        reverse=True,
    ):
        p = proposals[d["index"]]
        output = output[: p["start"]] + p["after"] + output[p["end"] :]
    return {"text": output, "decisions": decisions, "protected_spans": spans}


def restore_protected_spans(
    draft: str,
    candidate: str,
    *,
    name_spans: tuple[tuple[int, int], ...] = (),
) -> tuple[str, list[dict[str, Any]]]:
    """Accept safe proofread edits while reverting any hunk touching a protected span."""
    if not draft or draft == candidate:
        return candidate, []
    spans = protected_spans(draft, name_spans)
    if not spans:
        return candidate, []

    matcher = difflib.SequenceMatcher(None, draft, candidate, autojunk=False)
    rebuilt: list[str] = []
    abstentions: list[dict[str, Any]] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            rebuilt.append(draft[i1:i2])
            continue
        hit_reasons = sorted({reason for s, e, reason in spans if intersects(i1, i2, s, e)})
        if hit_reasons:
            rebuilt.append(draft[i1:i2])
            abstentions.append({
                "start": i1,
                "end": i2,
                "draft": draft[i1:i2],
                "rejected": candidate[j1:j2],
                "reasons": hit_reasons,
            })
        else:
            rebuilt.append(candidate[j1:j2])

    return "".join(rebuilt), abstentions
