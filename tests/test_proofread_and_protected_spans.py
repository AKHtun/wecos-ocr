"""Tests for repetition loop detector, MIT protected-span gate, and proofread abstention."""
from __future__ import annotations

from PIL import Image

from wecos_ocr.loop import has_excessive_foreign_script, is_repetitive_loop
from wecos_ocr.proofread import proofread_draft
from wecos_ocr.protected_spans import gate, protected_spans, restore_protected_spans


def test_loop_detector_catches_line_cycles_and_foreign_scripts():
    assert is_repetitive_loop("မြန်မာစာ\n" * 10) is True
    assert is_repetitive_loop("၁။ မင်္ဂလာပါ။\n၂။ မင်္ဂလာပါ။\n၃။ မင်္ဂလာပါ။\n၄။ မင်္ဂလာပါ။\n၅။ မင်္ဂလာပါ။\n၆။ မင်္ဂလာပါ။") is True
    assert has_excessive_foreign_script("สวัสดีครับผม" * 2) is True
    assert is_repetitive_loop("ပုဂံခေတ် ကျောက်စာများသည် အရေးကြီးသည်။") is False


def test_protected_spans_gate_and_restore():
    url = "https://example.org/doc"
    text = f"ဦး စော နှင့် {url} ၁ဝ၂ ဦးစီး"
    spans = protected_spans(text)
    reasons = {r for _, _, r in spans}
    assert "R01:URL" in reasons
    assert "R01:numeric_or_wa" in reasons
    assert "R02:anchored_honorific" in reasons
    assert not any(text[s:e] == "ဦးစီး" for s, e, _ in spans)

    # Proposal inside URL must abstain
    u0 = text.index(url)
    res = gate(
        text,
        proposals=[{"start": u0, "end": u0 + len(url), "before": url, "after": "CHANGED"}],
        evidence={"context_verified": True, "segmentation_verified": True, "spacing_verified": True, "mark_sequence_verified": True},
    )
    assert res["decisions"][0]["action"] == "abstain"
    assert res["text"] == text

    # restore_protected_spans keeps safe edits while reverting edits to protected tokens
    draft = f"ဒီ {url} ခစွေး ၁ဝ၂"
    cand = "ဒီ https://bad.test ခခွေး ၁၀၂"
    restored, abstentions = restore_protected_spans(draft, cand)
    assert url in restored
    assert "၁ဝ၂" in restored
    assert "ခခွေး" in restored
    assert len(abstentions) >= 2


def test_proofread_draft_soft_fails_and_abstains_on_protected_spans():
    img = Image.new("RGB", (16, 16), "white")
    draft = "စာမျက်နှာ https://example.org/p1 ခစွေး"

    # Truncation is rejected
    assert proofread_draft(img, draft, fn=lambda _i, _d: "short") == draft
    # Exception soft-fails to draft
    assert proofread_draft(img, draft, fn=lambda _i, _d: (_ for _ in ()).throw(RuntimeError("down"))) == draft
    # Protected span edit is reverted while safe glyph fix stays
    out = proofread_draft(img, draft, fn=lambda _i, _d: "စာမျက်နှာ https://bad.org/x ခခွေး")
    assert "https://example.org/p1" in out
    assert "ခခွေး" in out
