"""Tests for standalone MIT Burmese register and script-leak checker."""
from __future__ import annotations

import pytest

from wecos_ocr.linguistics import register_checker as C


def test_register_classification_and_protected_ranges():
    assert C.audit("သူ၏ကားက ကောင်းတယ်။")["label"] == "mixed_candidate"
    assert C.audit("စစ်ဆေးပြီး မှတ်တမ်းတင်သည်။")["label"] == "formal"
    assert C.audit("သူက “ကောင်းတယ်” ဟု ပြောသည်။")["label"] == "formal"
    assert C.audit("သည်းခံပါ။")["label"] == "undetermined"
    assert C.audit("သူ၏ စကားက ကောင်းတယ်။", protected_ranges=[(0, 3)])["label"] == "colloquial"
    assert C.audit("ကောင်းတယ်။", target="formal")["target_violations"]
    with pytest.raises(ValueError, match="Unknown target"):
        C.audit("x", "bad")


def test_script_flags_and_diagnostic_helpers():
    assert C.script_flags("သရေခေတ္တရာ ပါဠိ")["thai_positions"] == []
    assert C.script_flags("စက် ก")["thai_positions"]
    assert C.script_flags("တိုင်း ၷ")["other_myanmar_script_positions"]

    assert C.coherence_score("က", {})["automatic_gate"] == "REVIEW"
    assert C.term_score("ဘယ်ရင်", {"accepted_my": ["ဘယ်ရင်"]})["adequacy"] == "HUMAN_REVIEW_REQUIRED"
    conv = C.conversion_score("ကောင်းသည်။", "ကောင်းသည်။", target="formal")
    assert conv["exact_reference_match"] is True
    assert conv["meaning_preservation"] == "HUMAN_REVIEW_REQUIRED"
