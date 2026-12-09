"""Tests for Myanmar word, stop (။/၊), and paragraph segmenter."""
from __future__ import annotations

import json
import sys

from wecos_ocr import cli
from wecos_ocr.linguistics import (
    analyze_myanmar_text,
    reflow_paragraphs,
    segment_words,
    split_clauses,
    split_sentences,
)


def test_segment_words_splits_burmese_and_preserves_stops_and_latin():
    tokens = segment_words("မြန်မာစာသည် ISO 4406 နှင့် ၂၀၂၆ ခုနှစ်၊ စမ်းသပ်ချက် ဖြစ်သည်။")
    assert "ISO" in tokens
    assert "4406" in tokens
    assert "၂၀၂၆" in tokens
    assert "၊" in tokens
    assert "။" in tokens
    assert len(tokens) >= 7


def test_stops_and_paragraph_reflow():
    wrapped = (
        "မြန်မာစာ\n"
        "ရေးသားနည်းသည်\n"
        "စနစ်ကျသည်။\n"
        "\n"
        "## ခေါင်းစဉ်\n"
        "- အချက် ၁\n"
        "ဒုတိယ စာကြောင်း၊ တတိယ အပိုင်း။"
    )
    paras = reflow_paragraphs(wrapped)
    assert paras == [
        "မြန်မာစာရေးသားနည်းသည်စနစ်ကျသည်။",
        "## ခေါင်းစဉ်",
        "- အချက် ၁",
        "ဒုတိယ စာကြောင်း၊ တတိယ အပိုင်း။",
    ]
    sents = split_sentences("ပထမ ဝါကျ။ ဒုတိယ ဝါကျ။")
    assert sents == ["ပထမ ဝါကျ။", "ဒုတိယ ဝါကျ။"]
    clauses = split_clauses("ပထမ အပိုင်း၊ ဒုတိယ အပိုင်း။")
    assert clauses == ["ပထမ အပိုင်း၊", "ဒုတိယ အပိုင်း။"]


def test_analyze_and_cli_segment(monkeypatch, capsys):
    analysis = analyze_myanmar_text("ပထမ စာပိုဒ် ဖြစ်သည်၊ နောက် စာကြောင်း ဖြစ်သည်။\n\nဒုတိယ စာပိုဒ်။")
    assert analysis["counts"]["paragraphs"] == 2
    assert analysis["counts"]["sentences"] == 2
    assert analysis["counts"]["clauses"] == 3

    monkeypatch.setattr(sys, "argv", ["wecos-ocr", "segment", "ပထမ ဝါကျ။ ဒုတိယ ဝါကျ။", "--json"])
    cli.main()
    payload = json.loads(capsys.readouterr().out)
    assert payload["counts"]["sentences"] == 2
