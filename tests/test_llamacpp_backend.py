"""Hermetic tests for standalone LlamaCppBackend, Surya Markdown conversion, and decode guards."""
from __future__ import annotations

import json
import sys

import pytest
from PIL import Image

from wecos_ocr import cli, transcribe
from wecos_ocr.backends import LlamaCppBackend, html_to_markdown, strip_html_text
from wecos_ocr.ocr_guards import OCRDecodeGuardError


def test_strip_html_text_and_html_to_markdown():
    sample = (
        '<div data-label="PageHeader" data-bbox="0 0 100 10">Header 1</div>'
        '<div data-label="Title" data-bbox="0 20 100 60">မြန်မာ ခေါင်းစဉ်</div>'
        '<div data-label="Section-header" data-bbox="0 70 100 100">အခန်း ၁</div>'
        '<div data-label="List-item" data-bbox="0 110 100 140">ပထမ အချက်</div>'
        '<div data-label="Footnote" data-bbox="0 150 100 180">မှတ်ချက် &amp; ကိုးကား</div>'
        '<table><tr><th>ColA</th><th>ColB</th></tr><tr><td>1</td><td>a|b</td></tr></table>'
    )
    plain = strip_html_text(sample)
    assert "Header 1" in plain
    assert "မှတ်ချက် & ကိုးကား" in plain

    md = html_to_markdown(sample, drop_headers_footers=True)
    assert "Header 1" not in md
    assert "# မြန်မာ ခေါင်းစဉ်" in md
    assert "## အခန်း ၁" in md
    assert "- ပထမ အချက်" in md
    assert "> မှတ်ချက် & ကိုးကား" in md
    assert "| ColA | ColB |" in md
    assert r"a\|b" in md


def test_llamacpp_backend_formats_and_decode_guards(monkeypatch):
    img = Image.new("RGB", (32, 32), "white")

    def _mock_response(content: str, finish_reason: str | None = "stop"):
        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return json.dumps(
                    {
                        "choices": [
                            {
                                "finish_reason": finish_reason,
                                "message": {"content": content},
                            }
                        ]
                    }
                ).encode("utf-8")

        return lambda _req, timeout=None: _Resp()

    surya_html = (
        '<div data-label="Title" data-bbox="0 0 100 40">မြန်မာစာ</div>'
        '<div data-label="Text" data-bbox="0 50 100 90">စာကြောင်း &amp; ပါဠိ</div>'
    )
    monkeypatch.setattr("wecos_ocr.backends.llamacpp._open_url", _mock_response(surya_html, "stop"))

    plain_backend = LlamaCppBackend(output_format="plain")
    assert plain_backend.ocr_image(img) == "မြန်မာစာ\nစာကြောင်း & ပါဠိ"
    assert plain_backend.last_guard_report["status"] == "NO_GUARD_TRIGGER"

    md_backend = LlamaCppBackend(output_format="markdown")
    assert md_backend.ocr_image(img) == "# မြန်မာစာ\n\nစာကြောင်း & ပါဠိ"

    raw_backend = LlamaCppBackend(strip_html=False)
    assert raw_backend.ocr_image(img) == surya_html

    # Guard trigger with reject_on_guard_trigger=True raises cleanly
    monkeypatch.setattr("wecos_ocr.backends.llamacpp._open_url", _mock_response("ကခ" * 12, "stop"))
    strict = LlamaCppBackend(reject_on_guard_trigger=True)
    with pytest.raises(OCRDecodeGuardError):
        strict.ocr_image(img)

    guarded = LlamaCppBackend().ocr_image_guarded(img)
    assert guarded["text"] is None
    assert guarded["guard"]["status"] == "RETRY_WITH_CONTEXT_OR_REVIEW"

    # Pipeline integration via transcribe(..., backend="llamacpp")
    monkeypatch.setattr(
        "wecos_ocr.backends.llamacpp._open_url",
        _mock_response('<div data-label="Text" data-bbox="0 0 100 50">မင်္ဂလာပါ</div>', "stop"),
    )
    res = transcribe(img, backend="llamacpp", enhance=False, repair=False)
    assert res.engine == "llamacpp"
    assert res.text == "မင်္ဂလာပါ"
    assert res.telemetry["guard_report"]["status"] == "NO_GUARD_TRIGGER"


def test_cli_llamacpp_flags_reach_transcribe(monkeypatch, tmp_path):
    captured = {}

    class _Res:
        text = "ok"

    def fake_transcribe(*args, **kwargs):
        captured.update(kwargs)
        return _Res()

    monkeypatch.setattr(cli, "transcribe", fake_transcribe)
    image = tmp_path / "p.png"
    image.write_bytes(b"png")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "wecos-ocr",
            "image",
            str(image),
            "--backend",
            "llamacpp",
            "--endpoint",
            "http://127.0.0.1:8091",
            "--output-format",
            "markdown",
            "--reject-on-guard-trigger",
        ],
    )
    cli.main()
    assert captured["backend"] == "llamacpp"
    assert captured["endpoint"] == "http://127.0.0.1:8091"
    assert captured["output_format"] == "markdown"
    assert captured["reject_on_guard_trigger"] is True
