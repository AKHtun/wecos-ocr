"""Tests for standalone EN <-> MY translation, checkpoints, hybrid PDF translation, and CLI."""
from __future__ import annotations

import json
import sys
import types
import urllib.error
import zipfile

import pytest

import wecos_ocr
from wecos_ocr import (
    OllamaTranslator,
    OpenAICompatibleTranslator,
    cli,
    translate_markdown,
    translate_pdf,
    translate_text,
)
from wecos_ocr.translate import _get_translator


def test_translate_text_audits_register_script_urls_and_loops():
    # Clean formal Burmese passes target_register="formal"
    ok = translate_text(
        "See https://example.org for ISO 4406 details.",
        source_lang="en",
        target_lang="my",
        register="formal",
        translate_fn=lambda _t: "ISO 4406 အတွက် https://example.org တွင် ကြည့်ရှုပါသည်။",
    )
    assert ok.source_lang == "en"
    assert ok.target_lang == "my"
    assert ok.audit["missing_urls"] == []
    assert ok.audit["loop_detected"] is False
    assert ok.audit["register_violations"] == []
    assert ok.audit["thai_positions"] == []

    # Colloquial drift, missing URL, Thai contamination, and repetition are flagged
    bad = translate_text(
        "Check https://example.org now.",
        target_lang="my",
        register="formal",
        translate_fn=lambda _t: "စစ်ဆေးတယ် ก\n" * 8,
    )
    assert bad.audit["missing_urls"] == ["https://example.org"]
    assert bad.audit["loop_detected"] is True
    assert len(bad.audit["register_violations"]) >= 1
    assert len(bad.audit["thai_positions"]) >= 1


def test_translate_markdown_preserves_structure_bilingual_and_resumes(tmp_path):
    src_md = (
        '---\ntitle: "Sample Doc"\nauthor: "Tester"\n---\n\n'
        "## Page 1\n\n"
        "First paragraph here.\n\n"
        "```python\nprint('keep code')\n```\n\n"
        "## Page 2\n\n"
        "Second paragraph here.\n"
    )
    calls = {"n": 0}

    def flaky_fn(block: str) -> str:
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("simulated mid-doc failure")
        return f"MY({block})"

    out_md = tmp_path / "book_my.md"
    with pytest.raises(RuntimeError, match="simulated mid-doc failure"):
        translate_markdown(src_md, output_md=out_md, target_lang="my", translate_fn=flaky_fn)

    ckpt_dir = tmp_path / ".book_my.md.checkpoints"
    assert (ckpt_dir / "block_00001.json").is_file()
    assert not (ckpt_dir / "block_00002.json").is_file()

    # Resume runs only block 2
    resumed_calls = {"n": 0}

    def steady_fn(block: str) -> str:
        resumed_calls["n"] += 1
        return f"မြန်မာ({block})။"

    res = translate_markdown(
        src_md,
        output_md=out_md,
        target_lang="my",
        bilingual=True,
        resume=True,
        translate_fn=steady_fn,
    )
    assert resumed_calls["n"] == 1
    assert res.audit["total_blocks"] == 2
    assert res.audit["resumed_blocks"] == 1
    assert out_md.is_file()
    assert not ckpt_dir.exists()
    assert "title: \"Sample Doc\"" in res.text
    assert "## Page 1" in res.text
    assert "```python\nprint('keep code')\n```" in res.text
    assert "> First paragraph here.\n\nMY(First paragraph here.)" in res.text
    assert "> Second paragraph here.\n\nမြန်မာ(Second paragraph here.)။" in res.text


def test_translate_markdown_ignores_stale_or_corrupt_checkpoints(tmp_path):
    out_md = tmp_path / "changed.md"
    ckpt_dir = tmp_path / "checkpoints"
    calls = {"n": 0}

    def translate_fn(block: str) -> str:
        calls["n"] += 1
        return f"translation {calls['n']}: {block}"

    translate_markdown(
        "Original paragraph.",
        output_md=out_md,
        checkpoint_dir=ckpt_dir,
        target_lang="en",
        translate_fn=translate_fn,
    )

    result = translate_markdown(
        "Changed paragraph.",
        output_md=out_md,
        checkpoint_dir=ckpt_dir,
        target_lang="en",
        translate_fn=translate_fn,
    )

    assert calls["n"] == 2
    assert result.audit["resumed_blocks"] == 0
    assert "Changed paragraph." in result.text

    ckpt_file = ckpt_dir / "block_00001.json"
    ckpt_file.write_text("{broken", encoding="utf-8")
    result = translate_markdown(
        "Changed paragraph.",
        output_md=out_md,
        checkpoint_dir=ckpt_dir,
        target_lang="en",
        translate_fn=translate_fn,
    )

    assert calls["n"] == 3
    assert result.audit["resumed_blocks"] == 0

    ckpt_file.write_text("[]", encoding="utf-8")
    result = translate_markdown(
        "Changed paragraph.",
        output_md=out_md,
        checkpoint_dir=ckpt_dir,
        target_lang="en",
        translate_fn=translate_fn,
    )

    assert calls["n"] == 4
    assert result.audit["resumed_blocks"] == 0


def test_translate_markdown_invalidates_checkpoint_when_backend_settings_change(tmp_path):
    translator = OllamaTranslator()
    calls = {"n": 0}

    def fake_translate(text: str, **_kwargs) -> str:
        calls["n"] += 1
        return f"translation {calls['n']}: {text}"

    translator.translate = fake_translate
    kwargs = {
        "target_lang": "en",
        "backend": translator,
        "checkpoint_dir": tmp_path / "checkpoints",
    }

    translate_markdown("A paragraph.", **kwargs)
    translator.endpoint = "http://localhost:11435"
    endpoint_result = translate_markdown("A paragraph.", **kwargs)
    translator.temperature = 0.8
    temperature_result = translate_markdown("A paragraph.", **kwargs)
    resumed_result = translate_markdown("A paragraph.", **kwargs)

    assert calls["n"] == 3
    assert endpoint_result.audit["resumed_blocks"] == 0
    assert temperature_result.audit["resumed_blocks"] == 0
    assert resumed_result.audit["resumed_blocks"] == 1


def test_translate_markdown_rejects_checkpoint_with_invalid_audit_types(tmp_path):
    calls = {"n": 0}

    def translate_fn(block: str) -> str:
        calls["n"] += 1
        return f"translation {calls['n']}: {block}"

    ckpt_dir = tmp_path / "checkpoints"
    translate_markdown(
        "A paragraph.",
        target_lang="en",
        checkpoint_dir=ckpt_dir,
        translate_fn=translate_fn,
    )
    ckpt_file = ckpt_dir / "block_00001.json"
    checkpoint = json.loads(ckpt_file.read_text(encoding="utf-8"))
    checkpoint["audit"]["missing_urls"] = 1
    ckpt_file.write_text(json.dumps(checkpoint), encoding="utf-8")

    result = translate_markdown(
        "A paragraph.",
        target_lang="en",
        checkpoint_dir=ckpt_dir,
        translate_fn=translate_fn,
    )

    assert calls["n"] == 2
    assert result.audit["resumed_blocks"] == 0


def test_translate_markdown_regenerates_checkpoint_with_invalid_utf8(tmp_path):
    calls = {"n": 0}

    def translate_fn(block: str) -> str:
        calls["n"] += 1
        return f"translation {calls['n']}: {block}"

    ckpt_dir = tmp_path / "checkpoints"
    translate_markdown(
        "A paragraph.",
        target_lang="en",
        checkpoint_dir=ckpt_dir,
        translate_fn=translate_fn,
    )
    (ckpt_dir / "block_00001.json").write_bytes(b"\xff")

    result = translate_markdown(
        "A paragraph.",
        target_lang="en",
        checkpoint_dir=ckpt_dir,
        translate_fn=translate_fn,
    )

    assert calls["n"] == 2
    assert result.audit["resumed_blocks"] == 0


def test_translator_http_backends_and_timeout_retry(monkeypatch):
    with pytest.raises(ValueError, match="Unknown translation backend"):
        _get_translator("deepl")

    calls = {"ollama": 0, "openai": 0}

    class _FakeResp:
        def __init__(self, payload: dict):
            self._payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps(self._payload).encode("utf-8")

    def fake_urlopen(req, timeout=None):
        if "/api/chat" in req.full_url:
            calls["ollama"] += 1
            if calls["ollama"] == 1:
                raise urllib.error.URLError(TimeoutError("cold load"))
            return _FakeResp({"message": {"content": "မင်္ဂလာပါ။"}})
        calls["openai"] += 1
        assert req.headers.get("Authorization") == "Bearer secret-key"
        return _FakeResp({"choices": [{"message": {"content": "Hello world."}}]})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    ol = OllamaTranslator(timeout=15, retries=1)
    assert ol.translate("Hello.", source_lang="en", target_lang="my", register="formal") == "မင်္ဂလာပါ။"
    assert calls["ollama"] == 2

    oa = OpenAICompatibleTranslator(endpoint="http://127.0.0.1:8080", api_key="secret-key")
    assert oa.translate("မင်္ဂလာပါ။", source_lang="my", target_lang="en") == "Hello world."
    assert calls["openai"] == 1


def test_translate_pdf_hybrid_auto_and_epub_export(monkeypatch, tmp_path):
    pdf_path = tmp_path / "hybrid.pdf"
    pdf_path.write_bytes(b"%PDF-1.4")

    class _FakePix:
        width = 8
        height = 8
        samples = b"\xff" * (8 * 8 * 3)

    class _FakePage:
        def __init__(self, txt: str):
            self._txt = txt

        def get_text(self, mode="text"):
            return self._txt

        def get_pixmap(self, dpi=150):
            return _FakePix()

    class _FakeDoc:
        def __iter__(self):
            return iter([
                _FakePage("Born digital page one has plenty of readable ASCII prose over forty chars."),
                _FakePage(""),
            ])

        def close(self):
            pass

    monkeypatch.setitem(sys.modules, "fitz", types.SimpleNamespace(open=lambda _p: _FakeDoc()))
    monkeypatch.setattr(
        "wecos_ocr.translate.transcribe",
        lambda _img, **_kw: wecos_ocr.OCRResult(text="Scanned page two text.", raw_text="Scanned page two text.", engine="mock"),
    )

    out_epub = tmp_path / "hybrid_bilingual.epub"
    res = translate_pdf(
        pdf_path,
        output_path=out_epub,
        bilingual=True,
        embed_font=False,
        translate_fn=lambda blk: f"ဘာသာပြန်: {blk}",
    )
    assert res.audit["extraction"] == {"text_layer_pages": 1, "ocr_pages": 1}
    assert res.epub_path == out_epub
    assert out_epub.is_file()
    with zipfile.ZipFile(out_epub, "r") as zf:
        assert "OEBPS/nav.xhtml" in zf.namelist()
        nav = zf.read("OEBPS/nav.xhtml").decode("utf-8")
        assert 'epub:type="page-list"' in nav


def test_cli_translate_and_pdf_translate(monkeypatch, tmp_path):
    md_file = tmp_path / "doc.md"
    md_file.write_text("# Heading\n\nBody paragraph.", encoding="utf-8")
    out_md = tmp_path / "doc_my.md"
    audit_json = tmp_path / "audit.json"

    captured = {}

    def fake_tr_md(path, **kwargs):
        captured["translate_path"] = path
        captured["translate_kw"] = kwargs
        kwargs["output_md"].write_text("Translated", encoding="utf-8")
        return wecos_ocr.TranslationResult(
            text="Translated",
            source_lang="en",
            target_lang="my",
            backend="ollama",
            model="m",
            audit={"total_blocks": 1},
            output_path=kwargs["output_md"],
        )

    monkeypatch.setattr(cli, "translate_markdown", fake_tr_md)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "wecos-ocr",
            "translate",
            str(md_file),
            "-o",
            str(out_md),
            "--register",
            "formal",
            "--bilingual",
            "--audit-json",
            str(audit_json),
        ],
    )
    cli.main()
    assert captured["translate_path"] == md_file
    assert captured["translate_kw"]["register"] == "formal"
    assert captured["translate_kw"]["bilingual"] is True
    assert json.loads(audit_json.read_text(encoding="utf-8"))["total_blocks"] == 1

    pdf_file = tmp_path / "doc.pdf"
    pdf_file.write_bytes(b"%PDF-1.4")
    pt_captured = {}

    def fake_tr_pdf(path, **kwargs):
        pt_captured["pdf_path"] = path
        pt_captured["kw"] = kwargs
        return wecos_ocr.TranslationResult(
            text="Translated PDF",
            source_lang="en",
            target_lang="my",
            backend="ollama",
            model="m",
            audit={"total_blocks": 1},
            output_path=kwargs["output_path"],
        )

    monkeypatch.setattr(cli, "translate_pdf", fake_tr_pdf)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "wecos-ocr",
            "pdf-translate",
            str(pdf_file),
            "-o",
            str(tmp_path / "out.epub"),
            "--ocr-backend",
            "llamacpp",
            "--translate-backend",
            "openai",
            "--text-only",
            "--bilingual",
        ],
    )
    cli.main()
    assert pt_captured["pdf_path"] == pdf_file
    assert pt_captured["kw"]["use_ocr"] is False
    assert pt_captured["kw"]["ocr_backend"] == "llamacpp"
    assert pt_captured["kw"]["translate_backend"] == "openai"
    assert pt_captured["kw"]["bilingual"] is True
