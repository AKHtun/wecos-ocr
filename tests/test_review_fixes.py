"""Regression tests covering Muse's 6 Dec 2026 review findings."""

import json
import sys
import types
import urllib.error

import pytest
from PIL import Image

import wecos_ocr
from wecos_ocr import cli
from wecos_ocr.backends.ollama import DEFAULT_OLLAMA_MODEL, OllamaBackend
from wecos_ocr.pipeline import _get_backend, convert_pdf_to_md


def test_default_model_aligned_with_documented_hf_name():
    assert DEFAULT_OLLAMA_MODEL == "hf.co/AKHtun/wecos-myanmar-ocr-8b-GGUF"
    assert OllamaBackend().model == DEFAULT_OLLAMA_MODEL


def test_vllm_alias_rejected_cleanly():
    with pytest.raises(ValueError, match="Unknown OCR backend"):
        _get_backend("vllm")


def test_ollama_retries_once_on_timeout_then_succeeds(monkeypatch):
    calls = {"count": 0}

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({"response": "မြန်မာစာ"}).encode("utf-8")

    def fake_urlopen(req, timeout=None):
        calls["count"] += 1
        if calls["count"] == 1:
            raise urllib.error.URLError(TimeoutError("cold load"))
        return _FakeResp()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    backend = OllamaBackend(timeout=30, retries=1)
    img = Image.new("RGB", (32, 32), color=(255, 255, 255))

    assert backend.ocr_image(img) == "မြန်မာစာ"
    assert calls["count"] == 2


def test_ollama_timeout_raises_actionable_message(monkeypatch):
    def always_timeout(req, timeout=None):
        raise TimeoutError("timed out")

    monkeypatch.setattr("urllib.request.urlopen", always_timeout)
    backend = OllamaBackend(timeout=15, retries=1)
    img = Image.new("RGB", (32, 32), color=(255, 255, 255))

    with pytest.raises(TimeoutError, match="cold-loading"):
        backend.ocr_image(img)


def test_cli_version_flag(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["wecos-ocr", "--version"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 0
    assert wecos_ocr.__version__ in capsys.readouterr().out


def test_cli_passes_lang_and_timeout(monkeypatch, tmp_path):
    captured = {}

    class _Res:
        text = "ok"

    def fake_transcribe(*args, **kwargs):
        captured.update(kwargs)
        return _Res()

    monkeypatch.setattr(cli, "transcribe", fake_transcribe)
    image = tmp_path / "p.jpg"
    image.write_bytes(b"fake")
    monkeypatch.setattr(
        sys, "argv",
        ["wecos-ocr", "image", str(image), "--backend", "tesseract", "--lang", "san", "--timeout", "240"],
    )
    cli.main()

    assert captured["backend"] == "tesseract"
    assert captured["lang"] == "san"
    assert captured["timeout"] == 240
    assert captured["model"] == DEFAULT_OLLAMA_MODEL


def test_pdf_checkpoint_resume(monkeypatch, tmp_path):
    pdf = tmp_path / "book.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    out_md = tmp_path / "book.md"

    class _FakePix:
        width = 8
        height = 8
        samples = b"\xff" * (8 * 8 * 3)

    class _FakePage:
        def get_pixmap(self, dpi=150):
            return _FakePix()

    class _FakeDoc:
        def __iter__(self):
            return iter([_FakePage(), _FakePage()])

        def close(self):
            pass

    fake_fitz = types.SimpleNamespace(open=lambda p: _FakeDoc())
    monkeypatch.setitem(sys.modules, "fitz", fake_fitz)

    # First run: page 1 succeeds, page 2 fails mid-book
    calls_run1 = {"n": 0}

    def flaky_transcribe(img, **kwargs):
        calls_run1["n"] += 1
        if calls_run1["n"] == 2:
            raise RuntimeError("simulated crash on page 2")
        return wecos_ocr.OCRResult(text="Page One Text", raw_text="Page One Text", engine="mock")

    monkeypatch.setattr("wecos_ocr.pipeline.transcribe", flaky_transcribe)
    with pytest.raises(RuntimeError, match="simulated crash"):
        convert_pdf_to_md(pdf, output_md=out_md)

    ckpt_dir = tmp_path / ".book.md.checkpoints"
    assert (ckpt_dir / "page_00001.md").exists()
    assert not (ckpt_dir / "page_00002.md").exists()

    # Second run: resumes from page 2 without re-running page 1
    calls_run2 = {"n": 0}

    def steady_transcribe(img, **kwargs):
        calls_run2["n"] += 1
        return wecos_ocr.OCRResult(text="Page Two Text", raw_text="Page Two Text", engine="mock")

    monkeypatch.setattr("wecos_ocr.pipeline.transcribe", steady_transcribe)
    md = convert_pdf_to_md(pdf, output_md=out_md, resume=True)

    assert calls_run2["n"] == 1
    assert "Page One Text" in md
    assert "Page Two Text" in md
    assert out_md.exists()
    assert not ckpt_dir.exists()
