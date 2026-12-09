"""Tests for standalone Markdown -> EPUB 3.0 exporter and CLI epub command."""
from __future__ import annotations

import sys
import zipfile
from xml.etree import ElementTree as ET

import pytest

from wecos_ocr import cli, export_markdown_to_epub
from wecos_ocr.epub_export import convert_epub_to_kfx, parse_markdown_document


def test_parse_and_export_page_based_epub(tmp_path):
    md = tmp_path / "sample_book.md"
    md.write_text(
        '---\ntitle: "မြန်မာ စာအုပ်"\nauthor: "Test Author"\n---\n\n'
        "# မြန်မာ စာအုပ်\n\n"
        "## Page 1\n\nပထမ စာမျက်နှာ။\n\n"
        "## Page 2\n\nဒုတိယ စာမျက်နှာ & မှတ်စု။\n",
        encoding="utf-8",
    )
    parsed = parse_markdown_document(md.read_text(encoding="utf-8"))
    assert parsed["title"] == "မြန်မာ စာအုပ်"
    assert parsed["language"] == "my"
    assert len(parsed["sections"]) == 3

    epub_out = tmp_path / "sample_book.epub"
    export_markdown_to_epub(md, epub_out, embed_font=False)
    assert epub_out.is_file()

    with zipfile.ZipFile(epub_out, "r") as zf:
        names = set(zf.namelist())
        assert {"mimetype", "META-INF/container.xml", "OEBPS/content.opf", "OEBPS/nav.xhtml", "OEBPS/toc.ncx"} <= names
        assert zf.read("mimetype") == b"application/epub+zip"
        assert 'epub:type="page-list"' in zf.read("OEBPS/nav.xhtml").decode("utf-8")
        # Every XHTML & XML file must parse cleanly
        for name in names:
            if name.endswith((".xhtml", ".opf", ".ncx", ".xml")):
                ET.fromstring(zf.read(name))


def test_convert_epub_to_kfx_errors_without_boko_and_cli_epub(monkeypatch, tmp_path):
    md = tmp_path / "note.md"
    md.write_text("# Title\n\nBody text.", encoding="utf-8")
    out_epub = tmp_path / "out.epub"

    monkeypatch.setattr(sys, "argv", ["wecos-ocr", "epub", str(md), "-o", str(out_epub), "--no-font"])
    cli.main()
    assert out_epub.is_file()

    monkeypatch.setattr("wecos_ocr.epub_export.shutil.which", lambda _cmd: None)
    with pytest.raises(FileNotFoundError, match="boko"):
        convert_epub_to_kfx(out_epub)
