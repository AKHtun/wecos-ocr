"""Standalone Markdown -> EPUB 3.0 exporter (+ optional GPL-3.0 `boko` KFX CLI hook).

Builds valid EPUB 3.0 archives from Markdown documents (including ``## Page N``
transcriptions produced by ``wecos-ocr pdf``) with:
  - EPUB 3 ``nav.xhtml`` TOC + ``epub:type="page-list"`` when page headers exist
  - Legacy ``toc.ncx`` fallback
  - Optional embedded Myanmar font when ``font_path`` is supplied and exists
  - Optional external CLI conversion to Kindle KFX via ``boko`` (GPL-3.0 binary,
    never statically linked; invoked strictly as a subprocess if installed).
"""
from __future__ import annotations

import argparse
import html
import re
import shutil
import subprocess
import sys
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_MYANMAR_FONT: Path | None = None
_PAGE_HEADING_RE = re.compile(r"^##\s+Page\s+(\d+)\b(.*)$", re.IGNORECASE)
_CHAPTER_HEADING_RE = re.compile(r"^(#{1,2})\s+(.+?)\s*$")


def _detect_language(text: str) -> str:
    non_ws = [c for c in text if not c.isspace()]
    if not non_ws:
        return "en"
    my_count = sum(1 for c in non_ws if "\u1000" <= c <= "\u109F")
    return "my" if (my_count / len(non_ws)) >= 0.15 else "en"


def _strip_frontmatter(md_text: str) -> tuple[dict[str, str], str]:
    meta: dict[str, str] = {}
    if not md_text.startswith("---"):
        return meta, md_text
    lines = md_text.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        return meta, md_text
    end_idx = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break
    if end_idx is None:
        return meta, md_text
    for raw in lines[1:end_idx]:
        if ":" not in raw:
            continue
        k, v = raw.split(":", 1)
        key = k.strip().lower()
        val = v.strip().strip('"').strip("'")
        if key:
            meta[key] = val
    return meta, "".join(lines[end_idx + 1 :]).lstrip()


def parse_markdown_document(md_text: str, default_title: str = "Untitled Document") -> dict[str, Any]:
    """Parse Markdown frontmatter, language, and chapters/pages into structured sections."""
    meta, body = _strip_frontmatter(md_text)
    title = meta.get("title") or default_title
    author = meta.get("author") or "wecos-ocr"
    language = meta.get("language") or _detect_language(body)

    lines = body.splitlines()
    page_matches = [i for i, ln in enumerate(lines) if _PAGE_HEADING_RE.match(ln.strip())]

    sections: list[dict[str, Any]] = []
    if page_matches:
        preamble = "\n".join(lines[: page_matches[0]]).strip()
        if preamble:
            first_h = next(
                (ln.lstrip("# ").strip() for ln in preamble.splitlines() if ln.strip().startswith("#")),
                title,
            )
            sections.append({"title": first_h or title, "body": preamble, "page_num": None})
        for idx, start in enumerate(page_matches):
            end = page_matches[idx + 1] if idx + 1 < len(page_matches) else len(lines)
            hdr = lines[start].strip()
            m = _PAGE_HEADING_RE.match(hdr)
            page_num = int(m.group(1)) if m else idx + 1
            sec_title = f"Page {page_num}"
            sec_body = "\n".join(lines[start:end]).strip()
            sections.append({"title": sec_title, "body": sec_body, "page_num": page_num})
    else:
        heading_idxs = [i for i, ln in enumerate(lines) if _CHAPTER_HEADING_RE.match(ln.strip())]
        if heading_idxs:
            if heading_idxs[0] > 0:
                pre = "\n".join(lines[: heading_idxs[0]]).strip()
                if pre:
                    sections.append({"title": title, "body": pre, "page_num": None})
            for idx, start in enumerate(heading_idxs):
                end = heading_idxs[idx + 1] if idx + 1 < len(heading_idxs) else len(lines)
                m = _CHAPTER_HEADING_RE.match(lines[start].strip())
                sec_title = m.group(2).strip() if m else f"Section {idx + 1}"
                sec_body = "\n".join(lines[start:end]).strip()
                sections.append({"title": sec_title, "body": sec_body, "page_num": None})
        else:
            sections.append({"title": title, "body": body.strip(), "page_num": None})

    if not sections:
        sections.append({"title": title, "body": "", "page_num": None})

    return {
        "title": title,
        "author": author,
        "language": language,
        "sections": sections,
    }


def _markdown_to_xhtml_fragment(md_body: str) -> str:
    """Render Markdown to an XHTML-safe HTML fragment."""
    try:
        import markdown

        frag = markdown.markdown(md_body, extensions=["tables", "fenced_code"])
        frag = re.sub(r"<(br|hr)(\s[^>]*)?>", r"<\1\2/>", frag, flags=re.IGNORECASE)
        return frag
    except ImportError:
        out: list[str] = []
        in_list = False
        for raw in md_body.splitlines():
            line = raw.strip()
            if not line:
                if in_list:
                    out.append("</ul>")
                    in_list = False
                continue
            if line.startswith("### "):
                if in_list:
                    out.append("</ul>")
                    in_list = False
                out.append(f"<h3>{html.escape(line[4:].strip())}</h3>")
            elif line.startswith("## "):
                if in_list:
                    out.append("</ul>")
                    in_list = False
                out.append(f"<h2>{html.escape(line[3:].strip())}</h2>")
            elif line.startswith("# "):
                if in_list:
                    out.append("</ul>")
                    in_list = False
                out.append(f"<h1>{html.escape(line[2:].strip())}</h1>")
            elif line.startswith("- ") or line.startswith("* "):
                if not in_list:
                    out.append("<ul>")
                    in_list = True
                out.append(f"<li>{html.escape(line[2:].strip())}</li>")
            elif line.startswith("> "):
                if in_list:
                    out.append("</ul>")
                    in_list = False
                out.append(f"<blockquote><p>{html.escape(line[2:].strip())}</p></blockquote>")
            else:
                if in_list:
                    out.append("</ul>")
                    in_list = False
                out.append(f"<p>{html.escape(line)}</p>")
        if in_list:
            out.append("</ul>")
        return "\n".join(out)


def export_markdown_to_epub(
    md_path: Path,
    out_epub: Path,
    *,
    title: str | None = None,
    author: str | None = None,
    font_path: Path | None = None,
    embed_font: bool = True,
) -> Path:
    """Convert a Markdown document into an EPUB 3.0 archive."""
    src = Path(md_path)
    if not src.is_file():
        raise FileNotFoundError(f"Markdown file not found: {src}")

    parsed = parse_markdown_document(src.read_text(encoding="utf-8"), default_title=src.stem)
    doc_title = title or parsed["title"]
    doc_author = author or parsed["author"]
    lang = parsed["language"]
    sections = parsed["sections"]

    resolved_font: Path | None = None
    if embed_font:
        cand = Path(font_path) if font_path else DEFAULT_MYANMAR_FONT
        if cand is not None and cand.is_file():
            resolved_font = cand

    out = Path(out_epub)
    out.parent.mkdir(parents=True, exist_ok=True)
    pub_uuid = f"urn:uuid:{uuid.uuid5(uuid.NAMESPACE_URL, str(src.resolve()))}"
    modified = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    manifest_items = [
        '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>',
        '<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>',
        '<item id="css" href="style.css" media-type="text/css"/>',
    ]
    spine_items: list[str] = []
    toc_links: list[str] = []
    page_list_links: list[str] = []
    ncx_points: list[str] = []

    font_css = ""
    if resolved_font is not None:
        ext = resolved_font.suffix.lower()
        media_type = "font/otf" if ext == ".otf" else "font/ttf"
        font_href = f"fonts/{resolved_font.name}"
        manifest_items.append(
            f'<item id="embedded-font" href="{html.escape(font_href)}" media-type="{media_type}"/>'
        )
        font_css = (
            "@font-face {\n"
            '  font-family: "WEcoSMyanmar";\n'
            f'  src: url("{font_href}");\n'
            "  font-weight: normal;\n"
            "  font-style: normal;\n"
            "}\n"
        )

    css_text = (
        font_css
        + 'body { font-family: "WEcoSMyanmar", "Pyidaungsu", "Noto Sans Myanmar", system-ui, serif; '
        "line-height: 1.75; margin: 1.4em; color: #1a1a1a; }\n"
        "h1, h2, h3 { color: #102a43; line-height: 1.35; }\n"
        "table { border-collapse: collapse; width: 100%; margin: 1em 0; }\n"
        "th, td { border: 1px solid #cbd5e1; padding: 6px 10px; text-align: left; }\n"
        "blockquote { border-left: 3px solid #94a3b8; margin: 1em 0; padding-left: 1em; color: #475569; }\n"
    )

    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mimetype", b"application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr(
            "META-INF/container.xml",
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">\n'
            "  <rootfiles>\n"
            '    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>\n'
            "  </rootfiles>\n"
            "</container>\n",
        )
        zf.writestr("OEBPS/style.css", css_text)
        if resolved_font is not None:
            zf.writestr(f"OEBPS/fonts/{resolved_font.name}", resolved_font.read_bytes())

        for idx, sec in enumerate(sections, start=1):
            ch_id = f"ch_{idx:03d}"
            ch_href = f"{ch_id}.xhtml"
            sec_title = sec["title"]
            frag = _markdown_to_xhtml_fragment(sec["body"])
            xhtml = (
                '<?xml version="1.0" encoding="utf-8"?>\n'
                "<!DOCTYPE html>\n"
                f'<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" '
                f'xml:lang="{html.escape(lang)}" lang="{html.escape(lang)}">\n'
                "<head>\n"
                f"  <title>{html.escape(sec_title)}</title>\n"
                '  <meta charset="utf-8"/>\n'
                '  <link rel="stylesheet" type="text/css" href="style.css"/>\n'
                "</head>\n"
                f"<body>\n{frag}\n</body>\n"
                "</html>\n"
            )
            zf.writestr(f"OEBPS/{ch_href}", xhtml)

            manifest_items.append(f'<item id="{ch_id}" href="{ch_href}" media-type="application/xhtml+xml"/>')
            spine_items.append(f'<itemref idref="{ch_id}"/>')
            toc_links.append(f'      <li><a href="{ch_href}">{html.escape(sec_title)}</a></li>')
            if sec["page_num"] is not None:
                page_list_links.append(f'      <li><a href="{ch_href}">{sec["page_num"]}</a></li>')
            ncx_points.append(
                f'    <navPoint id="np_{idx}" playOrder="{idx}">\n'
                f"      <navLabel><text>{html.escape(sec_title)}</text></navLabel>\n"
                f'      <content src="{ch_href}"/>\n'
                "    </navPoint>"
            )

        page_list_nav = ""
        if page_list_links:
            page_list_nav = (
                '\n  <nav epub:type="page-list" hidden="">\n'
                "    <h2>Pages</h2>\n"
                "    <ol>\n"
                + "\n".join(page_list_links)
                + "\n    </ol>\n"
                "  </nav>"
            )

        nav_xhtml = (
            '<?xml version="1.0" encoding="utf-8"?>\n'
            "<!DOCTYPE html>\n"
            f'<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" '
            f'xml:lang="{html.escape(lang)}" lang="{html.escape(lang)}">\n'
            "<head>\n"
            f"  <title>{html.escape(doc_title)}</title>\n"
            '  <meta charset="utf-8"/>\n'
            '  <link rel="stylesheet" type="text/css" href="style.css"/>\n'
            "</head>\n"
            "<body>\n"
            '  <nav epub:type="toc" id="toc">\n'
            "    <h1>Table of Contents</h1>\n"
            "    <ol>\n"
            + "\n".join(toc_links)
            + "\n    </ol>\n"
            "  </nav>"
            + page_list_nav
            + "\n</body>\n</html>\n"
        )
        zf.writestr("OEBPS/nav.xhtml", nav_xhtml)

        content_opf = (
            '<?xml version="1.0" encoding="utf-8"?>\n'
            '<package version="3.0" unique-identifier="pub-id" xmlns="http://www.idpf.org/2007/opf">\n'
            '  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">\n'
            f'    <dc:identifier id="pub-id">{html.escape(pub_uuid)}</dc:identifier>\n'
            f"    <dc:title>{html.escape(doc_title)}</dc:title>\n"
            f"    <dc:language>{html.escape(lang)}</dc:language>\n"
            f"    <dc:creator>{html.escape(doc_author)}</dc:creator>\n"
            f'    <meta property="dcterms:modified">{modified}</meta>\n'
            "  </metadata>\n"
            "  <manifest>\n    "
            + "\n    ".join(manifest_items)
            + "\n  </manifest>\n"
            '  <spine toc="ncx">\n    '
            + "\n    ".join(spine_items)
            + "\n  </spine>\n"
            "</package>\n"
        )
        zf.writestr("OEBPS/content.opf", content_opf)

        toc_ncx = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">\n'
            "  <head>\n"
            f'    <meta name="dtb:uid" content="{html.escape(pub_uuid)}"/>\n'
            '    <meta name="dtb:depth" content="1"/>\n'
            '    <meta name="dtb:totalPageCount" content="0"/>\n'
            '    <meta name="dtb:maxPageNumber" content="0"/>\n'
            "  </head>\n"
            f"  <docTitle><text>{html.escape(doc_title)}</text></docTitle>\n"
            "  <navMap>\n"
            + "\n".join(ncx_points)
            + "\n  </navMap>\n"
            "</ncx>\n"
        )
        zf.writestr("OEBPS/toc.ncx", toc_ncx)

    return out


def convert_epub_to_kfx(epub_path: Path, kfx_path: Path | None = None) -> Path:
    """Convert an EPUB file to Kindle KFX via external GPL-3.0 `boko` CLI subprocess."""
    src = Path(epub_path)
    if not src.is_file():
        raise FileNotFoundError(f"EPUB file not found: {src}")
    boko_bin = shutil.which("boko")
    if not boko_bin:
        raise FileNotFoundError("boko CLI not found on PATH. Install GPL-3.0 boko via: cargo install boko")
    target = Path(kfx_path) if kfx_path else src.with_suffix(".kfx")
    subprocess.run([boko_bin, "convert", str(src), str(target)], check=True)
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export Markdown to EPUB 3.0 (and optional KFX via boko)")
    parser.add_argument("input_md", help="Input Markdown file")
    parser.add_argument("-o", "--output", help="Output EPUB file path")
    parser.add_argument("--title", help="Override document title")
    parser.add_argument("--author", help="Override document author")
    parser.add_argument("--font", help="Path to Myanmar TTF/OTF font to embed")
    parser.add_argument("--no-font", action="store_true", help="Do not embed a Myanmar font")
    parser.add_argument("--kfx", action="store_true", help="Also convert EPUB to KFX via boko CLI")
    args = parser.parse_args(argv)

    in_path = Path(args.input_md)
    out_epub = Path(args.output) if args.output else in_path.with_suffix(".epub")
    epub = export_markdown_to_epub(
        in_path,
        out_epub,
        title=args.title,
        author=args.author,
        font_path=Path(args.font) if args.font else None,
        embed_font=not args.no_font,
    )
    print(f"[OK] EPUB 3 exported: {epub}")
    if args.kfx:
        kfx = convert_epub_to_kfx(epub)
        print(f"[OK] KFX exported: {kfx}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
