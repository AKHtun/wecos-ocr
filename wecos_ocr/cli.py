"""Command-Line Interface for wecos-ocr."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from . import __version__
from .backends.ollama import DEFAULT_OLLAMA_MODEL
from .epub_export import convert_epub_to_kfx, export_markdown_to_epub
from .linguistics.segmenter import analyze_myanmar_text
from .pipeline import convert_pdf_to_md, transcribe
from .translate import DEFAULT_TRANSLATE_MODEL, translate_markdown, translate_pdf


def _add_shared_ocr_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--backend",
        default="ollama",
        choices=["ollama", "tesseract", "llamacpp"],
        help="Inference backend",
    )
    p.add_argument("--model", default=DEFAULT_OLLAMA_MODEL, help="Model name (Ollama or llama.cpp)")
    p.add_argument(
        "--endpoint",
        default=None,
        help="Backend endpoint URL (for ollama or llamacpp)",
    )
    p.add_argument(
        "--output-format",
        choices=["plain", "markdown", "raw"],
        default=None,
        help="Structured output format for --backend llamacpp (Surya HTML)",
    )
    p.add_argument(
        "--reject-on-guard-trigger",
        action="store_true",
        help="Raise an error instead of returning output if llamacpp decode guard triggers",
    )
    p.add_argument("--lang", default="mya", help="Tesseract language code (e.g. mya, mya+eng, san)")
    p.add_argument("--timeout", type=int, default=120, help="Backend request timeout in seconds")
    p.add_argument("--no-enhance", action="store_true", help="Disable adaptive vision enhancement")
    p.add_argument("--no-repair", action="store_true", help="Disable orthographic spell correction")
    p.add_argument(
        "--document-year",
        type=int,
        default=None,
        help="Year of the document. Enables the MLC 2003 dictionary pass when >= 1900 "
        "(modern standard Burmese). Leave unset for archaic or unknown-date text.",
    )
    p.add_argument(
        "--use-dictionary",
        action="store_true",
        help="Force the MLC 2003 dictionary pass on (modern standard Burmese only).",
    )


def main():
    parser = argparse.ArgumentParser(
        prog="wecos-ocr",
        description="Sovereign Myanmar OCR, Segmentation, Translation & EPUB CLI",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Command: image
    img_parser = subparsers.add_parser("image", help="Transcribe a single image file")
    img_parser.add_argument("path", type=Path, help="Path to input image (JPG, PNG, WebP)")
    _add_shared_ocr_flags(img_parser)

    # Command: pdf
    pdf_parser = subparsers.add_parser("pdf", help="Convert a PDF document to Markdown")
    pdf_parser.add_argument("path", type=Path, help="Path to input PDF file")
    pdf_parser.add_argument("-o", "--output", type=Path, default=None, help="Output markdown file path")
    pdf_parser.add_argument("--dpi", type=int, default=150, help="Rendering DPI")
    pdf_parser.add_argument("--no-resume", action="store_true", help="Ignore existing page checkpoints and start fresh")
    _add_shared_ocr_flags(pdf_parser)

    # Command: segment
    seg_parser = subparsers.add_parser("segment", help="Segment Myanmar words, stops (။/၊), and paragraphs")
    seg_parser.add_argument("source", help="Input text string, file path (with --file), or '-' for stdin")
    seg_parser.add_argument("--file", action="store_true", help="Treat source argument as a UTF-8 file path")
    seg_parser.add_argument(
        "--mode",
        default="all",
        choices=("all", "words", "sentences", "clauses", "paragraphs"),
        help="Segmentation view to print",
    )
    seg_parser.add_argument("--break-on-stop", action="store_true", help="Split paragraph lines ending with stops")
    seg_parser.add_argument("--json", action="store_true", dest="as_json", help="Print JSON output")

    # Command: epub
    epub_parser = subparsers.add_parser("epub", help="Export Markdown to EPUB 3.0 (and optional KFX)")
    epub_parser.add_argument("input_md", type=Path, help="Input Markdown file")
    epub_parser.add_argument("-o", "--output", type=Path, default=None, help="Output EPUB file path")
    epub_parser.add_argument("--title", default=None, help="Override document title")
    epub_parser.add_argument("--author", default=None, help="Override document author")
    epub_parser.add_argument("--font", type=Path, default=None, help="Path to Myanmar TTF/OTF font to embed")
    epub_parser.add_argument("--no-font", action="store_true", help="Do not embed a Myanmar font")
    epub_parser.add_argument("--kfx", action="store_true", help="Also convert EPUB to KFX via boko CLI")

    # Command: translate
    tr_parser = subparsers.add_parser("translate", help="Translate a Markdown document cleanly")
    tr_parser.add_argument("input_md", type=Path, help="Path to input Markdown file")
    tr_parser.add_argument("-o", "--output", type=Path, default=None, help="Output .md or .epub path")
    tr_parser.add_argument("--from", dest="source_lang", default="auto", choices=["auto", "en", "my"])
    tr_parser.add_argument("--to", dest="target_lang", default="my", choices=["my", "en"])
    tr_parser.add_argument("--backend", default="ollama", choices=["ollama", "openai"])
    tr_parser.add_argument("--model", default=DEFAULT_TRANSLATE_MODEL, help="Translation model name")
    tr_parser.add_argument("--endpoint", default=None, help="Translation backend endpoint URL")
    tr_parser.add_argument("--register", default=None, choices=["formal", "colloquial"], help="Target Burmese register")
    tr_parser.add_argument("--bilingual", action="store_true", help="Include source blockquote above each translation")
    tr_parser.add_argument("--epub", action="store_true", help="Also export translated Markdown to EPUB 3.0")
    tr_parser.add_argument("--font", type=Path, default=None, help="Path to Myanmar TTF/OTF font for EPUB")
    tr_parser.add_argument("--no-font", action="store_true", help="Do not embed a Myanmar font")
    tr_parser.add_argument("--no-resume", action="store_true", help="Ignore existing block checkpoints")
    tr_parser.add_argument("--timeout", type=int, default=180, help="Translation request timeout in seconds")
    tr_parser.add_argument("--audit-json", type=Path, default=None, help="Write register/audit report JSON")

    # Command: pdf-translate
    pt_parser = subparsers.add_parser("pdf-translate", help="Extract/OCR a PDF and translate to Markdown or EPUB 3.0")
    pt_parser.add_argument("input_pdf", type=Path, help="Path to input PDF file")
    pt_parser.add_argument("-o", "--output", type=Path, default=None, help="Output .md or .epub path")
    pt_parser.add_argument("--from", dest="source_lang", default="auto", choices=["auto", "en", "my"])
    pt_parser.add_argument("--to", dest="target_lang", default="my", choices=["my", "en"])
    pt_parser.add_argument("--ocr-backend", default="ollama", choices=["ollama", "tesseract", "llamacpp"])
    pt_parser.add_argument("--ocr-model", default=DEFAULT_OLLAMA_MODEL, help="OCR model name")
    pt_parser.add_argument("--translate-backend", default="ollama", choices=["ollama", "openai"])
    pt_parser.add_argument("--translate-model", default=DEFAULT_TRANSLATE_MODEL, help="Translation model name")
    pt_parser.add_argument("--translate-endpoint", default=None, help="Translation backend endpoint URL")
    pt_parser.add_argument("--register", default=None, choices=["formal", "colloquial"], help="Target Burmese register")
    pt_parser.add_argument("--bilingual", action="store_true", help="Include source blockquote above each translation")
    ocr_mode_grp = pt_parser.add_mutually_exclusive_group()
    ocr_mode_grp.add_argument("--force-ocr", action="store_true", help="Run OCR on every page even if text layer exists")
    ocr_mode_grp.add_argument("--text-only", action="store_true", help="Use native PDF text layer only (never OCR)")
    pt_parser.add_argument("--dpi", type=int, default=150, help="Rendering DPI for OCR pages")
    pt_parser.add_argument("--epub", action="store_true", help="Also export translated Markdown to EPUB 3.0")
    pt_parser.add_argument("--font", type=Path, default=None, help="Path to Myanmar TTF/OTF font for EPUB")
    pt_parser.add_argument("--no-font", action="store_true", help="Do not embed a Myanmar font")
    pt_parser.add_argument("--no-resume", action="store_true", help="Ignore existing block checkpoints")
    pt_parser.add_argument("--timeout", type=int, default=180, help="Request timeout in seconds")
    pt_parser.add_argument("--audit-json", type=Path, default=None, help="Write register/audit report JSON")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    if args.command == "image":
        if not args.path.exists():
            print(f"Error: File not found: {args.path}", file=sys.stderr)
            sys.exit(1)
        extra_kwargs = {}
        if args.endpoint is not None:
            extra_kwargs["endpoint"] = args.endpoint
        if args.output_format is not None:
            extra_kwargs["output_format"] = args.output_format
        if args.reject_on_guard_trigger:
            extra_kwargs["reject_on_guard_trigger"] = True
        res = transcribe(
            args.path,
            backend=args.backend,
            model=args.model,
            lang=args.lang,
            timeout=args.timeout,
            enhance=not args.no_enhance,
            repair=not args.no_repair,
            document_year=args.document_year,
            use_dictionary=args.use_dictionary or None,
            **extra_kwargs,
        )
        print(res.text)

    elif args.command == "pdf":
        if not args.path.exists():
            print(f"Error: File not found: {args.path}", file=sys.stderr)
            sys.exit(1)
        extra_kwargs = {}
        if args.endpoint is not None:
            extra_kwargs["endpoint"] = args.endpoint
        if args.output_format is not None:
            extra_kwargs["output_format"] = args.output_format
        if args.reject_on_guard_trigger:
            extra_kwargs["reject_on_guard_trigger"] = True
        md = convert_pdf_to_md(
            args.path,
            output_md=args.output,
            backend=args.backend,
            model=args.model,
            lang=args.lang,
            timeout=args.timeout,
            dpi=args.dpi,
            resume=not args.no_resume,
            enhance=not args.no_enhance,
            repair=not args.no_repair,
            document_year=args.document_year,
            use_dictionary=args.use_dictionary or None,
            **extra_kwargs,
        )
        if not args.output:
            print(md)
        else:
            print(f"Successfully converted {args.path} to {args.output}")

    elif args.command == "segment":
        if args.source == "-":
            raw = sys.stdin.read()
        elif args.file:
            p = Path(args.source)
            if not p.is_file():
                print(f"Error: File not found: {p}", file=sys.stderr)
                sys.exit(1)
            raw = p.read_text(encoding="utf-8")
        else:
            raw = args.source
        result = analyze_myanmar_text(raw, break_on_stop=args.break_on_stop)
        if args.as_json:
            payload = result if args.mode == "all" else {args.mode: result[args.mode]}
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        elif args.mode == "words":
            print(" ".join(result["words"]))
        elif args.mode in ("sentences", "clauses"):
            print("\n".join(result[args.mode]))
        else:
            print(result["reflowed_text"])

    elif args.command == "epub":
        if not args.input_md.is_file():
            print(f"Error: File not found: {args.input_md}", file=sys.stderr)
            sys.exit(1)
        out_epub = args.output if args.output else args.input_md.with_suffix(".epub")
        epub = export_markdown_to_epub(
            args.input_md,
            out_epub,
            title=args.title,
            author=args.author,
            font_path=args.font,
            embed_font=not args.no_font,
        )
        print(f"Exported EPUB 3: {epub}")
        if args.kfx:
            kfx = convert_epub_to_kfx(epub)
            print(f"Exported KFX: {kfx}")

    elif args.command == "translate":
        if not args.input_md.is_file():
            print(f"Error: File not found: {args.input_md}", file=sys.stderr)
            sys.exit(1)
        t_kw: dict = {"timeout": args.timeout}
        if args.endpoint is not None:
            t_kw["endpoint"] = args.endpoint
        is_direct_epub = args.output is not None and args.output.suffix.lower() == ".epub"
        md_out = None if is_direct_epub else args.output
        res = translate_markdown(
            args.input_md,
            output_md=md_out,
            source_lang=args.source_lang,
            target_lang=args.target_lang,
            backend=args.backend,
            model=args.model,
            register=args.register,
            bilingual=args.bilingual,
            resume=not args.no_resume,
            **t_kw,
        )
        if is_direct_epub and args.output is not None:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_md = Path(tmpdir) / f"{args.input_md.stem}_translated.md"
                tmp_md.write_text(res.text, encoding="utf-8")
                export_markdown_to_epub(
                    tmp_md,
                    args.output,
                    title=args.input_md.stem,
                    font_path=args.font,
                    embed_font=not args.no_font,
                )
            print(f"Translated EPUB 3 written to {args.output}")
        elif args.epub and args.output is not None:
            epub_path = args.output.with_suffix(".epub")
            export_markdown_to_epub(
                args.output,
                epub_path,
                title=args.input_md.stem,
                font_path=args.font,
                embed_font=not args.no_font,
            )
            print(f"Translated Markdown written to {args.output} (+ {epub_path})")
        elif args.output is not None:
            print(f"Translated Markdown written to {args.output}")
        else:
            print(res.text)
        if args.audit_json is not None:
            args.audit_json.parent.mkdir(parents=True, exist_ok=True)
            args.audit_json.write_text(
                json.dumps(res.audit, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    elif args.command == "pdf-translate":
        if not args.input_pdf.is_file():
            print(f"Error: File not found: {args.input_pdf}", file=sys.stderr)
            sys.exit(1)
        use_ocr = True if args.force_ocr else (False if args.text_only else None)
        t_kw = {"timeout": args.timeout}
        if args.translate_endpoint is not None:
            t_kw["endpoint"] = args.translate_endpoint
        res = translate_pdf(
            args.input_pdf,
            output_path=args.output,
            source_lang=args.source_lang,
            target_lang=args.target_lang,
            use_ocr=use_ocr,
            dpi=args.dpi,
            ocr_backend=args.ocr_backend,
            ocr_model=args.ocr_model,
            translate_backend=args.translate_backend,
            translate_model=args.translate_model,
            translate_kwargs=t_kw,
            register=args.register,
            bilingual=args.bilingual,
            also_epub=args.epub,
            font_path=args.font,
            embed_font=not args.no_font,
            resume=not args.no_resume,
        )
        if args.output is None:
            print(res.text)
        elif res.epub_path is not None and res.epub_path != args.output:
            print(f"Translated PDF written to {args.output} (+ {res.epub_path})")
        else:
            print(f"Translated PDF written to {args.output}")
        if args.audit_json is not None:
            args.audit_json.parent.mkdir(parents=True, exist_ok=True)
            args.audit_json.write_text(
                json.dumps(res.audit, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )


if __name__ == "__main__":
    main()
