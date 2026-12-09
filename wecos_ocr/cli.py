"""Command-Line Interface for wecos-ocr."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .backends.ollama import DEFAULT_OLLAMA_MODEL
from .epub_export import convert_epub_to_kfx, export_markdown_to_epub
from .linguistics.segmenter import analyze_myanmar_text
from .pipeline import convert_pdf_to_md, transcribe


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
        description="Sovereign Myanmar Optical Character Recognition, Segmentation & EPUB CLI",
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


if __name__ == "__main__":
    main()
