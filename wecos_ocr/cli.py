"""Command-Line Interface for wecos-ocr."""

import argparse
import sys
from pathlib import Path

from . import __version__
from .backends.ollama import DEFAULT_OLLAMA_MODEL
from .pipeline import convert_pdf_to_md, transcribe


def main():
    parser = argparse.ArgumentParser(
        prog="wecos-ocr",
        description="Sovereign Myanmar Optical Character Recognition & Syllable CLI"
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Command: image
    img_parser = subparsers.add_parser("image", help="Transcribe a single image file")
    img_parser.add_argument("path", type=Path, help="Path to input image (JPG, PNG, WebP)")
    img_parser.add_argument("--backend", default="ollama", choices=["ollama", "tesseract"], help="Inference backend")
    img_parser.add_argument("--model", default=DEFAULT_OLLAMA_MODEL, help="Ollama model name")
    img_parser.add_argument("--lang", default="mya", help="Tesseract language code (e.g. mya, mya+eng, san)")
    img_parser.add_argument("--timeout", type=int, default=120, help="Ollama request timeout in seconds")
    img_parser.add_argument("--no-enhance", action="store_true", help="Disable adaptive vision enhancement")
    img_parser.add_argument("--no-repair", action="store_true", help="Disable orthographic spell correction")
    img_parser.add_argument(
        "--document-year", type=int, default=None,
        help="Year of the document. Enables the MLC 2003 dictionary pass when >= 1900 "
             "(modern standard Burmese). Leave unset for archaic or unknown-date text.",
    )
    img_parser.add_argument(
        "--use-dictionary", action="store_true",
        help="Force the MLC 2003 dictionary pass on (modern standard Burmese only).",
    )

    # Command: pdf
    pdf_parser = subparsers.add_parser("pdf", help="Convert a PDF document to Markdown")
    pdf_parser.add_argument("path", type=Path, help="Path to input PDF file")
    pdf_parser.add_argument("-o", "--output", type=Path, default=None, help="Output markdown file path")
    pdf_parser.add_argument("--backend", default="ollama", choices=["ollama", "tesseract"], help="Inference backend")
    pdf_parser.add_argument("--model", default=DEFAULT_OLLAMA_MODEL, help="Ollama model name")
    pdf_parser.add_argument("--lang", default="mya", help="Tesseract language code (e.g. mya, mya+eng, san)")
    pdf_parser.add_argument("--timeout", type=int, default=120, help="Ollama request timeout in seconds")
    pdf_parser.add_argument("--dpi", type=int, default=150, help="Rendering DPI")
    pdf_parser.add_argument("--no-resume", action="store_true", help="Ignore existing page checkpoints and start fresh")
    pdf_parser.add_argument("--no-enhance", action="store_true", help="Disable adaptive vision enhancement")
    pdf_parser.add_argument("--no-repair", action="store_true", help="Disable orthographic spell correction")
    pdf_parser.add_argument(
        "--document-year", type=int, default=None,
        help="Year of the document. Enables the MLC 2003 dictionary pass when >= 1900 "
             "(modern standard Burmese). Leave unset for archaic or unknown-date text.",
    )
    pdf_parser.add_argument(
        "--use-dictionary", action="store_true",
        help="Force the MLC 2003 dictionary pass on (modern standard Burmese only).",
    )

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    if args.command == "image":
        if not args.path.exists():
            print(f"Error: File not found: {args.path}", file=sys.stderr)
            sys.exit(1)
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
        )
        print(res.text)

    elif args.command == "pdf":
        if not args.path.exists():
            print(f"Error: File not found: {args.path}", file=sys.stderr)
            sys.exit(1)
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
        )
        if not args.output:
            print(md)
        else:
            print(f"Successfully converted {args.path} to {args.output}")


if __name__ == "__main__":
    main()
