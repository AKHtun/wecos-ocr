# Changelog

All notable changes to `wecos-ocr` will be documented in this file.

## [Unreleased]

## [0.3.0] - 2026-12-09

### Added
- Standalone EN <-> MY Markdown & PDF translation pipeline (`wecos_ocr/translate.py`): `OllamaTranslator` (default `hf.co/tencent/Hy-MT3-30B-A3B-GGUF:Q4_K_M`), `OpenAICompatibleTranslator`, `translate_text`, `translate_markdown` (frontmatter/code/page-header preservation + per-block checkpoint resume + bilingual quote-block formatting), and `translate_pdf` (hybrid native text-layer + OCR fallback + `.epub` export).
- MIT-licensed Burmese register & script-leak auditor (`wecos_ocr/linguistics/register_checker.py`) wired into `translate` audits and exported via `wecos_ocr.linguistics`.
- CLI subcommands `wecos-ocr translate` and `wecos-ocr pdf-translate` with `--register`, `--bilingual`, `--epub`, `--force-ocr` / `--text-only`, and `--audit-json`.

## [0.2.0] - 2026-12-09

### Added
- `LlamaCppBackend` (`--backend llamacpp`) for OpenAI-compatible `llama-server` multimodal OCR (including Surya `<div data-label=...>` structured Markdown/plain/raw conversion via `html_to_markdown()` and `strip_html_text()`), with loopback proxy bypass.
- MIT-licensed `ocr_guards.py` (`decode_gate`, `repeated_suffix`, `OCRDecodeGuardError`, `pad_image_for_ocr`, `cer`, `bucket`) wired into `LlamaCppBackend` and `transcribe()`.
- `loop.py`, MIT-licensed `protected_spans.py` (URLs, Latin identifiers, numeric/wa tokens, anchored personal honorifics), and `proofread.py` (`proofread_draft` second-pass VLM proofreader with protected-span abstention).
- `segmenter.py` (`segment_words`, `split_sentences`, `split_clauses`, `reflow_paragraphs`, `analyze_myanmar_text`) plus `wecos-ocr segment` CLI subcommand and MIT `myanmartools_words.jsonl` lexicon asset.
- `epub_export.py` (`export_markdown_to_epub`, optional `boko` KFX subprocess hook) plus `wecos-ocr epub` CLI subcommand.
- `THIRD_PARTY_LICENSES.md` and wheel `force-include` for `wecos_ocr/linguistics/data`.

### Fixed
- Merged v0.1.0 fixes into release history: default Ollama model alignment (`hf.co/AKHtun/wecos-myanmar-ocr-8b-GGUF`), per-page PDF checkpointing/resume, timeout retries, removal of unshipped aliases, `--lang` / `--timeout` / `--version` CLI flags, and `ruff` CI checks.

## [0.1.0] - 2026-11-24

### Changed
- Made the MLC 2003 modern-dictionary orthographic pass opt-in (`document_year >= 1900` or `use_dictionary=True`), preventing semantic corruption on historical/archaic Burmese documents.
- Exposed `--document-year` and `--use-dictionary` on the CLI and anchored the README to WEcoS.

### Added
- Initial release: adaptive scanned-plate vision enhancement, 12-category Zin Maung Maung & Mikami (2008) syllable segmentation FSA, MLC 2003 optical confusion/ligature repair, Ollama & Tesseract backends, and CLI.
