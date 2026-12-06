# Changelog

All notable changes to `wecos-ocr` will be documented in this file.

## [Unreleased]

### Fixed
- Aligned the default Ollama model across `OllamaBackend`, `pipeline.py`, and `cli.py` to `hf.co/AKHtun/wecos-myanmar-ocr-8b-GGUF` (matching the README and Hugging Face repository).
- Implemented real per-page checkpointing and automatic resume in `convert_pdf_to_md()` (with `--no-resume` on `wecos-ocr pdf`).
- Removed the broken `"vllm"` alias to `OllamaBackend` and trimmed unshipped backend claims (Transformers, Cloud Vision) from docs and `pyproject.toml`.
- Added timeout retry (default 1 retry) with a clear cold-load message in `OllamaBackend`, plus `--timeout` on the CLI.
- Updated `README.md` installation instructions to install from GitHub while PyPI publishing is pending, and documented Tesseract system dependencies (`tesseract-ocr` + `mya` traineddata).

### Added
- `--lang` CLI flag and `lang` parameter in `transcribe()` / `convert_pdf_to_md()` for the Tesseract backend.
- `--version` flag on the `wecos-ocr` CLI.
- `tesseract` optional dependency extra in `pyproject.toml` and `ruff` lint + pip caching in CI.

## [0.1.0] - 2026-11-24

### Changed
- Made the MLC 2003 modern-dictionary orthographic pass opt-in (`document_year >= 1900` or `use_dictionary=True`), preventing semantic corruption on historical/archaic Burmese documents.
- Exposed `--document-year` and `--use-dictionary` on the CLI and anchored the README to WEcoS.

### Added
- Initial release: adaptive scanned-plate vision enhancement, 12-category Zin Maung Maung & Mikami (2008) syllable segmentation FSA, MLC 2003 optical confusion/ligature repair, Ollama & Tesseract backends, and CLI.
