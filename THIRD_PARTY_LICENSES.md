# Third-Party Licenses and Optional External Tools

`wecos-ocr` core source code is licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).

## Bundled Components & Datasets

| Component / Path | License | Notes |
|---|---|---|
| `wecos_ocr/ocr_guards.py` | MIT | OCR decode guards, CER helpers, and non-scaling short-crop canvas padding utilities. |
| `wecos_ocr/protected_spans.py` | MIT | Deterministic Burmese protected-span and abstention gate. |
| `wecos_ocr/linguistics/register_checker.py` | MIT | Burmese literary/colloquial register triage, script-leak flags, and coherence surface checks. |
| `wecos_ocr/linguistics/data/myanmartools_words.jsonl` | MIT | Burmese word list; see [`wecos_ocr/linguistics/data/myanmartools_words_LICENSE.md`](wecos_ocr/linguistics/data/myanmartools_words_LICENSE.md). |

## Optional External Backends, Models & Tools (NOT Bundled)

These components are invoked at runtime over HTTP, CLI subprocess, or optional Python extras (`pip install "wecos-ocr[...]"`). Their licenses apply independently when you choose to install or run them:

- **PyMuPDF (`fitz`)** — **AGPL-3.0** (`pip install "wecos-ocr[pdf]"`). Required only for rendering PDF pages / native PDF extraction in `convert_pdf_to_md()` and `translate_pdf()`.
- **Tesseract OCR & `tesseract-ocr-mya`** — **Apache-2.0** (`pip install "wecos-ocr[tesseract]"` + system binary).
- **`AKHtun/wecos-myanmar-ocr-8b-GGUF`** — **Apache-2.0** default Ollama VLM OCR model (`https://huggingface.co/AKHtun/wecos-myanmar-ocr-8b-GGUF`).
- **`tencent/Hy-MT3-30B-A3B-GGUF`** — **Apache-2.0** default local translation model for `OllamaTranslator` / `OpenAICompatibleTranslator` (`hf.co/tencent/Hy-MT3-30B-A3B-GGUF:Q4_K_M`).
- **`pndaza/surya-ocr-burmese-8bit-GGUF`** — **Modified OpenRAIL-M** (subject to upstream commercial terms). Supported remotely via `--backend llamacpp` against a user-managed `llama-server`; weights are never bundled or redistributed here.
- **`boko` CLI** — **GPL-3.0** (optional external subprocess used only by `convert_epub_to_kfx()` / `wecos-ocr epub --kfx` when installed on `PATH`; never statically linked).
