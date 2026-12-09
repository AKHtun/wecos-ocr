"""Tests for standalone MIT OCR decode guards and short-crop padding helpers."""
from __future__ import annotations

from PIL import Image

from wecos_ocr.ocr_guards import (
    OCRDecodeGuardError,
    bucket,
    canvas_plan,
    cer,
    decode_gate,
    deproject_box,
    edit_distance,
    html_text,
    pad_image_for_ocr,
    repeated_suffix,
)


def test_cer_and_edit_distance():
    assert edit_distance("ကခ", "ကဂ") == 1
    assert cer("က", "က" * 10)["cer"] == 9
    empty = cer("", "abc")
    assert empty["cer"] is None
    assert empty["empty_reference_false_positive"] is True


def test_decode_gate_rejects_repetition_and_length_cap():
    rep = repeated_suffix("ကခ" * 10)
    assert rep is not None
    assert rep["period"] in (2, 4)

    assert decode_gate("ကခ" * 10)["accepted_text"] is None
    assert decode_gate("ကခ", finish_reason="length")["accepted_text"] is None
    assert OCRDecodeGuardError("boom", report={"status": "RETRY"}).report == {"status": "RETRY"}

    clean = decode_gate("ကခ")
    assert clean["status"] == "NO_GUARD_TRIGGER"
    assert clean["accepted_text"] == "ကခ"


def test_canvas_plan_deproject_and_pad_image_for_ocr():
    plan = canvas_plan(100, 20)
    assert plan["scale"] == 1.0
    assert plan["synthetic_text_added"] is False
    assert deproject_box(plan["crop_box"], plan) == [0, 0, 100, 20]

    crop = Image.new("RGB", (80, 24), "black")
    canvas, pad_plan = pad_image_for_ocr(crop, pad_ratio=0.25, minimum_side=512)
    assert canvas.size == (512, 512)
    assert canvas.getpixel((0, 0)) == (255, 255, 255)
    cx, cy, _, _ = pad_plan["crop_box"]
    assert canvas.getpixel((cx + 1, cy + 1)) == (0, 0, 0)


def test_html_text_and_buckets():
    assert bucket("") == "empty"
    assert bucket("က" * 12) == "1-12"
    assert bucket("က" * 13) == "13-32"
    assert bucket("က" * 33) == "33-80"
    assert bucket("က" * 81) == "81+"
    assert html_text('<div data-bbox="0,0,1,1">က&amp;ခ</div>') == "က&ခ"
